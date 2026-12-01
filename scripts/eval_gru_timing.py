"""URFD cam0 window/stride ablation, with optional simulated 15 Hz detection."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import train_gru_fall as train


FPS = 30
WINDOWS = (15, 20, 30)
STRIDES = (1, 5, 10)
FOLDS = 5
SEED = 0


def fall_intervals(data):
    path = train.ROOT / "data/datasets/URFD/_official/urfall-cam0-falls.csv"
    labels = {}
    with path.open(encoding="utf-8") as stream:
        for seq, frame, label, *_ in csv.reader(stream):
            labels.setdefault(seq, {})[int(frame) - 1] = int(label)
    intervals = {}
    for name, video in data.items():
        if video["label"] == 0:
            continue
        seq = Path(name).stem.removesuffix("-cam0")
        phases = labels[seq]
        onset = min(i for i, phase in phases.items() if phase == 0)
        end = max(i for i, phase in phases.items() if phase in (0, 1))
        if end >= len(video["feats"]):
            raise ValueError(f"Invalid annotation alignment for {name}")
        intervals[name] = (onset, end)
    return intervals


def make_folds(data):
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(FOLDS)]
    for label in (0, 1):
        names = sorted(name for name, item in data.items() if item["label"] == label)
        for fold, group in zip(folds, np.array_split(rng.permutation(names), FOLDS)):
            fold.extend(group.tolist())
    return [sorted(fold) for fold in folds]


def windows(feats, length):
    return np.lib.stride_tricks.sliding_window_view(feats, length, axis=0).swapaxes(1, 2)


def fit(data, names, intervals, length, longest, sample_every, seed=SEED):
    xs, ys = [], []
    # Identical training endpoints for all lengths, same labels and sample counts.
    for name in names:
        feats = data[name]["feats"]
        if len(feats) < longest:
            continue
        ends = np.arange(longest - 1, len(feats), train.STRIDE // sample_every)
        xs.append(windows(feats, length)[ends - length + 1])
        positive = np.zeros(len(ends), dtype=bool)
        if name in intervals:
            onset, end = intervals[name]
            positive = (ends * sample_every >= onset) & (ends * sample_every <= end)
        ys.append(positive)
    x = np.concatenate(xs)
    y = np.concatenate(ys).astype(np.float32)
    return train.train_model(x, y, x.shape[-1], seed).eval()


@torch.inference_mode()
def replay(model, feats, length):
    if len(feats) < length:
        return np.empty(0, dtype=np.float32)
    x = torch.from_numpy(windows(feats, length).copy()).to(train.DEVICE)
    return torch.sigmoid(model(x)).cpu().numpy()


def evaluate(name, scores, length, stride, threshold, intervals, sample_every):
    ends = np.arange(length - 1, length - 1 + len(scores), stride) * sample_every
    alarms = ends[scores[::stride] >= threshold]
    row = dict(video=name, window=length, stride=stride, calls=len(ends))
    if name in intervals:
        onset, end = intervals[name]
        valid = alarms[(alarms >= onset) & (alarms <= end)]
        row.update(onset=onset, end=end, early=bool(np.any(alarms < onset)),
                   delay_frames=int(valid[0] - onset) if len(valid) else None)
    else:
        row["false_alarm"] = bool(len(alarms))
    return row


def summarize(rows):
    falls = [r for r in rows if "onset" in r]
    adls = [r for r in rows if "false_alarm" in r]
    delays = [r["delay_frames"] for r in falls if r["delay_frames"] is not None]
    return dict(hits=len(delays), falls=len(falls), false_alarms=sum(r["false_alarm"] for r in adls),
                adls=len(adls), early_fall_videos=sum(r["early"] for r in falls),
                median_ms=float(np.median(delays) * 1000 / FPS) if delays else None,
                p90_ms=float(np.percentile(delays, 90) * 1000 / FPS) if delays else None,
                calls=sum(r["calls"] for r in rows))


def matched_false_alarm_comparison(predictions, intervals, length, stride):
    """A descriptive out-of-fold operating point; never use this as a deployment threshold."""
    maxima = sorted((float(scores[::stride].max()) for name, scores in predictions.items()
                     if name not in intervals), reverse=True)
    # Highest-scoring two ADLs can alert. In case of ties admit fewer rather than more.
    threshold = float(np.nextafter(np.float32(maxima[2]), np.float32(np.inf)))
    rows = [evaluate(name, scores, length, stride, threshold, intervals, 1)
            for name, scores in predictions.items()]
    return dict(window=length, stride=stride, threshold=threshold, **summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-every", type=int, choices=(1, 2), default=1)
    parser.add_argument("--long-windows", action="store_true",
                        help="Compare roughly 1, 1.5 and 2 seconds; retain short clips in test denominators")
    args = parser.parse_args()
    sample_every = args.sample_every
    train.gf.set_dataset(train.ROOT / "data/datasets/URFD_clean")
    data = train.load_feats("det.v2")
    if len(data) != 70 or min(len(v["feats"]) for v in data.values()) < max(WINDOWS):
        raise ValueError("Expected 70 complete URFD cam0 sequences")
    intervals = fall_intervals(data)
    assert len(intervals) == 30
    lengths, strides = WINDOWS, STRIDES
    if sample_every == 2:
        # Same nominal one-second longest window. Also test shorter alternatives.
        lengths, strides = (8, 10, 15), (1, 2, 3, 5)
        table = train.gf.load_frame_table("det")
        sampled = train.gf.build_feats("det.v2", {n: t[::2] for n, t in table.items()})
        for name, video in data.items():
            assert len(sampled[name]) == (len(video["feats"]) + 1) // 2
            video["feats"] = sampled[name]
    if args.long_windows:
        lengths = (30, 45, 60) if sample_every == 1 else (15, 23, 30)
    folds = make_folds(data)
    rows, thresholds = [], []
    predictions = {length: {} for length in lengths}
    for fold, test in enumerate(folds):
        calibration = folds[(fold + 1) % FOLDS]
        training = sorted(set(data) - set(test) - set(calibration))
        for length in lengths:
            model = fit(data, training, intervals, length, max(lengths), sample_every)
            # Strictly above every calibration ADL maximum at stride one.
            # Keep threshold fixed for s=5,10 to isolate scheduling.
            maximum = max(float(replay(model, data[n]["feats"], length).max())
                          for n in calibration if n not in intervals)
            threshold = float(np.nextafter(np.float32(maximum), np.float32(np.inf)))
            thresholds.append(dict(fold=fold, window=length, threshold=threshold))
            for name in test:
                scores = replay(model, data[name]["feats"], length)
                if sample_every == 1:
                    predictions[length][name] = scores
                for stride in strides:
                    row = evaluate(name, scores, length, stride, threshold, intervals, sample_every)
                    rows.append(dict(fold=fold, **row))
            print(f"fold {fold + 1}/{FOLDS}, window {length} complete", flush=True)
    summary = []
    for length in lengths:
        for stride in strides:
            subset = [r for r in rows if r["window"] == length and r["stride"] == stride]
            assert len({r["video"] for r in subset}) == len(data)
            summary.append(dict(window=length, stride=stride, **summarize(subset)))
    results = dict(dataset="URFD_clean cam0", fps=FPS, sample_every=sample_every,
                   feature_hz=FPS // sample_every, featset="det.v2", seed=SEED,
                   folds=folds, calibration_fold="(test_fold + 1) % 5",
                   calibration="0/8 ADL videos at stride 1; same threshold at every stride",
                   training_stride=train.STRIDE // sample_every, epochs=train.EPOCHS, device=train.DEVICE,
                   torch_version=torch.__version__, thresholds=thresholds, summary=summary, videos=rows)
    if sample_every == 1:
        results["descriptive_oof_at_5pct_adl_fpr"] = [
            matched_false_alarm_comparison(predictions[length], intervals, length, stride)
            for length in lengths for stride in strides
        ]
    filename = "gru_window_stride_urfd.json" if sample_every == 1 else "gru_window_stride_urfd_15hz.json"
    if args.long_windows:
        filename = filename.replace("gru_window_stride", "gru_long_windows")
        results["first_training_endpoint_sample_index"] = max(lengths) - 1
        results["shorter_than_longest_window"] = sorted(
            name for name, video in data.items() if len(video["feats"]) < max(lengths))
    output = train.RESULTS_DIR / filename
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for result in summary:
        print(result)


if __name__ == "__main__":
    main()
