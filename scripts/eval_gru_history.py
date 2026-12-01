"""Paired 15 Hz URFD experiment with two feature histories and three alarm policies."""
import csv
import json
from pathlib import Path

import numpy as np

import eval_gru_timing as timing
from eval_gru_timing import train


HISTORIES = (15, 30)
SEEDS = (0, 1, 2)
STRIDES = (2, 3)
WINDOW = 15
SAMPLE_EVERY = 2


def adl_with_lying_phase():
    path = train.ROOT / "data/datasets/URFD/_official/urfall-cam0-adls.csv"
    with path.open(encoding="utf-8") as stream:
        return {seq for seq, _, phase, *_ in csv.reader(stream) if int(phase) == 1}


def thresholds(maxima):
    ranked = sorted(maxima, reverse=True)
    if len(ranked) != 8:
        raise ValueError("Expected eight calibration ADLs")
    return {"strict": float(np.nextafter(np.float32(ranked[0]), np.float32(np.inf))),
            "relaxed": float(np.nextafter(np.float32(ranked[1]), np.float32(np.inf))),
            "fixed": 0.90}


def main():
    train.gf.set_dataset(train.ROOT / "data/datasets/URFD_clean")
    data = train.load_feats("det.v2")
    intervals = timing.fall_intervals(data)
    folds = timing.make_folds(data)
    lying = adl_with_lying_phase()
    lying_videos = {n for n in data if Path(n).stem.removesuffix("-cam0") in lying}
    table = train.gf.load_frame_table("det")
    sampled = {n: t[::SAMPLE_EVERY] for n, t in table.items()}
    results, calibration, summary = [], [], []
    for history in HISTORIES:
        for name, t in sampled.items():
            f = train.gf.build_det_v2(t, history=history)
            data[name]["feats"] = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
        for seed in SEEDS:
            groups = {}
            for fold, test in enumerate(folds):
                cal = folds[(fold + 1) % len(folds)]
                training = sorted(set(data) - set(cal) - set(test))
                model = timing.fit(data, training, intervals, WINDOW, WINDOW, SAMPLE_EVERY, seed)
                maxima = [timing.replay(model, data[n]["feats"], WINDOW).max()
                          for n in cal if n not in intervals]
                cutoffs = thresholds(maxima)
                calibration.append(dict(history=history, seed=seed, fold=fold, thresholds=cutoffs))
                for name in test:
                    scores = timing.replay(model, data[name]["feats"], WINDOW)
                    for policy, cutoff in cutoffs.items():
                        for stride in STRIDES:
                            row = timing.evaluate(name, scores, WINDOW, stride, cutoff,
                                                  intervals, SAMPLE_EVERY)
                            groups.setdefault((policy, stride), []).append(row)
            for (policy, stride), rows in groups.items():
                assert len({r["video"] for r in rows}) == len(rows) == 70
                config = dict(history=history, seed=seed, policy=policy, stride=stride)
                s = timing.summarize(rows)
                failures = [r["video"] for r in rows if r.get("false_alarm")]
                misses = [r["video"] for r in rows if "onset" in r and r["delay_frames"] is None]
                summary.append(dict(**config, **s, lying_adl_false_alarms=len(lying_videos.intersection(failures)),
                                    false_alarm_videos=failures, missed_videos=misses))
                results.append(dict(**config, videos=rows))
            print(f"history={history}, seed={seed}, five folds complete", flush=True)
    output = dict(dataset="URFD_clean cam0", source_fps=timing.FPS, feature_hz=15, window=WINDOW,
                  training_stride=train.STRIDE // SAMPLE_EVERY, strides=STRIDES, histories=HISTORIES,
                  seeds=SEEDS, split_seed=timing.SEED, folds=folds, calibration_fold="(test_fold+1)%5",
                  policies={"strict": "0/8 calibration ADL alerts at stride 1",
                            "relaxed": "at most 1/8 calibration ADL alerts at stride 1", "fixed": 0.90},
                  hidden=train.HIDDEN, epochs=train.EPOCHS, min_base=train.gf.MIN_BASE,
                  max_gap=train.gf.MAX_GAP, lying_adl_videos=sorted(lying_videos),
                  calibration=calibration, summary=summary, runs=results)
    (train.RESULTS_DIR / "gru_history_threshold_15hz.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
