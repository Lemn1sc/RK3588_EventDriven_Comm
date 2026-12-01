"""Time complete det.v2 GRU windows for concurrent tracks using NumPy on a CPU."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

# Fix the BLAS thread count before importing NumPy for comparable small matrices.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


def forward(x, weights):
    wi, wh, bi, bh, wo, bo = weights
    inputs = x @ wi + bi
    h = np.zeros((len(x), wh.shape[0]), dtype=np.float32)
    for xi in inputs.transpose(1, 0, 2):
        ir, iz, inn = np.split(xi, 3, axis=1)
        hr, hz, hn = np.split(h @ wh + bh, 3, axis=1)
        r = 1 / (1 + np.exp(-(ir + hr)))
        z = 1 / (1 + np.exp(-(iz + hz)))
        n = np.tanh(inn + r * hn)
        h = (1 - z) * n + z * h
    return 1 / (1 + np.exp(-(h @ wo + bo)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    # Shape-matched dense weights and independent feature streams for timing.
    shapes = ((8, 96), (32, 96), (96,), (96,), (32, 1), (1,))
    weights = [rng.uniform(-0.175, 0.175, shape).astype(np.float32) for shape in shapes]
    results = []
    for window in (15, 20, 30):
        for tracks in (1, 2, 4, 8):
            x = rng.normal(size=(tracks, window, 8)).astype(np.float32)

            def serial():
                return np.concatenate([forward(track[None], weights) for track in x])

            def batch():
                return forward(x, weights)

            np.testing.assert_allclose(serial(), batch(), atol=1e-6)
            for mode, run in (("serial", serial), ("batch", batch)):
                for _ in range(5):
                    run()
                times = []
                for _ in range(100):
                    start = time.perf_counter_ns()
                    run()
                    times.append((time.perf_counter_ns() - start) / 1e6)
                results.append(dict(window=window, tracks=tracks, mode=mode,
                                    median_ms=float(np.median(times)),
                                    p90_ms=float(np.percentile(times, 90))))
    result = dict(platform=platform.platform(), machine=platform.machine(),
                  processor=platform.processor(), numpy=np.__version__, threads=1,
                  warmup=5, repeats=100, synthetic_inputs=True, results=results)
    output = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
