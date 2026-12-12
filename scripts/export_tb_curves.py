"""
Export training curves from TensorBoard event files to one JSON file of rows.

    python scripts/export_tb_curves.py curves.json

Each row is one run at one 200-step bin: the mean training PSNR logged in that bin and, for
the splatting runs, the number of primitives (Gaussians or segments) at the end of it. Run from
the repository root.
"""

import glob
import json
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

BIN = 200
RUNS = [
    ("nerf", "NeRF", "NeRF", "outputs/capture_2_contract_right/cornea/*/events.out*"),
    ("splat-50k", "Splat, first run", "Gaussian splat", "outputs/capture_2_splat_right/cornea-splat/*/events.out*"),
    ("splat-200k", "Splat, up to 200k", "Gaussian splat", "outputs/capture_2_splat_right_200k/cornea-splat/*/events.out*"),
    ("splat-600k", "Splat, up to 600k", "Gaussian splat", "outputs/capture_2_splat_right_600k/cornea-splat/*/events.out*"),
    ("spaghetti", "Spaghetti splat", "Spaghetti splat", "outputs/capture_2_spaghetti_right/cornea-spaghetti/*/events.out*"),
]


def series(accumulator, tag):
    if tag not in accumulator.Tags()["scalars"]:
        return np.array([]), np.array([])
    events = accumulator.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.value for e in events])


rows = []
for run, label, method, pattern in RUNS:
    files = sorted(glob.glob(pattern))
    if not files:
        continue
    accumulator = EventAccumulator(files[-1], size_guidance={"scalars": 0})
    accumulator.Reload()
    psnr_steps, psnr = series(accumulator, "Train Metrics Dict/psnr")
    count_steps, count = series(accumulator, "Train Metrics Dict/gaussian_count")
    if len(psnr_steps) == 0:
        continue
    for start in range(0, int(psnr_steps.max()) + 1, BIN):
        in_bin = (psnr_steps >= start) & (psnr_steps < start + BIN)
        if in_bin.sum() < BIN // 20:  # skip a bin that is still filling
            continue
        in_count_bin = (count_steps >= start) & (count_steps < start + BIN)
        rows.append(
            {
                "run": run,
                "label": label,
                "method": method,
                "step": start + BIN,
                "psnr": round(float(psnr[in_bin].mean()), 2),
                "gaussians": int(count[in_count_bin][-1]) if in_count_bin.any() else None,
            }
        )

meta = [
    {"label": "export_tb_curves.py", "value": open(__file__).read(), "type": "code", "lang": "python"},
    {"label": "Input", "value": f"TensorBoard event files of {len(RUNS)} training runs on capture 2, right eye only"},
]
json.dump({"rows": rows, "meta": meta}, open(sys.argv[1], "w"))
print(len(rows), "rows;", {run: max(r["step"] for r in rows if r["run"] == run) for run, *_ in RUNS if any(r["run"] == run for r in rows)})
