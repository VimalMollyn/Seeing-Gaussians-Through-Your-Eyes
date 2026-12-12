"""
Export where the iris-removed runs ended, from their TensorBoard event files, as one JSON file of rows.

    python scripts/export_tb_final.py iris_runs.json

Each row is one finished run: the number of photos it trained on, the step it reached, the mean
training PSNR over its last 200 steps and, for the splats, the number of Gaussians at the end.
Run from the repository root.
"""

import glob
import json
import math
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

BIN = 200
SCENES = [
    ("capture_2", "Capture 2", "Toy dog, potted plant and table"),
    ("capture_4", "Capture 4", "Two soft toys"),
    ("capture_5", "Capture 5", "A room with ceiling light strips"),
]
METHODS = [
    ("splat", "Gaussian splat", "outputs/{capture}_joint_muse_splat_right_combined/cornea-splat/*/events.out*"),
    ("nerf", "NeRF", "outputs/{capture}_joint_muse_nerf_right/cornea-nerf/*/events.out*"),
]


def series(accumulator, tag):
    if tag not in accumulator.Tags()["scalars"]:
        return np.array([]), np.array([])
    events = accumulator.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.value for e in events])


rows = []
for order, (capture, scene, shows) in enumerate(SCENES):
    photos = len(glob.glob(f"data/captured_data/{capture}_signed_muse/*.tif"))
    for key, method, pattern in METHODS:
        files = sorted(glob.glob(pattern.format(capture=capture)))
        if not files:
            continue
        accumulator = EventAccumulator(files[-1], size_guidance={"scalars": 0})
        accumulator.Reload()
        steps, psnr = series(accumulator, "Train Metrics Dict/psnr")
        _, count = series(accumulator, "Train Metrics Dict/gaussian_count")
        last = BIN * math.ceil((int(steps.max()) + 1) / BIN)  # scalars are logged every 10 steps
        tail = psnr[steps >= last - BIN]
        rows.append(
            {
                "run": f"{capture}-{key}",
                "order": 2 * order + (key == "nerf"),
                "scene": scene,
                "shows": shows,
                "photos": photos,
                "method": method,
                "step": last,
                "psnr": round(float(tail.mean()), 1),
                "invalid_values": int(sum(not math.isfinite(v) for v in psnr)),
                "gaussians": int(count[-1]) if len(count) else None,
            }
        )

meta = [
    {"label": "export_tb_final.py", "value": open(__file__).read(), "type": "code", "lang": "python"},
    {"label": "Input", "value": "TensorBoard event files of six training runs: a Gaussian splat and a NeRF on each of captures 2, 4 and 5, right eye only, iris removed"},
]
json.dump({"rows": rows, "meta": meta}, open(sys.argv[1], "w"))
for row in rows:
    print(row)
