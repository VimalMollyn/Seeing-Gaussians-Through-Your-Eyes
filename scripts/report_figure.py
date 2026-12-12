"""
One figure for a report: an eye crop from a photo, the model seen from that eye's position, and
the model seen from a position no photo was taken from.

    python scripts/report_figure.py --load-config outputs/<...>/config.yml --output outputs/renders/report_figure.png

`--view` is an index into transforms_train.json (which eye of which photo). Unless `--novel x,y,z`
is given, the new position is the point inside the range the trained eyes moved through that is
farthest from all of them. For a run trained on processed photos (iris removed), `--crop-from`
takes the eye crop from the original capture instead. Works for `cornea`, `cornea-nerf`, `cornea-splat` and `cornea-spaghetti`
checkpoints. Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from PIL import Image

from eyenerf.eye_views import eye_positions, silence_debug_dumps
from nerfstudio.utils.eval_utils import eval_setup
from render_eye_views import render_from


def eye_crop(data_dir: Path, view: int, margin: float, gain: float) -> np.ndarray:
    """Square crop of the photo around the iris of `view`, as [S, S, 3] floats in 0..1."""
    frame = json.loads((data_dir / "transforms_train.json").read_text())["frames"][view]
    photo = tifffile.imread(data_dir / frame["file_path"])
    photo = photo[..., :3].astype(np.float32) / np.iinfo(photo.dtype).max
    cx, cy, rx, ry = frame["ellipse_params"][:4]
    half = int(round(margin * max(rx, ry)))
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    if x0 < 0 or y0 < 0 or x0 + 2 * half > photo.shape[1] or y0 + 2 * half > photo.shape[0]:
        raise SystemExit("the crop does not fit inside the photo; lower --margin")
    return np.clip(photo[y0 : y0 + 2 * half, x0 : x0 + 2 * half] * gain, 0.0, 1.0)


def farthest_inside(trained: np.ndarray, samples: int = 200000) -> np.ndarray:
    """The point among random blends of the trained positions that is farthest from every one of them."""
    weights = np.random.default_rng(0).dirichlet(np.full(len(trained), 0.3), size=samples)
    points = weights @ trained
    nearest = np.linalg.norm(points[:, None] - trained[None], axis=-1).min(axis=1)
    return points[int(nearest.argmax())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=".png or .pdf")
    parser.add_argument("--view", type=int, default=0, help="index into transforms_train.json")
    parser.add_argument("--novel", help="position of the new view in metres, x,y,z (default: chosen automatically)")
    parser.add_argument("--fov", type=float, default=100.0, help="field of view of the two renders (degrees)")
    parser.add_argument("--res", type=int, default=768)
    parser.add_argument("--crop-from", type=Path, help="capture folder to take the eye crop from (default: the run's own data)")
    parser.add_argument("--margin", type=float, default=1.45, help="half-width of the eye crop in iris radii")
    parser.add_argument("--crop-gain", type=float, default=1.0, help="brightness multiplier for the eye crop")
    parser.add_argument("--render-gain", type=float, default=1.0, help="brightness multiplier for both renders")
    parser.add_argument("--model-name", default="NeRF", help="how the panel titles name the model")
    args = parser.parse_args()

    config, pipeline, _, _ = eval_setup(args.load_config, eval_num_rays_per_chunk=1 << 15, test_mode="inference")
    model = pipeline.model
    silence_debug_dumps(model)
    model.eval()
    data_dir = Path(pipeline.datamanager.get_datapath())
    views = eye_positions(data_dir)
    used = getattr(config.pipeline.datamanager.dataparser, "used_eye", "both").replace("_eye", "")
    trained = np.array([position for label, position in views if used == "both" or label.endswith(used)])
    label, position = views[args.view]
    if used != "both" and not label.endswith(used):
        raise SystemExit(f"view {args.view} is the {label.split()[-1]} eye, but this run trained on the {used} eye only")

    novel = np.array([float(v) for v in args.novel.split(",")]) if args.novel else farthest_inside(trained)
    distance = np.linalg.norm(trained - novel, axis=-1).min()

    def brighten(rgb: np.ndarray) -> np.ndarray:
        return np.clip(rgb.astype(np.float32) / 255.0 * args.render_gain, 0.0, 1.0)

    panels = [
        ("Eye crop from one photo", eye_crop(args.crop_from or data_dir, args.view, args.margin, args.crop_gain)),
        (f"{args.model_name} from that eye's position", brighten(render_from(model, position, args.fov, args.res))),
        (f"{args.model_name} from a new position", brighten(render_from(model, novel, args.fov, args.res))),
    ]

    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.85))
    for axis, letter, (title, image) in zip(axes, "abc", panels):
        axis.imshow(image, interpolation="lanczos")
        axis.set_title(f"({letter}) {title}", fontsize=10.5, pad=7)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.subplots_adjust(left=0.006, right=0.994, top=0.9, bottom=0.01, wspace=0.025)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300, facecolor="white")

    print(f"eye crop from {args.crop_from or data_dir}; model trained on {data_dir}")
    print(f"photo and eye: {label}; trained on {len(trained)} eye positions ({used})")
    print(f"new position {np.round(novel, 4).tolist()} m, {100 * distance:.1f} cm from the nearest trained eye position")
    print(f"renders: {args.fov:.0f} degree field of view, gain {args.render_gain}; eye crop gain {args.crop_gain}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
