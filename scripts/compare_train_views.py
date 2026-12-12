"""
Compare trained `cornea` (NeRF), `cornea-splat` and `cornea-spaghetti` models on the photos they
were trained on.

For every eye-view, each model re-renders the cornea pixels it was supervised on (reflection plus
iris texture). The script prints the PSNR of that reproduction over all views and writes an image
with, for a few views: the photo crop, each model's reproduction, and each model's reflection with
its iris texture taken out.

    python scripts/compare_train_views.py --output outputs/renders/train_views.png \
        NeRF=outputs/<...>/config.yml NeRF-avg=outputs/<...>/config.yml:avg Splat=outputs/<...>/config.yml

EyeNeRF learns an appearance code per photo and swaps in the average of those codes for novel
views. By default a NeRF is scored with each photo's own code (what it was trained to do);
append `:avg` to the config path to score it with the average code instead, i.e. as the viewer
renders it.

Run from the repository root. Note this is a measure of fit to the training photos, not of
novel-view quality: the captures have no held-out views.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageDraw

from eyenerf.eye_views import silence_debug_dumps
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.utils.eval_utils import eval_setup


def render_view(pipeline, view: int, average_code: bool = False) -> Dict[str, torch.Tensor]:
    """Ground truth, prediction and iris texture for every supervised pixel of one eye-view."""
    datamanager, model = pipeline.datamanager, pipeline.model
    bundle, ray_indices, image, mask = datamanager.next_train(view, get_all=True)
    pixels = ray_indices[mask.cpu()][:, 1:]  # (row, col) of each ray
    gt = image[pixels[:, 0], pixels[:, 1]].to(model.device)

    if hasattr(model, "render_rays"):  # the splatting models
        rgb, covered = model.render_rays(bundle)
        texture = model.get_iris_texture((bundle.metadata["eye_coord"].to(model.device) / math.sqrt(2)).float())
    else:
        # The field uses each photo's own appearance code in train mode and the average in eval mode.
        model.field.train(not average_code)
        rgbs, textures = [], []
        for start in range(0, len(bundle.origins), 4096):
            sl = slice(start, start + 4096)
            chunk = RayBundle(
                origins=bundle.origins[sl],
                directions=bundle.directions[sl],
                pixel_area=bundle.pixel_area[sl],
                camera_indices=bundle.camera_indices[sl],
            )
            # Attached after construction, exactly as EyeNeRF's datamanager does, so the
            # per-ray metadata keeps its own shapes.
            chunk.metadata = {key: value[sl] for key, value in bundle.metadata.items()}
            outputs = model(chunk)
            rgbs.append(outputs["rgb"].float())
            textures.append(outputs["texture"].float() if torch.is_tensor(outputs["texture"]) else torch.zeros_like(rgbs[-1]))
        rgb, texture = torch.cat(rgbs), torch.cat(textures)
        covered = torch.ones(len(rgb), dtype=torch.bool, device=rgb.device)
    return {"pixels": pixels, "gt": gt, "rgb": rgb, "texture": texture, "covered": covered}


def paint(pixels: torch.Tensor, colors: torch.Tensor, box, gain: float) -> np.ndarray:
    top, left, height, width = box
    canvas = np.zeros((height, width, 3), dtype=np.float32)
    canvas[pixels[:, 0].numpy() - top, pixels[:, 1].numpy() - left] = colors.clamp(0, 1).cpu().numpy()
    return (np.clip(canvas * gain, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="NAME=path/to/config.yml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--show", type=str, default="0,5", help="comma-separated eye-views to draw")
    parser.add_argument("--gain", type=float, default=2.5, help="brightness multiplier for display")
    args = parser.parse_args()
    args.show = [int(view) for view in args.show.split(",")]

    columns: Dict[int, List[np.ndarray]] = {view: [] for view in args.show}
    labels: List[str] = ["photo"]
    for spec in args.models:
        name, config = spec.split("=", 1)
        average_code = config.endswith(":avg")
        config = config[: -len(":avg")] if average_code else config
        _, pipeline, _, step = eval_setup(Path(config), eval_num_rays_per_chunk=1 << 15, test_mode="val")
        silence_debug_dumps(pipeline.model)
        pipeline.eval()
        squared_error, count, covered_count, total = 0.0, 0, 0, 0
        with torch.no_grad():
            for view in range(len(pipeline.datamanager.train_dataset)):
                out = render_view(pipeline, view, average_code)
                ok = out["covered"]
                squared_error += float(((out["rgb"][ok] - out["gt"][ok]) ** 2).sum())
                count += int(ok.sum()) * 3
                covered_count += int(ok.sum())
                total += len(ok)
                if view in columns:
                    px = out["pixels"]
                    top, left = int(px[:, 0].min()), int(px[:, 1].min())
                    box = (top, left, int(px[:, 0].max()) - top + 1, int(px[:, 1].max()) - left + 1)
                    if not columns[view]:
                        columns[view].append(paint(px, out["gt"], box, args.gain))
                    columns[view].append(paint(px, out["rgb"], box, args.gain))
                    if not average_code:
                        columns[view].append(paint(px, out["rgb"] - out["texture"], box, args.gain))
        psnr = -10.0 * math.log10(squared_error / count)
        print(
            f"{name}: step {step}, {len(pipeline.datamanager.train_dataset)} eye-views, {total} pixels, "
            f"{100.0 * covered_count / total:.1f}% evaluated, PSNR {psnr:.2f} dB",
            flush=True,
        )
        labels.append(f"{name}: reproduction ({psnr:.1f} dB)")
        if not average_code:
            labels.append(f"{name}: minus its iris texture")
        del pipeline
        torch.cuda.empty_cache()

    rows = []
    for view in args.show:
        tiles = [np.array(Image.fromarray(t).resize((t.shape[1] * 2, t.shape[0] * 2), Image.LANCZOS)) for t in columns[view]]
        rows.append(np.concatenate(tiles, axis=1))
    width = max(row.shape[1] for row in rows)
    rows = [np.pad(row, ((0, 0), (0, width - row.shape[1]), (0, 0))) for row in rows]
    header = Image.new("RGB", (width, 26), (20, 20, 20))
    draw = ImageDraw.Draw(header)
    tile_width = width // len(labels)
    for index, label in enumerate(labels):
        draw.text((index * tile_width + 6, 7), label, fill=(255, 255, 255))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([np.array(header)] + rows, axis=0)).save(args.output)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
