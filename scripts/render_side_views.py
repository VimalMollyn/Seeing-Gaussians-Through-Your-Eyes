"""
Look at trained `cornea-splat` models from outside the eye: from the eye, from the side and from above.

The eye-view renders cannot show whether the Gaussians sit on surfaces or are strung out along the
lines of sight; a view from the side can. Each row of the output is one model:

    python scripts/render_side_views.py --output outputs/renders/side_views.png \
        "Black background=outputs/<...>/config.yml" "With penalty=outputs/<...>/config.yml"

The side and top cameras look at the middle of the scene (the median position of the opaque
Gaussians) from `--distance` metres away. A red dot marks where the eye is.
Run from the repository root.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from eyenerf.eye_views import silence_debug_dumps
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup


def look_at(position: torch.Tensor, target: torch.Tensor, up_hint: torch.Tensor, fov_deg: float, res: int) -> Cameras:
    """Square pinhole camera at `position` looking at `target` (nerfstudio convention: looks along -z)."""
    forward = F.normalize(target - position, dim=0)
    right = F.normalize(torch.cross(forward, up_hint, dim=0), dim=0)
    up = torch.cross(right, forward, dim=0)
    focal = 0.5 * res / math.tan(math.radians(fov_deg) / 2.0)
    return Cameras(
        camera_to_worlds=torch.stack([right, up, -forward, position], dim=1)[None].cpu(),
        fx=focal,
        fy=focal,
        cx=res / 2.0,
        cy=res / 2.0,
        width=res,
        height=res,
        camera_type=CameraType.PERSPECTIVE,
    )


def project(point: torch.Tensor, camera: Cameras):
    """Pixel position of a world point, or None if it is behind the camera."""
    c2w = camera.camera_to_worlds[0]
    local = (point.cpu() - c2w[:, 3]) @ c2w[:, :3]  # right, up, backward
    if local[2] >= 0:
        return None
    return (
        float(camera.fx) * float(local[0] / -local[2]) + float(camera.cx),
        -float(camera.fy) * float(local[1] / -local[2]) + float(camera.cy),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="label=path/to/config.yml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distance", type=float, default=0.9, help="distance of the side and top cameras from the scene middle")
    parser.add_argument("--fov", type=float, default=60.0)
    parser.add_argument("--res", type=int, default=512)
    args = parser.parse_args()

    rows = []
    for spec in args.models:
        label, config = spec.split("=", 1)
        _, pipeline, _, _ = eval_setup(Path(config), eval_num_rays_per_chunk=1 << 15, test_mode="inference")
        model = pipeline.model
        silence_debug_dumps(model)
        model.eval()
        with torch.no_grad():
            eye = model.eye_centers[~torch.isnan(model.eye_centers).any(dim=-1)].mean(dim=0)
            opaque = torch.sigmoid(model.opacities).flatten() > 0.5
            middle = model.means[opaque].median(dim=0).values
            sight = F.normalize(middle - eye, dim=0)
            world_up = torch.tensor([0.0, 0.0, 1.0], device=eye.device)
            side = F.normalize(torch.cross(sight, world_up, dim=0), dim=0)
            above = torch.cross(side, sight, dim=0)
            cameras = [
                ("from the eye", look_at(eye, middle, world_up, 100.0, args.res)),
                ("from the side (eye = red dot)", look_at(middle + args.distance * side, middle, above, args.fov, args.res)),
                ("from above (eye = red dot)", look_at(middle + args.distance * above, middle, sight, args.fov, args.res)),
            ]
            tiles = []
            for name, camera in cameras:
                rgb = model.get_outputs_for_camera(camera.to(model.device))["rgb"].clamp(0, 1).cpu().numpy()
                tile = Image.fromarray((rgb * 255).astype(np.uint8))
                draw = ImageDraw.Draw(tile)
                spot = project(eye, camera)
                if spot is not None and name != "from the eye":
                    draw.ellipse([spot[0] - 5, spot[1] - 5, spot[0] + 5, spot[1] + 5], fill=(255, 40, 40))
                draw.text((6, 6), name, fill=(235, 235, 235))
                tiles.append(np.asarray(tile))
        row = Image.new("RGB", (args.res * len(tiles), args.res + 24), (20, 20, 20))
        ImageDraw.Draw(row).text((6, 6), f"{label}  (scene middle {float((middle - eye).norm()):.2f} m from the eye)", fill=(235, 235, 235))
        row.paste(Image.fromarray(np.concatenate(tiles, axis=1)), (0, 24))
        rows.append(np.asarray(row))
        print(f"rendered {label}", flush=True)
        del pipeline, model
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
