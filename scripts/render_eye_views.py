"""
Render a `cornea`, `cornea-splat` or `cornea-spaghetti` checkpoint from where the eyes were,
looking out at the scene.

    python scripts/render_eye_views.py --load-config outputs/<...>/config.yml --output-dir renders/nerf

Writes one PNG per requested view plus `sheet.png` with all of them side by side. A view is either
an index into transforms_train.json (that eye's position) or an explicit position, e.g. to look
from a point between the trained eye positions.
Run from the repository root.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from eyenerf.eye_views import eye_camera, eye_positions, silence_debug_dumps
from nerfstudio.models.splatfacto import SplatfactoModel
from nerfstudio.utils.eval_utils import eval_setup


def render_from(model, position: np.ndarray, fov: float, res: int, forward: Optional[np.ndarray] = None) -> np.ndarray:
    """The model seen from `position` (metres): [res, res, 3] uint8. Looks along `forward`, by default towards the physical camera."""
    camera = eye_camera(position, fov_deg=fov, res=res, forward=forward).to(model.device)
    with torch.no_grad():
        if isinstance(model, SplatfactoModel):
            outputs = model.get_outputs_for_camera(camera)
        else:
            rays = camera.generate_rays(camera_indices=0, keep_shape=True)
            outputs = model.get_outputs_for_camera_ray_bundle(rays)
    return (outputs["rgb"].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--views",
        nargs="*",
        default=["0", "1", "9", "10"],
        help="each either an index into transforms_train.json (that eye's position) or an explicit "
        "world position in metres written x,y,z",
    )
    parser.add_argument("--fov", type=float, default=100.0)
    parser.add_argument("--res", type=int, default=512)
    args = parser.parse_args()

    _, pipeline, _, step = eval_setup(args.load_config, eval_num_rays_per_chunk=1 << 15, test_mode="inference")
    model = pipeline.model
    silence_debug_dumps(model)
    model.eval()
    views = eye_positions(pipeline.datamanager.get_datapath())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tiles = []
    for number, view in enumerate(args.views):
        if "," in view:
            position = np.array([float(v) for v in view.split(",")])
            label, index = f"position {view}", f"p{number}"
        else:
            label, position = views[int(view)]
            index = f"{int(view):02d}"
        rgb = render_from(model, position, args.fov, args.res)
        Image.fromarray(rgb).save(args.output_dir / f"eye_{index}.png")
        tiles.append(rgb)
        print(f"rendered {label} from {np.round(position, 3).tolist()} m", flush=True)

    Image.fromarray(np.concatenate(tiles, axis=1)).save(args.output_dir / "sheet.png")
    print(f"step {step}: wrote {len(tiles)} views to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
