"""
Do the photos of one eye agree on how far away the scene is?

No scene model is involved. For a trial distance d, every reflected ray of every photo is followed
until it is d metres from the eye, and its pixel colour is recorded in the direction of that point.
That gives one picture of the surroundings per photo. If the scene really is d metres away (and the
cornea poses are right) the pictures coincide; otherwise they are shifted against each other. The
script sweeps d and reports how well the pictures agree, which distance is preferred overall and
per image region, and how far each photo is still shifted from the others at the best distance.

    python scripts/depth_sweep.py --load-config outputs/<...>/config.yml --output outputs/renders/depth_sweep.png

The config only supplies the data and the cornea poses (as refined by that training run; add
--initial-poses to use the poses before any refinement). Run from the repository root.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from eyenerf.cornea_common import ray_focus
from eyenerf.eye_views import silence_debug_dumps
from eyenerf.segment_renderer import orthonormal_basis
from nerfstudio.utils.eval_utils import eval_setup


def pictures(views, centre, axis, e1, e2, distance, pixel_deg, half_size):
    """One picture of the surroundings per photo, assuming everything is `distance` metres away.

    Directions are laid out by their angle from `axis` (equal angles = equal pixels).
    Returns (pictures [V, S, S, 3], filled [V, S, S]).
    """
    size = 2 * half_size
    out, filled = [], []
    box = torch.ones(1, 1, 3, 3, device=centre.device) / 9.0
    for origins, directions, colours in views:
        if math.isinf(distance):
            point = directions
        else:
            offset = origins - centre
            along = (offset * directions).sum(-1)
            reach = -along + torch.sqrt((along**2 - (offset**2).sum(-1) + distance**2).clamp(min=0.0))
            point = F.normalize(offset + reach[:, None] * directions, dim=-1)
        angle = torch.rad2deg(torch.acos((point @ axis).clamp(-1, 1)))
        azimuth = torch.atan2(point @ e2, point @ e1)
        u = angle * torch.cos(azimuth) / pixel_deg + half_size
        v = angle * torch.sin(azimuth) / pixel_deg + half_size
        u0, v0 = torch.floor(u).long(), torch.floor(v).long()
        total = torch.zeros(size * size, 4, device=centre.device)
        for du in (0, 1):
            for dv in (0, 1):
                weight = (1 - (u - (u0 + du)).abs()) * (1 - (v - (v0 + dv)).abs())
                inside = (u0 + du >= 0) & (u0 + du < size) & (v0 + dv >= 0) & (v0 + dv < size)
                index = ((v0 + dv) * size + (u0 + du))[inside]
                total.index_add_(0, index, torch.cat([colours[inside] * weight[inside, None], weight[inside, None]], dim=-1))
        total = total.reshape(size, size, 4).permute(2, 0, 1)[:, None]
        total = F.conv2d(total, box, padding=1)[:, 0]  # close the gaps between samples
        out.append((total[:3] / total[3:].clamp(min=1e-6)).permute(1, 2, 0))
        filled.append(total[3] > 0.2)
    return torch.stack(out), torch.stack(filled)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-poses", action="store_true", help="undo the pose refinement of the training run")
    parser.add_argument("--pixel-deg", type=float, default=0.5, help="angle covered by one pixel of the pictures")
    parser.add_argument("--half-size", type=int, default=150, help="half the picture size in pixels")
    parser.add_argument("--bright", type=float, default=0.12, help="photo value above which a pixel counts as lit")
    args = parser.parse_args()

    # "val" (not "inference") so that the datamanager also sets up the training photos
    _, pipeline, _, _ = eval_setup(args.load_config, eval_num_rays_per_chunk=1 << 15, test_mode="val")
    datamanager = pipeline.datamanager
    silence_debug_dumps(pipeline.model)
    pipeline.eval()
    if args.initial_poses:
        optimizer = datamanager.train_camera_optimizer
        with torch.no_grad():
            for name in ("pose_adjustment", "pose_adjustment_x", "pose_adjustment_y", "rotation_component"):
                getattr(optimizer, name).zero_()

    views, centres = [], []
    with torch.no_grad():
        for view in range(len(datamanager.train_dataset)):
            bundle, ray_indices, image, mask = datamanager.next_train(view, get_all=True)
            pixels = ray_indices[mask.cpu()][:, 1:]
            colours = image[pixels[:, 0], pixels[:, 1]].to(bundle.origins.device).float()
            directions = F.normalize(bundle.directions.float(), dim=-1)
            views.append((bundle.origins.float(), directions, colours))
            centres.append(ray_focus(bundle.origins.float(), directions))
        centres = torch.stack(centres)
        centre = centres.mean(dim=0)
        axis = F.normalize(torch.cat([d for _, d, _ in views]).mean(dim=0), dim=0)
        e1, e2 = orthonormal_basis(axis)
        spread = torch.cdist(centres, centres).max().item()

        distances = [float(d) for d in np.geomspace(0.15, 6.0, 36)] + [math.inf]
        agreement, mean_pictures, tiles = [], [], []
        tile = 20
        for distance in distances:
            stack, filled = pictures(views, centre, axis, e1, e2, distance, args.pixel_deg, args.half_size)
            count = filled.sum(dim=0)
            everywhere = count >= len(views) - 2
            weight = filled[..., None].float()
            mean = (stack * weight).sum(dim=0) / weight.sum(dim=0).clamp(min=1)
            variance = (((stack - mean) ** 2) * weight).sum(dim=0) / weight.sum(dim=0).clamp(min=1)
            lit = everywhere & (mean.amax(dim=-1) > args.bright)
            # disagreement between photos, as a typical difference in 8-bit photo values
            agreement.append(255.0 * math.sqrt(float(variance.mean(dim=-1)[lit].mean())))
            mean_pictures.append(mean.cpu().numpy())
            per_tile = F.avg_pool2d((variance.mean(dim=-1) * lit)[None, None], tile)[0, 0] / F.avg_pool2d(lit.float()[None, None], tile)[0, 0].clamp(min=1e-6)
            tiles.append(torch.where(F.avg_pool2d(lit.float()[None, None], tile)[0, 0] > 0.3, per_tile, torch.full_like(per_tile, float("nan"))))
        best = int(np.argmin(agreement))
        tiles = torch.stack(tiles)  # [D, T, T]
        usable = ~torch.isnan(tiles).any(dim=0)
        preferred = torch.tensor(distances)[tiles.nan_to_num(float("inf")).argmin(dim=0).cpu()]

        # how far each photo's picture is still shifted against the average of the others at the best distance
        stack, filled = pictures(views, centre, axis, e1, e2, distances[best], args.pixel_deg, args.half_size)
        gray = (stack.mean(dim=-1) * filled).cpu().numpy().astype(np.float32)
        lit_any = gray.mean(axis=0) > args.bright / 2
        ys, xs = np.nonzero(lit_any)
        window = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        shifts = []
        for index in range(len(views)):
            others = np.delete(gray, index, axis=0).mean(axis=0)
            (dx, dy), _ = cv2.phaseCorrelate(np.ascontiguousarray(others[window]), np.ascontiguousarray(gray[index][window]))
            shifts.append(math.hypot(dx, dy) * args.pixel_deg)

    poses = "poses before refinement" if args.initial_poses else "poses as refined in training"
    print(f"{len(views)} photos, {poses}; eye positions span {100 * spread:.1f} cm")
    print("distance (m) -> disagreement between photos on lit pixels (of 255):")
    print("  " + ", ".join(f"{d:.2f}: {a:.1f}" for d, a in list(zip(distances, agreement))[::3]))
    print(f"best overall: {distances[best]:.2f} m with {agreement[best]:.1f}; at infinity {agreement[-1]:.1f}; at {distances[0]:.2f} m {agreement[0]:.1f}")
    near = [d for d, a in zip(distances, agreement) if a <= 1.05 * agreement[best]]
    print(f"distances within 5% of the best agreement: {min(near):.2f} to {max(near):.2f} m")
    values = preferred[usable.cpu()].numpy()
    print(f"preferred distance per {tile * args.pixel_deg:.0f}-degree region ({len(values)} regions): "
          f"min {values.min():.2f}, median {np.median(values):.2f}, max {values.max():.2f} m")
    print("remaining shift of each photo against the others at the best distance (degrees): " + ", ".join(f"{s:.2f}" for s in shifts))
    print(f"  (one photo pixel is about 0.6 degrees; median shift {np.median(shifts):.2f} degrees)")

    figure, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    axes[0].plot(distances[:-1], agreement[:-1], marker="o", ms=3)
    axes[0].axhline(agreement[-1], color="gray", ls="--", lw=1, label="infinitely far")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("assumed distance of the scene from the eye (m)")
    axes[0].set_ylabel("disagreement between photos (of 255)")
    axes[0].set_title(f"{poses}: best at {distances[best]:.2f} m")
    axes[0].legend()
    for axis_, index, title in ((axes[1], 0, f"average picture at {distances[0]:.2f} m"), (axes[2], best, f"at {distances[best]:.2f} m (best)"), (axes[3], len(distances) - 1, "infinitely far")):
        axis_.imshow(np.clip(mean_pictures[index][window] * 2.0, 0, 1))
        axis_.set_title(title)
        axis_.axis("off")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=110)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
