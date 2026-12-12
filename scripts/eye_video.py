"""
A video in the style of the EyeNeRF project page: the whole photo, a zoom into one eye, the model's
render fading in over the reflection, the photo fading to black while the viewpoint moves around,
and the same in reverse.

    python scripts/eye_video.py --load-config outputs/<...>/config.yml --output outputs/videos/<name>.mp4

`--view` is an index into transforms_train.json (which eye of which photo). The render is a pinhole
view from that eye's position. `--look x,y` names the photo pixel whose reflected ray the view is
centred on (default: the iris centre, which looks back at the physical camera). The render is
mirrored and scaled so that it lies over the reflection it reproduces; the placement is a
least-squares fit to the rays the model was trained on for that eye.

While the photo is hidden the viewpoint goes round a closed loop through the starting eye position,
inside the range the trained eye positions cover, without turning. For a run trained on processed
photos (iris removed), `--photo-from` shows the original capture instead.

Works for `cornea`, `cornea-nerf`, `cornea-splat` and `cornea-spaghetti` checkpoints. Needs ffmpeg.
Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import tifffile
import torch

from eyenerf.eye_views import eye_positions, silence_debug_dumps
from nerfstudio.utils.eval_utils import eval_setup
from render_eye_views import render_from

FPS = 30
WIDTH, HEIGHT = 1920, 1080
HOLD = 0.5  # seconds on the whole photo at each end
ZOOM = 2.6  # seconds to zoom in (and out)
FADE = 0.8  # seconds for the render to appear, and then for the photo to go
OVERLAP = 0.3  # the render starts to appear this long before the zoom ends
LOOP = 3.5  # seconds for one trip round the loop of viewpoints
LOOPS = 2


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def ramped(x: float, ramp: float) -> float:
    """0..1 at constant speed, except for speeding up over the first `ramp` and slowing over the last."""
    x = min(max(x, 0.0), 1.0)
    if x < ramp:
        return 0.5 * x * x / ramp / (1.0 - ramp)
    if x > 1.0 - ramp:
        return 1.0 - 0.5 * (1.0 - x) ** 2 / ramp / (1.0 - ramp)
    return (x - 0.5 * ramp) / (1.0 - ramp)


def timeline() -> List[Tuple[float, float, float, float]]:
    """Per frame: zoom progress, photo opacity, render opacity (all 0..1) and loops travelled."""
    render_in = HOLD + ZOOM - OVERLAP
    photo_out = render_in + FADE
    travel = photo_out + FADE
    total = 2.0 * travel + LOOP * LOOPS
    count = int(round(total * FPS)) + 1
    frames = []
    for index in range(count):
        t = index / FPS
        mirrored = min(t, total - t)  # the second half plays the first half backwards
        frames.append(
            (
                smoothstep((mirrored - HOLD) / ZOOM),
                1.0 - smoothstep((mirrored - photo_out) / FADE),
                smoothstep((mirrored - render_in) / FADE),
                LOOPS * ramped((t - travel) / (LOOP * LOOPS), ramp=0.08),
            )
        )
    return frames


def photo_pyramid(photo: np.ndarray, levels: int = 5) -> List[np.ndarray]:
    pyramid = [photo]
    for _ in range(levels - 1):
        pyramid.append(cv2.resize(pyramid[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    return pyramid


def photo_view(pyramid: List[np.ndarray], zoom: float, centre: np.ndarray) -> np.ndarray:
    """The photo with `centre` (photo px) mid-frame and each photo px spanning `zoom` video px: float [H, W, 3]."""
    level = min(max(-math.log2(zoom), 0.0), len(pyramid) - 1.0)
    low = int(math.floor(level))
    views = []
    for index in sorted({low, min(low + 1, len(pyramid) - 1)}):
        step = 2.0**index  # photo px per px of this level
        scale = zoom * step
        matrix = np.array(
            [
                [scale, 0.0, zoom * (0.5 * step - 0.5 - centre[0]) + (WIDTH - 1) / 2.0],
                [0.0, scale, zoom * (0.5 * step - 0.5 - centre[1]) + (HEIGHT - 1) / 2.0],
            ]
        )
        flags = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_LINEAR
        views.append(cv2.warpAffine(pyramid[index], matrix, (WIDTH, HEIGHT), flags=flags).astype(np.float32))
    return views[0] if len(views) == 1 else views[0] + (level - low) * (views[1] - views[0])


def dataset_index(datamanager, frame: dict) -> int:
    """Where the eye-view `frame` of transforms_train.json sits in the run's training set (runs on one eye skip the other)."""
    stem = Path(frame["file_path"]).stem
    cx, cy = frame["ellipse_params"][:2]
    centres = datamanager.eye_centers.cpu().numpy()  # (row, col)
    for index, filename in enumerate(datamanager.train_dataparser_outputs.image_filenames):
        if Path(filename).stem == stem and abs(centres[index][1] - cx) < 3 and abs(centres[index][0] - cy) < 3:
            return index
    raise SystemExit("this run was not trained on that eye-view")


def fit_placement(pixels: np.ndarray, directions: np.ndarray, axes: np.ndarray, fov: float, res: int):
    """Where a pinhole render with camera `axes` (right, up, forward) lies on the photo.

    `pixels` are (row, col) of the trained rays and `directions` their unit directions after the
    cornea. Returns (mirror, scale, x, y): render pixel (u, v) lies at photo pixel
    (x + mirror * scale * (u - c), y + scale * (v - c)) with c the render's centre, and the RMS
    error of that in photo px.
    """
    right, up, forward = axes
    depth = directions @ forward
    focal = 0.5 * res / math.tan(math.radians(fov) / 2.0)
    centre = (res - 1) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        u = focal * (directions @ right) / depth
        v = -focal * (directions @ up) / depth
    inside = (depth > 0.2) & (np.abs(u) < res / 2.0) & (np.abs(v) < res / 2.0)
    if inside.sum() < 100:
        raise SystemExit("the view does not overlap the reflection; check --look and --fov")
    u, v, rows, cols = u[inside], v[inside], pixels[inside, 0], pixels[inside, 1]
    best = None
    for mirror in (1.0, -1.0):
        zeros, ones = np.zeros_like(u), np.ones_like(u)
        design = np.concatenate([np.stack([mirror * u, ones, zeros], 1), np.stack([v, zeros, ones], 1)])
        target = np.concatenate([cols, rows])
        solution, *_ = np.linalg.lstsq(design, target, rcond=None)
        error = float(np.sqrt(np.mean((design @ solution - target) ** 2) * 2.0))
        if solution[0] > 0 and (best is None or error < best[1]):
            best = ((mirror, *solution), error)
    if best is None:
        raise SystemExit("could not place the render on the photo")
    (mirror, scale, x, y), error = best
    return (mirror, scale, x, y, centre), error


def sway_offsets(trained: np.ndarray, start: np.ndarray, count: int) -> np.ndarray:
    """`count` offsets (metres) round a closed loop that leaves from `start` and circles the middle of `trained`."""
    middle = trained.mean(axis=0)
    _, _, components = np.linalg.svd(trained - middle)
    plane = components[:2]  # the two directions the eye moved most in
    radial = plane.T @ (plane @ (start - middle))
    if np.linalg.norm(radial) > 1e-3:
        across = np.cross(np.cross(plane[0], plane[1]), radial)
        across /= np.linalg.norm(across)
    else:
        across = plane[0]
    across = across * 0.8 * np.abs((trained - middle) @ across).max()
    angle = 2.0 * math.pi * np.arange(count)[:, None] / count
    return radial * (np.cos(angle) - 1.0) + across * np.sin(angle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=".mp4")
    parser.add_argument("--view", type=int, default=0, help="index into transforms_train.json")
    parser.add_argument("--photo-from", type=Path, help="capture folder to show the photo from (default: the run's own data)")
    parser.add_argument("--look", help="photo pixel x,y whose reflection the render is centred on (default: the iris centre)")
    parser.add_argument("--fov", type=float, default=60.0, help="field of view of the render (degrees)")
    parser.add_argument("--res", type=int, default=768, help="the render is res x res pixels")
    parser.add_argument("--square", type=int, default=960, help="size of the render on screen at full zoom (video px)")
    parser.add_argument("--render-gain", type=float, default=1.0, help="brightness multiplier for the render")
    args = parser.parse_args()

    _, pipeline, _, _ = eval_setup(args.load_config, eval_num_rays_per_chunk=1 << 15, test_mode="val")
    model, datamanager = pipeline.model, pipeline.datamanager
    silence_debug_dumps(model)
    pipeline.eval()
    data_dir = Path(datamanager.get_datapath())
    frames = json.loads((data_dir / "transforms_train.json").read_text())["frames"]
    frame = frames[args.view]
    views = eye_positions(data_dir)
    label = views[args.view][0]
    eye = label.split()[-1]

    # The rays this eye-view was trained on: where on the photo each starts, and where it goes after the cornea.
    with torch.no_grad():
        bundle, ray_indices, _, mask = datamanager.next_train(dataset_index(datamanager, frame), get_all=True)
    pixels = (ray_indices if mask is None else ray_indices[mask.cpu()])[:, 1:].cpu().numpy().astype(np.float64)
    directions = torch.nn.functional.normalize(bundle.directions, dim=-1).cpu().numpy().astype(np.float64)
    position = bundle.origins.mean(dim=0).cpu().numpy().astype(np.float64)

    look = np.array([float(v) for v in args.look.split(",")]) if args.look else np.array(frame["ellipse_params"][:2])
    near = np.hypot(pixels[:, 1] - look[0], pixels[:, 0] - look[1]) < 3.0
    if not near.any():
        raise SystemExit("--look is not on a pixel this eye-view was trained on")
    forward = directions[near].mean(axis=0)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(right, forward), forward])
    (mirror, scale, x, y, render_centre), fit_error = fit_placement(pixels, directions, axes, args.fov, args.res)

    # One trip round the loop of viewpoints.
    trained = np.array([p for name, p in views if name.endswith(eye)])
    loop = int(round(LOOP * FPS))
    offsets = sway_offsets(trained, views[args.view][1], loop)
    renders = []
    for number, offset in enumerate(offsets):
        rgb = render_from(model, position + offset, args.fov, args.res, forward=forward)
        renders.append(np.clip(rgb.astype(np.float32) * args.render_gain, 0.0, 255.0))
        if number % 20 == 0:
            print(f"rendered viewpoint {number + 1} of {loop}", flush=True)
    opaque = np.ones((args.res, args.res), dtype=np.float32)

    photo = tifffile.imread((args.photo_from or data_dir) / frame["file_path"])
    photo = (photo[..., :3].astype(np.float32) / np.iinfo(photo.dtype).max * 255.0).round().astype(np.uint8)
    pyramid = photo_pyramid(photo)
    photo_centre = np.array([photo.shape[1] - 1, photo.shape[0] - 1]) / 2.0
    target = np.array([x, y])  # where the middle of the render lies on the photo
    zoom_out = max(WIDTH / photo.shape[1], HEIGHT / photo.shape[0])
    zoom_in = args.square / (args.res * scale)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS)]
        + ["-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p"]
        + ["-movflags", "+faststart", str(args.output)],
        stdin=subprocess.PIPE,
    )
    schedule = timeline()
    for progress, photo_opacity, render_opacity, travelled in schedule:
        zoom = zoom_out * (zoom_in / zoom_out) ** progress
        # The eye drifts to mid-frame at a steady rate while the zoom runs.
        centre = target - (target - photo_centre) * (zoom_out / zoom) * (1.0 - progress)
        image = photo_view(pyramid, zoom, centre) * photo_opacity if photo_opacity > 0 else np.zeros((HEIGHT, WIDTH, 3), np.float32)
        if render_opacity > 0:
            matrix = np.array(
                [
                    [zoom * mirror * scale, 0.0, zoom * (x - mirror * scale * render_centre - centre[0]) + (WIDTH - 1) / 2.0],
                    [0.0, zoom * scale, zoom * (y - scale * render_centre - centre[1]) + (HEIGHT - 1) / 2.0],
                ]
            )
            render = renders[int(round(travelled * loop)) % loop]
            layer = cv2.warpAffine(render, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC)
            cover = render_opacity * cv2.warpAffine(opaque, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)[..., None]
            image = image * (1.0 - cover) + layer * cover
        encoder.stdin.write(np.clip(image, 0.0, 255.0).round().astype(np.uint8).tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg failed")

    side = args.res * scale
    reach = np.linalg.norm(offsets, axis=-1).max()
    nearest = np.linalg.norm((views[args.view][1] + offsets)[:, None] - trained[None], axis=-1).min(axis=1).max()
    print(f"photo and eye: {label}, shown from {args.photo_from or data_dir}; model trained on {data_dir}")
    print(f"render: {args.fov:.0f} degree field of view, {'mirrored, ' if mirror < 0 else ''}gain {args.render_gain}")
    print(f"it covers {side:.0f} x {side:.0f} photo px centred on ({x:.0f}, {y:.0f}); fit error {fit_error:.1f} photo px RMS")
    print(f"viewpoints: {loop} round a loop reaching {100 * reach:.1f} cm from the start, at most {100 * nearest:.1f} cm from a trained position ({len(trained)} {eye}-eye positions)")
    print(f"wrote {args.output}: {len(schedule)} frames, {len(schedule) / FPS:.1f} s at {FPS} fps, {WIDTH}x{HEIGHT}")


if __name__ == "__main__":
    main()
