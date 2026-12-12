"""
Zoomed-in eye crops for editing the photos outside this repo (e.g. iris removal), and back again.

  export    cut one enlarged crop per eye per photo and record where each came from
  check     shrink the exported crops back and compare them with the photos (round-trip error)
  subtract  given a reflection-free version of each crop (same framing, any size), write a copy of
            the capture in which the eye pixels hold only the reflection: photo minus clean eye.
            --subtract-in linear subtracts in linear light (how light adds up physically);
            --subtract-in photo subtracts the stored photo values (how the models here add the iris
            to the reflection, and it does not magnify the noise of the clean eye near black).
            With --edited-is-reflection the edited crops already show the reflection alone (iris and
            pupil blacked out) and are used as they are instead of being subtracted.
            --pedestal (with --subtract-in photo) stores the difference plus a constant instead of
            clipping it at zero, for training that corrects the estimated iris (cornea-splat's
            target_pedestal and photo_correction).

The crop is centred on the fitted iris outline. `crops.json` stores, for every crop, the source
photo, the crop's top-left corner and size in the full frame, and the enlargement factor, so an
edited crop can be put back at exactly the pixels it came from.

Usage:
  python scripts/eye_crops.py export --data data/captured_data/capture_2 --out data/captured_data/capture_2_eye_crops
  python scripts/eye_crops.py check  --data data/captured_data/capture_2 --out data/captured_data/capture_2_eye_crops
  python scripts/eye_crops.py subtract --data data/captured_data/capture_2 --out data/captured_data/capture_2_eye_crops \
      --clean data/captured_data/capture_2_eye_crops_cleaniris --capture-out data/captured_data/capture_2_noiris --eyes right_eye
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

def load_photo(path: Path) -> np.ndarray:
    """The photo as uint8 RGB (16-bit files are rounded to 8 bits)."""
    image = tifffile.imread(path)[..., :3]
    if image.dtype != np.uint8:
        image = np.round(image.astype(np.float64) / 65535.0 * 255.0).astype(np.uint8)
    return image


def load_mask(path: Path) -> np.ndarray:
    mask = np.asarray(Image.open(path))
    return (mask if mask.ndim == 2 else mask[..., 0]) > 0


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.clip(x, 0.0, None) ** (1 / 2.4) - 0.055)


def crop_box(frame: dict, width: int, height: int, image_w: int, image_h: int):
    """Top-left corner of a `width` x `height` box centred on the iris outline, kept inside the photo."""
    cx, cy = frame["ellipse_params"][:2]
    x0 = min(max(int(round(cx - width / 2)), 0), image_w - width)
    y0 = min(max(int(round(cy - height / 2)), 0), image_h - height)
    return x0, y0


def export(args) -> None:
    meta = json.loads((args.data / "transforms_train.json").read_text())
    records = []
    for frame in meta["frames"]:
        source = args.data / frame["file_path"]
        photo = load_photo(source)
        x0, y0 = crop_box(frame, args.width, args.height, photo.shape[1], photo.shape[0])
        crop = Image.fromarray(photo[y0 : y0 + args.height, x0 : x0 + args.width])
        big = crop.resize((args.width * args.scale, args.height * args.scale), Image.LANCZOS)
        name = f"{source.name.split('-')[0]}.png"
        target = args.out / frame["order"] / name
        target.parent.mkdir(parents=True, exist_ok=True)
        big.save(target)
        records.append(
            {
                "crop": f"{frame['order']}/{name}",
                "photo": frame["file_path"],
                "mask": frame["mask_path"],
                "eye": frame["order"],
                "x0": x0,
                "y0": y0,
                "width": args.width,
                "height": args.height,
                "scale": args.scale,
            }
        )
    (args.out / "crops.json").write_text(json.dumps({"crops": records}, indent=2))
    print(f"wrote {len(records)} crops ({args.width * args.scale}x{args.height * args.scale}) to {args.out}")


def check(args) -> None:
    records = json.loads((args.out / "crops.json").read_text())["crops"]
    worst = np.inf
    for record in records:
        photo = load_photo(args.data / record["photo"])
        mask = load_mask(args.data / record["mask"])
        box = (slice(record["y0"], record["y0"] + record["height"]), slice(record["x0"], record["x0"] + record["width"]))
        assert mask[box].sum() == mask.sum(), f"{record['crop']}: the crop cuts off part of the eye mask"
        small = Image.open(args.out / record["crop"]).resize((record["width"], record["height"]), Image.LANCZOS)
        diff = (np.asarray(small, dtype=np.float64) - photo[box])[mask[box]] / 255.0
        psnr = -10.0 * np.log10(np.mean(diff**2) + 1e-12)
        worst = min(worst, psnr)
    print(f"{len(records)} crops: every eye mask fully inside its crop; worst round-trip PSNR {worst:.1f} dB")


def gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)


def align(template: np.ndarray, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Affine map W with image(W p) ~ template(p), fitted on `mask` only."""
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7)
    _, warp = cv2.findTransformECC(
        gray(template), gray(image), np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, criteria, mask.astype(np.uint8), 5
    )
    return warp


def clean_eye_on_photo(photo_big: np.ndarray, clean_raw: np.ndarray, ellipse, scale: int, offset: bool = True):
    """The reflection-free eye brought onto the enlarged photo crop, in linear light.

    It is resized, aligned with an affine fit and tone-matched per channel. Alignment and tone are
    estimated only from pixels outside the iris (lids, lashes, white of the eye), which the edit is
    supposed to leave alone. Returns (photo, clean eye, numbers describing the fit).
    """
    h, w = photo_big.shape[:2]
    clean = cv2.resize(clean_raw, (w, h), interpolation=cv2.INTER_LANCZOS4)
    ex, ey, erx, ery = ellipse
    yy, xx = np.mgrid[0:h, 0:w]
    outside = ((xx - ex) / erx) ** 2 + ((yy - ey) / ery) ** 2 > 1.15**2
    warp = align(photo_big, clean, outside)
    aligned = cv2.warpAffine(clean, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    photo_lin, clean_lin = srgb_to_linear(photo_big / 255.0), srgb_to_linear(aligned / 255.0)
    for channel in range(3):
        ours, theirs = photo_lin[..., channel][outside][::7], clean_lin[..., channel][outside][::7]
        if offset:
            gain, shift = np.polyfit(theirs, ours, 1)
        else:  # brightness scale only, so that black stays black
            gain, shift = float((theirs * ours).sum() / (theirs * theirs).sum()), 0.0
        clean_lin[..., channel] = gain * clean_lin[..., channel] + shift
    untouched = 255.0 * (linear_to_srgb(np.clip(photo_lin, 0, 1)) - linear_to_srgb(np.clip(clean_lin, 0, 1)))[outside]
    stats = {
        "shift": float(np.linalg.norm(warp @ np.array([ex, ey, 1.0]) - np.array([ex, ey]))) / scale,
        "untouched_rms": float(np.sqrt((untouched**2).mean())),
    }
    return photo_lin, clean_lin, stats


def subtract(args) -> None:
    meta = json.loads((args.data / "transforms_train.json").read_text())
    frames = {frame["mask_path"]: frame for frame in meta["frames"]}
    records = [r for r in json.loads((args.out / "crops.json").read_text())["crops"] if r["eye"] in args.eyes]
    args.capture_out.mkdir(parents=True, exist_ok=True)
    photos, eyes = {}, []
    for record in records:
        stem = Path(record["crop"]).stem
        found = [p for p in (args.clean / record["crop"]).parent.glob(stem + ".*") if p.suffix in (".jpg", ".png", ".webp")]
        if not found:
            print(f"{record['crop']}: no clean image, leaving this eye as it is in the photo")
            continue
        s, w, h, x0, y0 = record["scale"], record["width"], record["height"], record["x0"], record["y0"]
        cx, cy, rx, ry = frames[record["mask"]]["ellipse_params"][:4]
        photo_big = np.asarray(Image.open(args.out / record["crop"]).convert("RGB")).astype(np.float64)
        clean_raw = np.asarray(Image.open(found[0]).convert("RGB"))
        ellipse = ((cx - x0) * s, (cy - y0) * s, rx * s, ry * s)
        photo_lin, clean_lin, stats = clean_eye_on_photo(photo_big, clean_raw, ellipse, s, offset=not args.edited_is_reflection)
        if record["photo"] not in photos:
            original = tifffile.imread(args.data / record["photo"])[..., :3]
            photos[record["photo"]] = original.astype(np.uint16) * 257 if original.dtype == np.uint8 else original.copy()
        if args.edited_is_reflection:
            difference = clean_lin
        elif args.subtract_in == "photo":
            difference = linear_to_srgb(np.clip(photo_lin, 0, 1)) - linear_to_srgb(np.clip(clean_lin, 0, 1))
        else:
            difference = photo_lin - clean_lin
        eyes.append(
            {
                "record": record,
                "stats": stats,
                "mask": load_mask(args.data / record["mask"])[y0 : y0 + h, x0 : x0 + w],
                "photo": srgb_to_linear(photos[record["photo"]][y0 : y0 + h, x0 : x0 + w] / 65535.0),
                "clean": cv2.resize(clean_lin, (w, h), interpolation=cv2.INTER_AREA),
                # photo minus this photo's own clean eye, averaged down to photo pixels before clipping
                "signed": cv2.resize(difference, (w, h), interpolation=cv2.INTER_AREA),
            }
        )

    tiles = []
    for eye in eyes:
        record, mask = eye["record"], eye["mask"]
        w, h, x0, y0 = record["width"], record["height"], record["x0"], record["y0"]
        in_photo_values = args.subtract_in == "photo" and not args.edited_is_reflection
        reflection = np.clip(eye["signed"], 0.0, 1.0) if in_photo_values else linear_to_srgb(np.clip(eye["signed"], 0.0, 1.0))
        stored = np.clip(eye["signed"] + args.pedestal, 0.0, 1.0) if in_photo_values and args.pedestal > 0 else reflection
        photos[record["photo"]][y0 : y0 + h, x0 : x0 + w][mask] = np.round(stored[mask] * 65535.0).astype(np.uint16)
        negative = 100.0 * (eye["signed"].mean(-1) < (-2.0 / 255.0 if in_photo_values else -0.004))[mask].mean()
        kept = 100.0 * srgb_to_linear(reflection)[mask].mean() / eye["photo"][mask].mean()
        print(
            f"{record['crop']}: shift {eye['stats']['shift']:.2f} photo px, untouched-area difference "
            f"{eye['stats']['untouched_rms']:.1f}/255, negative {negative:.0f}% of eye pixels, light kept {kept:.0f}%"
        )
        ys, xs = np.nonzero(mask)
        cyc, cxc = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2

        def tile(image):
            return np.clip(image[cyc - 130 : cyc + 130, cxc - 150 : cxc + 150] * 255.0, 0, 255).astype(np.uint8)

        shown = np.where(mask[..., None], reflection, 0.0)
        tiles.append(
            [
                tile(linear_to_srgb(eye["photo"])),
                tile(linear_to_srgb(np.clip(eye["clean"], 0, 1))),
                tile(shown),
                tile(linear_to_srgb(np.clip(srgb_to_linear(shown) * 3.0, 0, 1))),
            ]
        )

    for name in ("transforms_train.json", "transforms_test.json"):
        shutil.copy(args.data / name, args.capture_out / name)
    if not (args.capture_out / "train_masks").exists():
        shutil.copytree(args.data / "train_masks", args.capture_out / "train_masks")
    for frame in meta["frames"]:
        target = args.capture_out / frame["file_path"]
        if frame["file_path"] in photos:
            tifffile.imwrite(target, photos.pop(frame["file_path"]), compression="zlib")
        elif not target.exists():
            shutil.copy(args.data / frame["file_path"], target)
    if tiles:
        sheet = np.concatenate([np.concatenate([t[row] for t in tiles], axis=1) for row in range(4)], axis=0)
        Image.fromarray(sheet).save(args.capture_out / "reflection_check.png")
        print(f"rows of {args.capture_out / 'reflection_check.png'}: photo, clean eye from the model, reflection, reflection 3x brighter")
    print(f"wrote capture to {args.capture_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["export", "check", "subtract"])
    parser.add_argument("--data", type=Path, required=True, help="capture folder with transforms_train.json")
    parser.add_argument("--out", type=Path, required=True, help="folder for the crops and crops.json")
    parser.add_argument("--width", type=int, default=736, help="crop width in photo pixels")
    parser.add_argument("--height", type=int, default=414, help="crop height in photo pixels")
    parser.add_argument("--scale", type=int, default=3, help="enlargement factor of the saved crop")
    parser.add_argument("--clean", type=Path, help="subtract: folder with the reflection-free crops (same names as the crops)")
    parser.add_argument("--capture-out", type=Path, help="subtract: folder for the new capture")
    parser.add_argument("--eyes", nargs="+", default=["right_eye"], help="subtract: which eyes to replace")
    parser.add_argument("--subtract-in", choices=["linear", "photo"], default="linear", help="subtract: see the top of this file")
    parser.add_argument("--edited-is-reflection", action="store_true", help="subtract: the edited crops are the reflection itself")
    parser.add_argument("--pedestal", type=float, default=0.0, help="subtract: constant added to the stored difference (see the top of this file)")
    arguments = parser.parse_args()
    {"export": export, "check": check, "subtract": subtract}[arguments.command](arguments)
