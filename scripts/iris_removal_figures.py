"""
Pictures of the iris removal for one eye crop, each written as its own file:

  <name>_original.png                     the enlarged crop that was given to the image model
  <name>_<model>_without_reflection.png   the model's reflection-free eye, brought onto the crop
  <name>_<model>_reflection.png           the crop minus that eye: what is left is the reflection

    python scripts/iris_removal_figures.py --data data/captured_data/capture_2 \
        --crops data/captured_data/capture_2_eye_crops --crop right_eye/DSC00310.png \
        --clean nano_banana=data/captured_data/capture_2_eye_crops_cleaniris \
                muse=data/captured_data/capture_2_eye_crops_cleaniris_muse \
        --output-dir outputs/renders/iris_removal

The model's eye is resized, aligned and tone-matched to the crop exactly as `eye_crops.py subtract`
does before subtracting, and the subtraction is done on the stored photo values
(`--subtract-in photo`), clipped at zero. Inside the fitted eye mask this is what training sees;
`--mask-reflection` blacks out everything outside that mask. Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from eye_crops import clean_eye_on_photo, linear_to_srgb, load_mask


def save(image: np.ndarray, path: Path) -> None:
    """Write photo values in 0..1 as an 8-bit PNG."""
    Image.fromarray(np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)).save(path)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="capture folder with transforms_train.json")
    parser.add_argument("--crops", type=Path, required=True, help="folder written by `eye_crops.py export`")
    parser.add_argument("--crop", required=True, help="which crop, as named in crops.json, e.g. right_eye/DSC00310.png")
    parser.add_argument("--clean", nargs="+", required=True, help="NAME=folder with that model's reflection-free crops")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mask-reflection", action="store_true", help="black out the reflection picture outside the eye mask")
    parser.add_argument("--reflection-gain", type=float, default=1.0, help="brightness multiplier for the reflection picture")
    args = parser.parse_args()

    record = next(r for r in json.loads((args.crops / "crops.json").read_text())["crops"] if r["crop"] == args.crop)
    frames = json.loads((args.data / "transforms_train.json").read_text())["frames"]
    frame = next(f for f in frames if f["mask_path"] == record["mask"])
    scale, x0, y0 = record["scale"], record["x0"], record["y0"]
    cx, cy, rx, ry = frame["ellipse_params"][:4]
    ellipse = ((cx - x0) * scale, (cy - y0) * scale, rx * scale, ry * scale)

    photo = np.asarray(Image.open(args.crops / args.crop).convert("RGB")).astype(np.float64)
    height, width = photo.shape[:2]
    mask = load_mask(args.data / record["mask"])[y0 : y0 + record["height"], x0 : x0 + record["width"]]
    mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = f"{Path(args.crop).stem}_{record['eye']}"
    save(photo / 255.0, args.output_dir / f"{name}_original.png")
    for spec in args.clean:
        model, folder = spec.split("=", 1)
        stem = Path(args.crop).with_suffix("")
        found = [p for p in (Path(folder) / stem).parent.glob(stem.name + ".*") if p.suffix in (".jpg", ".png", ".webp")]
        if not found:
            raise SystemExit(f"{folder} has no reflection-free version of {args.crop}")
        clean_raw = np.asarray(Image.open(found[0]).convert("RGB"))
        photo_lin, clean_lin, stats = clean_eye_on_photo(photo, clean_raw, ellipse, scale)
        original, clean = linear_to_srgb(np.clip(photo_lin, 0, 1)), linear_to_srgb(np.clip(clean_lin, 0, 1))
        reflection = np.clip(original - clean, 0.0, 1.0) * args.reflection_gain
        if args.mask_reflection:
            reflection = np.where(mask[..., None], reflection, 0.0)
        save(clean, args.output_dir / f"{name}_{model}_without_reflection.png")
        save(reflection, args.output_dir / f"{name}_{model}_reflection.png")
        print(
            f"{model}: output {clean_raw.shape[1]}x{clean_raw.shape[0]} px from {found[0]}, moved {stats['shift']:.2f} photo px to "
            f"align; outside the iris it differs from the crop by {stats['untouched_rms']:.1f}/255 RMS"
        )


if __name__ == "__main__":
    main()
