"""
Viewpoints that make sense for a model trained on cornea reflections.

The physical camera never sees the scene directly: every supervised ray starts on a cornea and
travels away from the face. A reconstruction therefore only looks right from (roughly) where an
eye was, looking back out towards the physical camera, which sits at the world origin.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from nerfstudio.cameras.cameras import Cameras, CameraType

# Constant EyeNeRF uses to convert the iris radius in pixels into a distance from the camera (mm).
IRIS_RADIUS_MM = 5.518562874251497


def eye_positions(data_dir: Path) -> List[Tuple[str, np.ndarray]]:
    """(label, world-space position in metres) of every cornea in `transforms_train.json`.

    Mirrors how EyeNeRF's datamanager initialises the cornea positions from the iris ellipses.
    """
    meta = json.loads((Path(data_dir) / "transforms_train.json").read_text())
    width, height = meta["image_width"], meta["image_height"]
    views = []
    for index, frame in enumerate(meta["frames"]):
        cx, cy, rx = frame["ellipse_params"][:3]
        fx = frame["fl_x"]
        depth = IRIS_RADIUS_MM * fx / rx
        x = (cx - width / 2.0) * depth / fx
        y = (cy - height / 2.0) * depth / fx
        position = np.array([-x, -depth, -y]) / 1000.0  # camera frame (mm) -> world frame (m)
        eye = frame.get("order", "eye").replace("_eye", "")
        views.append((f"{index:02d} {Path(frame['file_path']).stem.split('-')[0]} {eye}", position))
    return views


def eye_look_direction(position: np.ndarray) -> np.ndarray:
    """Unit vector from an eye towards the physical camera at the world origin."""
    return -position / np.linalg.norm(position)


def eye_camera(
    position: np.ndarray, fov_deg: float = 100.0, res: int = 512, forward: Optional[np.ndarray] = None
) -> Cameras:
    """Square pinhole camera at an eye, world +z up, looking along `forward` (default: at the physical camera)."""
    forward = eye_look_direction(position) if forward is None else forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    c2w = np.stack([right, up, -forward, position], axis=1)  # nerfstudio cameras look along -z
    focal = 0.5 * res / math.tan(math.radians(fov_deg) / 2.0)
    return Cameras(
        camera_to_worlds=torch.from_numpy(c2w).float()[None],
        fx=focal,
        fy=focal,
        cx=res / 2.0,
        cy=res / 2.0,
        width=res,
        height=res,
        camera_type=CameraType.PERSPECTIVE,
    )


def silence_debug_dumps(model) -> None:
    """EyeNeRF's model writes debugging state dicts to /tmp while rendering; send them elsewhere."""
    if hasattr(model, "base_dir"):
        model.base_dir = tempfile.mkdtemp(prefix="eyenerf_debug_")
