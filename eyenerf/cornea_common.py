"""Pieces shared by the models that splat the scene reflected in a cornea."""

from __future__ import annotations

import json
import math
from pathlib import Path

import tinycudann as tcnn
import torch
import torch.nn.functional as F

from eyenerf.segment_renderer import orthonormal_basis


def sample_cap(axis: torch.Tensor, half_angle_deg: float, n: int) -> torch.Tensor:
    """`n` unit vectors uniformly distributed (in solid angle) within `half_angle_deg` of `axis`."""
    cos_max = math.cos(math.radians(half_angle_deg))
    z = 1.0 - torch.rand(n, device=axis.device) * (1.0 - cos_max)
    phi = 2.0 * math.pi * torch.rand(n, device=axis.device)
    s = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    e1, e2 = orthonormal_basis(axis)
    return (s * torch.cos(phi))[:, None] * e1 + (s * torch.sin(phi))[:, None] * e2 + z[:, None] * axis


@torch.no_grad()
def ray_focus(origins: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Least-squares point closest to all rays: the eye's effective centre of projection."""
    d = F.normalize(directions, dim=-1)
    proj = torch.eye(3, device=d.device)[None] - d[:, :, None] * d[:, None, :]
    lhs = proj.sum(dim=0)
    rhs = (proj @ origins[:, :, None]).sum(dim=0)[:, 0]
    return torch.linalg.solve(lhs, rhs)


class IrisTextureMixin:
    """EyeNeRF's iris texture: a 2D field in eye coordinates that is added to the reflection.

    The model using it needs `config.nonnegative_texture` and must call `build_iris_texture()`
    from `populate_modules`.
    """

    def build_iris_texture(self) -> None:
        # Same tiny-cuda-nn hash-grid texture network EyeNeRF uses for the iris.
        with open(Path(__file__).resolve().parent.parent / "config_hash.json") as config_file:
            texture_config = json.load(config_file)
        self.texture_model_left = tcnn.NetworkWithInputEncoding(
            n_input_dims=2,
            n_output_dims=3,
            encoding_config=texture_config["encoding"],
            network_config=texture_config["network"],
        )

    def get_iris_texture(self, eye_coord_frac: torch.Tensor) -> torch.Tensor:
        texture_coord = torch.clip(eye_coord_frac, min=-1.0, max=1.0) * 0.5 + 0.5
        raw = self.texture_model_left(texture_coord).float()
        if not self.config.nonnegative_texture:
            return raw
        # The iris can only add light to the reflection. Without this, scene + texture is only
        # determined up to a constant: the texture goes negative and the scene turns into haze.
        return F.softplus(raw, beta=20.0)

    def _rotated_textures(self, eye_coord_frac: torch.Tensor, num_angles: int = 20) -> torch.Tensor:
        """Texture evaluated at randomly rotated copies of the eye coordinates: [angles, points, 3]."""
        angles = 2.0 * math.pi * torch.rand(num_angles, device=eye_coord_frac.device)
        cos_t, sin_t = torch.cos(angles), torch.sin(angles)
        rots = torch.stack([torch.stack([cos_t, sin_t], dim=-1), torch.stack([-sin_t, cos_t], dim=-1)], dim=-1)
        rotated = torch.matmul(rots[:, None], eye_coord_frac.unsqueeze(-1)).squeeze(-1)
        return self.get_iris_texture(rotated.reshape(-1, 2)).reshape(num_angles, -1, 3)

    @staticmethod
    def rotational_loss(texture_rot: torch.Tensor) -> torch.Tensor:
        """EyeNeRF's radial prior: penalise texture values that are outliers along a ring."""
        p90 = torch.quantile(texture_rot, q=0.9, dim=0).unsqueeze(0)
        p10 = torch.quantile(texture_rot, q=0.1, dim=0).unsqueeze(0)
        pts_std = torch.std(texture_rot, dim=0).unsqueeze(0)
        bad_pts = torch.logical_or(texture_rot > p90 + pts_std, texture_rot < p10 - pts_std).any(dim=-1)
        bad_color = (texture_rot - texture_rot.mean(dim=0, keepdim=True))[bad_pts]
        if bad_color.numel() == 0:
            return texture_rot.sum() * 0.0
        return (bad_color**2).mean()
