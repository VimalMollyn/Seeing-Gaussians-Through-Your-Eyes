"""
Spaghetti Splatting through the EyeNeRF cornea-reflection model.

Spaghetti Splatting (Shramko et al., arXiv:2611.12716) generalises 3D Gaussian splatting from
points to curves: each primitive is a line segment of learnable length convolved with an
anisotropic Gaussian kernel, rendered with a closed-form volume integral. This model trains such
primitives on the rays EyeNeRF reflects off the cornea.

What is taken from the paper
  * the primitive and its closed-form optical depth (their Eqs. 6-19), with opacity
    1 - exp(-optical depth), each segment composited as its own primitive;
  * anti-aliasing with the two filters of Mip-Splatting (their Sec. 3.5): a kernel cannot be
    finer than the photos resolve at its depth, and its projection is widened by a ray's
    footprint;
  * population control in the style of 3DGS-MCMC (their Sec. 3.6): primitives whose opacity
    dies are moved onto live ones, which are split in two if long and cloned if short, plus the
    opacity / width regularisers of 3DGS-MCMC.

What differs, because the paper's code and supplement were not available when this was written
  * Rendering. The paper rasterizes into pinhole images with a per-segment linearisation. Here
    the closed form is evaluated exactly along every reflected ray (see segment_renderer.py),
    so no virtual pinhole camera stands in for the cornea as it does in cornea-splat.
  * Density parameterisation. The paper says only that density "follows the support of its
    kernel". Here the learned opacity is the opacity through the middle of the stroke when seen
    side-on through its thinnest kernel axis, so it means the same thing for every length.
  * Not implemented: joining segments into polylines (their endpoint-attraction loss and
    merging), the Beta kernel, and the Spherical Voronoi colour model (spherical harmonics are
    used, as in cornea-splat). The split/clone threshold is a guess.
  * Population control is tamer than 3DGS-MCMC's. Eye reflections constrain depth weakly, so a
    haze of faint overlapping primitives explains the photos almost as well as surfaces do.
    With plain 3DGS-MCMC the scene slid into that haze: every relocation halves the opacity of
    its target, the halves soon fade below the "dead" threshold themselves, and by step 10,000
    half of all segments were being relocated every round. Here a segment is only divided if
    each piece keeps `min_piece_opacity`; faded segments that cannot be placed wait, invisible,
    until one can. The exploration noise is off by default: it shakes exactly the faint
    primitives, which in this setting was most of them.

Data, cornea geometry, pose optimisation and the iris texture are EyeNeRF's, as in cornea-splat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn.functional as F
from torch.nn import Parameter

from eyenerf.cornea_common import IrisTextureMixin, ray_focus, sample_cap
from eyenerf.segment_renderer import MIN_TAU, render_segments, stroke_gain
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.models.splatfacto import RGB2SH
from nerfstudio.utils.math import components_from_spherical_harmonics
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class CorneaSpaghettiModelConfig(ModelConfig):
    """Spaghetti Splatting, trained through cornea reflections."""

    _target: Type = field(default_factory=lambda: CorneaSpaghettiModel)
    enable_collider: bool = False

    # --- primitives ---
    num_segments: int = 60_000
    """Number of segments the model may use. Those not in use wait in reserve, invisible."""
    sh_degree: int = 2
    """Degree of the spherical harmonics that give each segment a view-dependent colour."""

    # --- initialisation around the eye (as in cornea-splat) ---
    init_near: float = 0.2
    """Closest distance from the eye (metres) at which segments are initialised."""
    init_far: float = 8.0
    """Farthest distance from the eye (metres) at which segments are initialised."""
    init_cone: float = 100.0
    """Half-angle (degrees) of the cone around the mean reflected direction that is seeded."""
    init_opacity: float = 0.5
    init_scale: float = 0.1
    """Initial opacity, and initial kernel width as a fraction of the distance to neighbouring
    segments: 3DGS-MCMC's values. Splatfacto's (0.1 and 1) start the scene as a fog in which
    every ray crosses hundreds of faint primitives. Relocation then keeps halving the opacity
    of whatever is most opaque, the fog never condenses, and this renderer pays for every
    overlapping pair."""
    near_plane: float = 0.15
    """Segments closer than this (metres) to any eye count as dead and are relocated. Without it
    the optimiser parks primitives right in front of each eye, where no other view can
    contradict them."""
    max_scale: float = 1.5
    """Segments whose kernel is wider than this (metres) count as dead and are relocated."""

    # --- rendering ---
    rays_per_step: int = 16384
    """Most reflected rays of the current eye-view used per training step (0 = all of them)."""
    max_candidates: int = 5_000_000
    max_blend_pairs: int = 2_500_000
    """Work limits of a training step, in (ray, segment) pairs examined and blended. When the
    chosen rays would need more, fewer rays are used that step, so time and memory per step
    stay bounded while the scene is still a fog of overlapping primitives."""
    filter_angle: float = 0.003
    """Standard deviation (radians) of the blur added to every projected kernel: the footprint
    of a ray. A photo pixel on the cornea spans about 0.01 rad of reflected direction in the
    sample captures; this is a third of that (Mip-Splatting's 2D filter, variance 0.1 pixel^2)."""
    min_kernel_angle: float = 0.0045
    """Smallest kernel standard deviation, as an angle (radians) seen from the nearest training
    eye: nothing finer can be resolved by the photos (Mip-Splatting's 3D filter, variance 0.2
    pixel^2). Without this floor a kernel can shrink to nothing while its opacity grows to
    compensate, because under the ray-footprint blur only the product of the two is visible."""
    cell_angle: float = 0.02
    """Angular size (radians) of the culling grid cells."""
    max_pairs: int = 4_000_000
    """Candidate (ray, segment) pairs examined at once; lower it if the GPU runs out of memory."""

    # --- population control (3DGS-MCMC, extended to segments as in the paper) ---
    refine_every: int = 100
    refine_start: int = 500
    refine_stop: int = 25_000
    """Relocation and exploration noise stop here; the paper stops 5k iterations before the end."""
    dead_opacity: float = 0.005
    """A segment whose opacity falls to this is relocated."""
    split_length: float = 2.0
    """A relocation target longer than this many sqrt(2) kernel standard deviations is split
    into pieces; a shorter one is cloned."""
    min_piece_opacity: float = 0.1
    """A segment is divided only into pieces that each keep at least this opacity."""
    noise_lr: float = 0.0
    """Scale of 3DGS-MCMC's exploration noise on nearly-dead segments (their value is 5e5)."""
    opacity_reg: float = 0.01
    scale_reg: float = 0.01
    """Weights of the mean opacity and mean kernel width penalties (3DGS-MCMC's values)."""

    # --- iris texture, as in EyeNeRF ---
    use_texture_field: bool = True
    """Model the iris texture with a 2D field in eye coordinates and add it to the reflection."""
    rot_loss_mult: float = 0.1
    """Weight of EyeNeRF's radial-symmetry prior on the iris texture."""
    rot_loss_points: int = 4096
    """Number of rays per step used for the radial-symmetry prior."""
    nonnegative_texture: bool = True
    """Constrain the iris texture to be >= 0 (EyeNeRF leaves it unconstrained)."""


def _rotation_matrices(quats: torch.Tensor) -> torch.Tensor:
    w, x, y, z = F.normalize(quats, dim=-1).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


def _inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 20.0, x, torch.log(torch.expm1(x.clamp(min=1e-10, max=20.0))))


class CorneaSpaghettiModel(Model, IrisTextureMixin):
    """Gaussian-convolved line segments supervised by cornea reflections."""

    config: CorneaSpaghettiModelConfig

    def populate_modules(self):
        super().populate_modules()
        n = self.config.num_segments
        # Placeholders: the segments are placed around the eye on the first training batch.
        self.ends = Parameter(torch.zeros(n, 2, 3))  # the two end points of every segment
        self.log_scales = Parameter(torch.zeros(n, 3))  # kernel standard deviations (log)
        self.quats = Parameter(F.normalize(torch.randn(n, 4), dim=-1))  # kernel orientation
        self.opacities = Parameter(torch.full((n, 1), math.log(self.config.init_opacity / (1 - self.config.init_opacity))))
        self.features_dc = Parameter(torch.zeros(n, 3))
        self.features_rest = Parameter(torch.zeros(n, (self.config.sh_degree + 1) ** 2 - 1, 3))
        self.build_iris_texture()
        self.register_buffer("seeded", torch.zeros((), dtype=torch.bool))
        # Centre of projection of each eye-view, filled in as views are seen (NaN until then).
        self.register_buffer("eye_centers", torch.full((self.num_train_data, 3), float("nan")))
        self.step = 0
        self.last_relocated = 0

    @property
    def num_segments(self) -> int:
        return self.ends.shape[0]

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        return {
            "xyz": [self.ends],
            "features_dc": [self.features_dc],
            "features_rest": [self.features_rest],
            "opacity": [self.opacities],
            "scaling": [self.log_scales],
            "rotation": [self.quats],
            "texture": list(self.texture_model_left.parameters()),
        }

    # ------------------------------------------------------------------ initialisation

    @torch.no_grad()
    def _seed_segments(self, origins: torch.Tensor, directions: torch.Tensor) -> None:
        """Scatter short, dark, faint segments through the part of space the eye can see."""
        from sklearn.neighbors import NearestNeighbors

        n = self.num_segments
        center = origins.mean(dim=0)
        axis = F.normalize(directions.mean(dim=0), dim=0)
        ratio = self.config.init_far / self.config.init_near
        dist = self.config.init_near * ratio ** torch.rand(n, device=center.device)  # log-uniform
        position = center + sample_cap(axis, self.config.init_cone, n) * dist[:, None]
        neighbours = NearestNeighbors(n_neighbors=4).fit(position.cpu().numpy())
        spacing = torch.from_numpy(neighbours.kneighbors(position.cpu().numpy())[0][:, 1:]).float().mean(dim=-1).to(center.device)
        spacing = self.config.init_scale * spacing
        self.log_scales.data.copy_(torch.log(spacing)[:, None].repeat(1, 3))
        # A segment of exactly zero length would stay a point forever (both ends receive the
        # same gradient), so start with one kernel width of length in a random direction.
        half = 0.5 * spacing[:, None] * F.normalize(torch.randn(n, 3, device=center.device), dim=-1)
        self.ends.data.copy_(torch.stack([position - half, position + half], dim=1))
        # Start dark: eye reflections are dim, and bright primitives would teach the iris
        # texture to cancel them before they have time to darken.
        dark = 0.05 + 0.25 * torch.rand_like(self.features_dc)
        self.features_dc.data.copy_(RGB2SH(dark))
        self.seeded.fill_(True)

    # ------------------------------------------------------------------ primitives

    def _scales(self) -> torch.Tensor:
        """Kernel standard deviations [N, 3], no finer than the training photos can resolve."""
        scale = torch.exp(self.log_scales)
        seen = ~torch.isnan(self.eye_centers).any(dim=-1)
        if self.config.min_kernel_angle <= 0 or not bool(seen.any()):
            return scale
        nearest_eye = torch.cdist(self.ends.detach().mean(dim=1), self.eye_centers[seen]).amin(dim=-1)
        floor = self.config.min_kernel_angle * nearest_eye
        return torch.sqrt(scale * scale + (floor * floor)[:, None])

    def _kernels(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Kernel standard deviations [N, 3], rotations [N, 3, 3], and each segment's length in
        units of sqrt(2) kernel standard deviations along it [N]."""
        scale = self._scales()
        rot = _rotation_matrices(self.quats)
        vector = self.ends[:, 1] - self.ends[:, 0]
        local = torch.einsum("nji,nj->ni", rot, vector)  # the segment in the kernel's own axes
        kappa = torch.sqrt(0.5 * ((local / scale) ** 2).sum(dim=-1) + 1e-20)
        return scale, rot, kappa

    def segments(self) -> Dict[str, torch.Tensor]:
        """The primitives in the form `render_segments` takes."""
        scale, rot, kappa = self._kernels()
        cov = rot @ torch.diag_embed(scale * scale) @ rot.transpose(1, 2)
        s_min, s_max = scale.amin(dim=-1), scale.amax(dim=-1)
        gain = stroke_gain(kappa)
        # Optical depth through the middle of the stroke, seen side-on through the thinnest
        # kernel axis; sigmoid(self.opacities) is the corresponding opacity.
        tau0 = F.softplus(self.opacities[:, 0])
        with torch.no_grad():
            strongest = tau0 * s_max / s_min / gain  # upper bound on the optical depth from any direction
            # Standard deviations out to which it stays visible (0: too faint to see at all).
            reach = torch.sqrt(2.0 * torch.log((strongest / MIN_TAU).clamp(min=1.0))).clamp(max=6.0)
        return {
            "start": self.ends[:, 0],
            "vector": self.ends[:, 1] - self.ends[:, 0],
            "cov": torch.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], dim=-1),
            "amplitude": tau0 * scale.prod(dim=-1) / s_min / gain,
            "kernel_std": s_max,
            "reach": reach,
        }

    def colors(self, focus: torch.Tensor) -> torch.Tensor:
        """Colour of every segment as seen from `focus` (spherical harmonics, as in 3DGS)."""
        view = F.normalize(self.ends.detach().mean(dim=1) - focus, dim=-1)
        basis = components_from_spherical_harmonics(self.config.sh_degree + 1, view)
        coefficients = torch.cat([self.features_dc[:, None, :], self.features_rest], dim=1)
        return (0.5 + (basis[:, :, None] * coefficients).sum(dim=1)).clamp(min=0.0)

    # ------------------------------------------------------------------ forward

    def _render(self, origins: torch.Tensor, directions: torch.Tensor, background: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            focus = ray_focus(origins, directions)
            axis = F.normalize(directions.mean(dim=0), dim=0)
        return render_segments(
            origins, directions, self.segments(), self.colors(focus), background, focus, axis,
            cell=self.config.cell_angle, filter_angle=self.config.filter_angle, max_pairs=self.config.max_pairs,
            max_candidates=self.config.max_candidates if self.training else 0,
            max_blend_pairs=self.config.max_blend_pairs if self.training else 0,
        )

    def get_outputs(self, ray_bundle: RayBundle) -> Dict[str, Union[torch.Tensor, List]]:
        origins = ray_bundle.origins.reshape(-1, 3)
        directions = F.normalize(ray_bundle.directions.reshape(-1, 3), dim=-1)
        metadata = ray_bundle.metadata or {}
        has_texture = self.config.use_texture_field and "eye_coord" in metadata

        if not self.training:
            # Novel views and evaluation: every ray, black behind the scene.
            render = self._render(origins, directions, torch.zeros(3, device=self.device))
            texture = self.get_iris_texture((metadata["eye_coord"].to(self.device) / math.sqrt(2)).float()) if has_texture else 0.0
            return {
                "rgb": render["rgb"] + texture,
                "scene_rgb": render["rgb"],
                "accumulation": render["accumulation"][:, None],
                "depth": render["depth"][:, None],
                "covered": render["covered"],
            }

        if not bool(self.seeded):
            self._seed_segments(origins.detach(), directions.detach())
        num_rays = len(origins)
        chosen = torch.arange(num_rays, device=self.device)
        if 0 < self.config.rays_per_step < num_rays:
            chosen = torch.randperm(num_rays, device=self.device)[: self.config.rays_per_step].sort().values
        if ray_bundle.camera_indices is not None and len(ray_bundle.camera_indices) > 0:
            with torch.no_grad():
                self.eye_centers[int(ray_bundle.camera_indices.flatten()[0])] = ray_focus(origins, directions)
        # A random background colour makes "see-through" expensive, as in splatfacto.
        render = self._render(origins[chosen], directions[chosen], torch.rand(3, device=self.device))

        chosen = chosen[render["covered"]]
        valid = torch.zeros(num_rays, dtype=torch.bool, device=self.device)
        valid[chosen] = True
        scene_rgb = render["rgb"][render["covered"]]

        texture: Union[torch.Tensor, float] = 0.0
        texture_rot: Optional[torch.Tensor] = None
        if has_texture:
            eye_coord_frac = (metadata["eye_coord"].to(self.device)[chosen] / math.sqrt(2)).float()  # as in EyeNeRF
            texture = self.get_iris_texture(eye_coord_frac)
            if self.config.rot_loss_mult > 0 and len(eye_coord_frac) > 0:
                subset = torch.randperm(len(eye_coord_frac), device=self.device)[: self.config.rot_loss_points]
                texture_rot = self._rotated_textures(eye_coord_frac[subset])

        return {
            "rgb": scene_rgb + texture,
            "scene_rgb": scene_rgb,
            "texture": texture,
            "texture_rot": texture_rot,
            "valid": valid,
            "accumulation": render["accumulation"],
            "pairs": render["pairs"],
        }

    @torch.no_grad()
    def render_rays(self, ray_bundle: RayBundle) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate every ray of one eye-view (reflection + iris texture).

        Returns (rgb [n, 3], mask [n] of the rays that could be rendered)."""
        was_training = self.training
        self.eval()
        try:
            outputs = self.get_outputs(ray_bundle)
        finally:
            self.train(was_training)
        return outputs["rgb"], outputs["covered"]

    # ------------------------------------------------------------------ losses / metrics

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        gt = batch["image"].to(self.device)[outputs["valid"]]
        mse = F.mse_loss(outputs["rgb"].detach(), gt) if len(gt) > 0 else torch.zeros((), device=self.device)
        with torch.no_grad():
            _, _, kappa = self._kernels()
            opacity = torch.sigmoid(self.opacities[:, 0])
        return {
            "psnr": -10.0 * torch.log10(mse.clamp(min=1e-10)),  # same definition as EyeNeRF's metric
            "mse": mse,
            # Segments in use (the rest wait in reserve); name shared with cornea-splat's curves.
            "gaussian_count": float((opacity > self.config.dead_opacity).sum()),
            "relocated": float(self.last_relocated),
            "mean_opacity": float(opacity[opacity > self.config.dead_opacity].mean()),
            "elongated_fraction": float((kappa > self.config.split_length).float().mean()),
            "median_length_over_width": float(kappa.median() * math.sqrt(2.0)),
            "blended_pairs_per_ray": outputs["pairs"] / max(int(outputs["valid"].sum()), 1),
            "rays_rendered": float(outputs["valid"].sum()),
        }

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        gt = batch["image"].to(self.device)[outputs["valid"]]
        loss_dict = {
            "l1_loss": torch.abs(outputs["rgb"] - gt).mean(),
            # 3DGS-MCMC's regularisers: they make unused segments fade, so that they get relocated.
            "mcmc_reg": self.config.opacity_reg * torch.sigmoid(self.opacities).mean()
            + self.config.scale_reg * self._scales().mean(),
        }
        if outputs["texture_rot"] is not None:
            loss_dict["rot_loss"] = self.config.rot_loss_mult * self.rotational_loss(outputs["texture_rot"])
        return loss_dict

    def get_image_metrics_and_images(self, outputs, batch):
        raise NotImplementedError("cornea-spaghetti has no image evaluation; see scripts/compare_train_views.py")

    # ------------------------------------------------------------------ population control

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        def set_step(step: int) -> None:
            self.step = step

        return [
            TrainingCallback([TrainingCallbackLocation.BEFORE_TRAIN_ITERATION], set_step),
            TrainingCallback(
                [TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                self.after_train,
                args=[training_callback_attributes.optimizers],
            ),
        ]

    @torch.no_grad()
    def after_train(self, optimizers: Optimizers, step: int) -> None:
        cfg = self.config
        if not bool(self.seeded) or step >= cfg.refine_stop:
            return
        if cfg.noise_lr > 0:
            # Exploration noise of 3DGS-MCMC: nearly-dead segments take a random step shaped like
            # their kernel, so they wander until they are useful somewhere (or get relocated).
            scale, rot, _ = self._kernels()
            gate = torch.sigmoid(100.0 * (cfg.dead_opacity - torch.sigmoid(self.opacities)))  # ~0 once opacity > 0.05
            noise = torch.randn(self.num_segments, 3, device=self.device)
            noise = torch.einsum("nij,nj->ni", rot, scale * scale * torch.einsum("nji,nj->ni", rot, noise))
            noise = noise * gate * cfg.noise_lr * optimizers.optimizers["xyz"].param_groups[0]["lr"]
            # 3DGS-MCMC assumes a scene of unit size; in metres a wide kernel would be thrown out
            # of the room, so no step is longer than the kernel is wide.
            noise = noise * (scale.amax(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(max=1.0)
            self.ends.add_(noise[:, None, :])
        if step >= cfg.refine_start and step % cfg.refine_every == 0:
            self.last_relocated = self.relocate(optimizers)

    @torch.no_grad()
    def relocate(self, optimizers: Optimizers) -> int:
        """Move dead segments onto live ones, splitting long targets and cloning short ones.

        A target chosen k times ends up as k + 1 primitives that together render the same image:
        a long segment is cut into k + 1 equal pieces (exact, since optical depths add), a
        short one becomes k + 1 copies with 1 / (k + 1) of its optical depth each. A target is
        never divided into pieces fainter than `min_piece_opacity`; dead segments left without
        a target are parked (opacity zero, so they cost nothing) until a later round.

        Returns the number of segments moved onto a target.
        """
        cfg = self.config
        n = self.num_segments
        opacity = torch.sigmoid(self.opacities[:, 0])
        scale, rot, kappa = self._kernels()
        start = self.ends[:, 0].clone()
        vector = self.ends[:, 1] - start

        finite = torch.ones(n, dtype=torch.bool, device=self.device)
        for parameter in (self.ends, self.log_scales, self.quats, self.opacities, self.features_dc, self.features_rest):
            finite &= torch.isfinite(parameter).reshape(n, -1).all(dim=-1)
        dead = (opacity <= cfg.dead_opacity) | ~finite | (scale.amax(dim=-1) > cfg.max_scale)
        seen = ~torch.isnan(self.eye_centers).any(dim=-1)
        if cfg.near_plane > 0 and bool(seen.any()):
            points = torch.cat([start, start + 0.5 * vector, start + vector])
            near = torch.cdist(points, self.eye_centers[seen]).amin(dim=-1) < cfg.near_plane
            dead |= near.reshape(3, n).any(dim=0)
        num_dead = int(dead.sum())
        if num_dead == 0:
            return 0
        tau0 = F.softplus(self.opacities[:, 0])
        # Most pieces each live segment can be divided into without a piece becoming too faint.
        capacity = torch.floor(tau0 / -math.log(1.0 - cfg.min_piece_opacity)).long()
        divisible = ~dead & (capacity >= 2)
        waiting = torch.nonzero(dead)[:, 0]
        self.opacities[waiting, 0] = -20.0  # parked; overwritten below for those that find a target
        changed = dead.clone()
        moved = waiting[:0]
        if bool(divisible.any()):
            # Relocation targets are drawn in proportion to opacity, as in 3DGS-MCMC.
            target = torch.multinomial(torch.where(divisible, opacity, torch.zeros_like(opacity)), num_dead, replacement=True).sort().values
            rank = torch.arange(num_dead, device=self.device) - torch.searchsorted(target, target)  # 0, 1, .. per target
            fits = rank + 2 <= capacity[target]
            moved, target, rank = waiting[fits], target[fits], rank[fits]
        num_moved = len(moved)
        if num_moved == 0:
            self._reset_optimizer_state(optimizers, changed)
            return 0
        pieces = (torch.bincount(target, minlength=n) + 1).float()
        long = kappa > cfg.split_length

        # Cutting a segment into pieces keeps its density per unit length; the stored opacity is
        # relative to the piece's own length, hence the ratio of stroke gains.
        split_tau0 = tau0 * stroke_gain(kappa / pieces) / (pieces * stroke_gain(kappa))
        new_raw = _inverse_softplus(torch.where(long, split_tau0, tau0 / pieces))

        for parameter in (self.log_scales, self.quats, self.features_dc, self.features_rest):
            parameter[moved] = parameter[target]
        self.opacities[moved, 0] = new_raw[target]
        piece = (rank + 1).float()[:, None]
        cut = vector[target] / pieces[target][:, None]
        # Identical clones would receive identical gradients and never separate: nudge the copy.
        nudge = 0.3 * torch.einsum("nij,nj->ni", rot[target], scale[target] * torch.randn(num_moved, 3, device=self.device))
        is_long = long[target][:, None]
        self.ends[moved, 0] = torch.where(is_long, start[target] + piece * cut, start[target] + nudge)
        self.ends[moved, 1] = torch.where(is_long, start[target] + (piece + 1.0) * cut, start[target] + vector[target] + nudge)

        chosen = pieces > 1
        self.opacities[chosen, 0] = new_raw[chosen]
        shortened = chosen & long
        self.ends[shortened, 1] = start[shortened] + vector[shortened] / pieces[shortened][:, None]

        self._reset_optimizer_state(optimizers, changed | chosen)
        if self.step % 1000 == 0:
            in_use = int((torch.sigmoid(self.opacities[:, 0]) > cfg.dead_opacity).sum())
            CONSOLE.log(
                f"step {self.step}: {num_dead} segments faded, {num_moved} moved onto live ones "
                f"({int((long[target]).sum())} by splitting, {int((~long[target]).sum())} by cloning); {in_use} of {n} in use"
            )
        return num_moved

    @staticmethod
    def _reset_optimizer_state(optimizers: Optimizers, changed: torch.Tensor) -> None:
        """Fresh Adam statistics for the segments that changed, as in 3DGS-MCMC."""
        for group in ("xyz", "features_dc", "features_rest", "opacity", "scaling", "rotation"):
            optimizer = optimizers.optimizers[group]
            for parameter in optimizer.param_groups[0]["params"]:
                state = optimizer.state.get(parameter)
                if state:
                    state["exp_avg"][changed] = 0.0
                    state["exp_avg_sq"][changed] = 0.0
