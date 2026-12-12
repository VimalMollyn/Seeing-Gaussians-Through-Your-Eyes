"""
Gaussian splatting through the EyeNeRF cornea-reflection model.

EyeNeRF trains a NeRF on camera rays reflected off the cornea. Those rays do not come from a
pinhole camera, so a splatting rasterizer cannot consume them directly. However, a convex mirror
the size of a cornea is very nearly a *central* camera: all rays reflected from one eye in one
photo pass within ~1 mm of a single point (the mirror's focal region), which is negligible next
to scene distances of tens of centimetres or more.

So for every training step this model
  1. takes all reflected rays of one eye-view (from the unmodified EyeNeRF datamanager),
  2. places a virtual pinhole camera at the point closest to all of those rays, looking in a
     random direction inside the reflected cone,
  3. rasterizes the Gaussians into that camera with gsplat (nerfstudio's splatfacto code path,
     including its densification / culling logic),
  4. looks up each reflected ray's colour in the rendered image (differentiable bilinear lookup,
     so the cornea pose parameters still receive gradients), and
  5. adds the iris texture exactly as EyeNeRF does and compares against the photo.

The result is an ordinary 3D Gaussian splat of the scene seen in the eye: it renders through the
standard splatfacto viewer path and can be exported with `ns-export gaussian-splat`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn.functional as F
from torch.nn import Parameter

from gsplat._torch_impl import quat_to_rotmat

from eyenerf.cornea_common import IrisTextureMixin, ray_focus, sample_cap
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.models.splatfacto import RGB2SH, SplatfactoModel, SplatfactoModelConfig
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class CorneaSplatModelConfig(SplatfactoModelConfig):
    """Splatfacto, trained through cornea reflections."""

    _target: Type = field(default_factory=lambda: CorneaSplatModel)

    # --- virtual camera placed at each eye ---
    virtual_res: int = 384
    """Side length in pixels of the square virtual image. One photo pixel on the cornea spans about
    0.6 degrees of reflected direction in the sample captures; 384 px over 90 degrees is twice as
    fine, so the bilinear lookup does not blur what the photo resolves."""
    virtual_fov: float = 90.0
    """Field of view of the virtual pinhole camera, in degrees."""
    max_view_offset: float = 45.0
    """The virtual camera looks in a random direction at most this many degrees away from the mean
    reflected direction, so that over many steps the whole reflected cone is covered."""

    # --- Gaussian initialisation around the eye ---
    init_near: float = 0.2
    """Closest distance from the eye (metres) at which Gaussians are initialised."""
    init_far: float = 8.0
    """Farthest distance from the eye (metres) at which Gaussians are initialised."""
    init_cone: float = 100.0
    """Half-angle (degrees) of the cone around the mean reflected direction that is seeded."""
    max_gaussians: int = 120_000
    """Densification is paused while the model has more Gaussians than this."""
    densify_grad_thresh: float = 1e-4
    """Screen-space gradient above which a Gaussian is split or duplicated. Half of splatfacto's
    default: measured gradients here have a 90th percentile near 1e-4, and at 2e-4 the model
    only replaced the Gaussians it culled instead of growing."""
    near_plane: float = 0.15
    """Gaussians closer than this (metres) to any eye are removed at every refinement step.
    Without it the optimiser parks Gaussians a few centimetres in front of each eye, where no
    other view can contradict them, instead of reconstructing the scene."""
    log_grad_stats: bool = False
    """Print the distribution of screen-space gradients at every refinement step; useful when
    choosing densify_grad_thresh for a new capture."""

    # --- iris texture, as in EyeNeRF ---
    use_texture_field: bool = True
    """Model the iris texture with a 2D field in eye coordinates and add it to the reflection."""
    rot_loss_mult: float = 0.1
    """Weight of EyeNeRF's radial-symmetry prior on the iris texture."""
    rot_loss_points: int = 4096
    """Number of rays per step used for the radial-symmetry prior."""
    nonnegative_texture: bool = True
    """Constrain the iris texture to be >= 0 (EyeNeRF leaves it unconstrained)."""

    # --- empty space (for photos whose iris has been subtracted, so "no reflection" is black) ---
    empty_loss_mult: float = 0.0
    """Weight of a penalty on how much the Gaussians cover a ray whose photo pixel is black, so that
    black means "nothing there" instead of "a black surface". Use with background_color="black":
    splatfacto's default random background forces every black pixel to be blocked by opaque black
    Gaussians, which then show up as dark streaks from other viewpoints."""
    empty_below: float = 0.05
    """Photo value (brightest channel, 0-1) below which a pixel starts to count as black. The
    penalty fades in linearly from this value down to zero."""
    matte_training: bool = False
    """Train the way 3DGS is usually trained on cut-out subjects: the photo and the render are both
    put over the same background (a new random colour every step with background_color="random"),
    and the Gaussians' coverage of each ray is supervised with a matte. The matte comes from the
    photo itself: 0 where it is black, 1 where it is clearly lit. Black then has to be empty space,
    and lit areas have to be opaque instead of see-through."""
    matte_low: float = 0.03
    """Photo value (brightest channel, 0-1) at and below which the matte is 0."""
    matte_high: float = 0.10
    """Photo value at and above which the matte is 1."""
    alpha_loss_mult: float = 0.1
    """Weight of the L1 loss between coverage and matte (matte_training only). Kept modest: the
    matte is made per photo, so it is not exactly consistent between photos."""

    # --- shape of the Gaussians as seen from the eye ---
    ray_length_mult: float = 0.0
    """Weight of a penalty on Gaussians that are long along the line of sight from the eye. All
    eye positions of a capture are within centimetres of each other, so a needle pointing at the
    eye looks the same in every photo as a patch on a surface; without this term most Gaussians
    become such needles and the scene looks like a pyramid from the side."""
    max_ray_ratio: float = 2.0
    """Allowed length along the line of sight relative to the size across it. Above 1 so that
    patches lying on a surface seen at a shallow angle are not penalised."""
    depth_spread_mult: float = 0.0
    """Weight of a penalty on Gaussians that lie in the same direction from the eye but at
    different distances. Without it the Gaussians fill the whole cone of sight instead of
    settling on one surface per direction."""
    depth_spread_cell: float = 1.0
    """Angular size (degrees) of the direction cells within which distances are compared."""

    # --- photos from which an image model's estimate of the iris has been subtracted ---
    target_pedestal: float = 0.0
    """Constant that was added to the stored eye pixels so that "photo minus estimated iris" can be
    negative in the files (scripts/eye_crops.py --pedestal). It is taken off again before training."""
    photo_correction: bool = False
    """Jointly optimise the iris with the scene: learn, for every photo, a correction to its
    estimated iris, so that photo = scene + estimated iris + correction. The scene is shared by all
    photos, so what is consistent between them is explained by the scene and what belongs to one
    photo only (where the image model repainted the iris wrongly) ends up in that photo's correction."""
    photo_correction_res: int = 128
    """Resolution of each photo's correction image, laid out in eye coordinates."""
    photo_correction_mult: float = 0.5
    """Penalty per unit of correction. Below 1, so that absorbing a leftover costs less than
    leaving it unexplained, and above 0, so that the scene is preferred wherever it can explain a pixel."""
    photo_correction_start: int = 5000
    """Training step at which the corrections switch on, after the scene has taken shape."""
    reflection_only: bool = False
    """Only count a pixel in the photo loss if it shows a reflection. With the iris subtracted, a
    pixel at or below zero shows only eye: it says nothing about the scene, and treating it as
    "black" makes the model fit subtraction leftovers and contradicts other photos that do see
    light in that direction. The empty-space penalty still applies there, so those directions
    come out empty instead of filling with untrained Gaussians."""
    reflection_low: float = 0.02
    """Photo value (brightest channel, 0-1) at and below which a pixel is not counted."""
    reflection_high: float = 0.05
    """Photo value at and above which a pixel counts fully."""

    # --- splatfacto defaults that need changing for this setting ---
    random_init: bool = True
    num_random: int = 50_000
    sh_degree: int = 2
    stop_screen_size_at: int = 0
    """Splatfacto culls and splits Gaussians by their on-screen size early in training. Those
    thresholds assume large photos; on the small virtual image they delete thousands of useful
    Gaussians at once, so the screen-size rules are switched off."""
    cull_scale_thresh: float = 1.5
    """World-space size (metres) above which Gaussians are culled. Raised from 0.5 because distant
    walls legitimately need large Gaussians."""


def _orthonormal_basis(axis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two unit vectors that complete `axis` (unit, shape [3]) to a right-handed basis."""
    helper = torch.zeros_like(axis)
    helper[int(torch.argmin(axis.abs()))] = 1.0
    e1 = F.normalize(torch.cross(axis, helper, dim=0), dim=0)
    e2 = torch.cross(axis, e1, dim=0)
    return e1, e2


class CorneaSplatModel(SplatfactoModel, IrisTextureMixin):
    """3D Gaussian splatting supervised by cornea reflections."""

    config: CorneaSplatModelConfig

    def populate_modules(self):
        super().populate_modules()

        self.build_iris_texture()
        if self.config.background_color == "random":
            # Outside training splatfacto would show viser's grey behind the Gaussians. An eye
            # receives no light from empty space, so renders and comparisons use black.
            self.background_color = torch.zeros(3)
        # Gaussians are re-seeded around the eye on the first training batch (the eye position is
        # only known once rays arrive). Stored in the checkpoint so it never happens twice.
        self.register_buffer("seeded", torch.zeros((), dtype=torch.bool))
        # Centre of projection of each eye-view, filled in as views are seen (NaN until then).
        self.register_buffer("eye_centers", torch.full((self.num_train_data, 3), float("nan")))
        if self.config.photo_correction:
            res = self.config.photo_correction_res
            self.photo_layers = Parameter(torch.zeros(self.num_train_data, 3, res, res))

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        groups = super().get_param_groups()
        groups["texture"] = list(self.texture_model_left.parameters())
        if self.config.photo_correction:
            groups["iris_correction"] = [self.photo_layers]
        return groups

    def _photo_correction(self, ray_bundle: RayBundle, valid: Optional[torch.Tensor] = None) -> Union[torch.Tensor, float]:
        """Correction to the estimated iris of the photo these rays belong to ([n, 3]), or 0.0 when off."""
        metadata = ray_bundle.metadata or {}
        if not self.config.photo_correction or "eye_coord" not in metadata or ray_bundle.camera_indices is None:
            return 0.0
        if self.training and self.step < self.config.photo_correction_start:
            return 0.0
        coords = (metadata["eye_coord"].to(self.device) / math.sqrt(2)).float().clamp(-1.0, 1.0)
        if valid is not None:
            coords = coords[valid]
        photo = int(ray_bundle.camera_indices.flatten()[0])  # one whole eye-view per bundle
        sampled = F.grid_sample(
            self.photo_layers[photo : photo + 1], coords[None, None], mode="bilinear", padding_mode="border", align_corners=True
        )
        # Bounded: cells on the rim of the eye are touched by very few rays and can run away.
        return 0.25 * torch.tanh(sampled[0, :, 0].T / 0.25)

    # ------------------------------------------------------------------ initialisation

    @torch.no_grad()
    def _seed_gaussians(self, origins: torch.Tensor, directions: torch.Tensor) -> None:
        """Place the randomly initialised Gaussians in the part of space the eye can see."""
        n = self.num_points
        center = origins.mean(dim=0)
        axis = F.normalize(directions.mean(dim=0), dim=0)
        dirs = sample_cap(axis, self.config.init_cone, n)
        ratio = self.config.init_far / self.config.init_near
        dist = self.config.init_near * ratio ** torch.rand(n, device=center.device)  # log-uniform
        self.means.data.copy_(center + dirs * dist[:, None])
        distances, _ = self.k_nearest_sklearn(self.means.data, 3)
        avg_dist = torch.from_numpy(distances).mean(dim=-1, keepdim=True).to(self.scales.device)
        self.scales.data.copy_(torch.log(avg_dist.repeat(1, 3)))
        # Start dark. Eye reflections are dim, and with splatfacto's bright random colours the
        # iris texture learns to cancel the excess before the Gaussians have time to darken.
        dark = 0.05 + 0.25 * torch.rand_like(self.features_dc)
        self.features_dc.data.copy_(RGB2SH(dark) if self.config.sh_degree > 0 else torch.logit(dark))
        self.seeded.fill_(True)

    # ------------------------------------------------------------------ virtual camera

    ray_focus = staticmethod(ray_focus)

    @torch.no_grad()
    def virtual_camera(self, center: torch.Tensor, forward: torch.Tensor) -> Cameras:
        """Square pinhole camera at `center` looking along `forward` (nerfstudio convention)."""
        forward = F.normalize(forward, dim=0)
        e1, _ = _orthonormal_basis(forward)
        right = e1
        up = torch.cross(right, forward, dim=0)
        c2w = torch.stack([right, up, -forward, center], dim=1)  # [3, 4], camera looks along -z
        res = self.config.virtual_res
        focal = 0.5 * res / math.tan(math.radians(self.config.virtual_fov) / 2.0)
        return Cameras(
            camera_to_worlds=c2w[None].cpu(),  # nerfstudio's Cameras can only be constructed on the CPU
            fx=focal,
            fy=focal,
            cx=res / 2.0,
            cy=res / 2.0,
            width=res,
            height=res,
            camera_type=CameraType.PERSPECTIVE,
        ).to(center.device)

    @staticmethod
    def lookup(image: torch.Tensor, camera: Cameras, directions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Colour seen along each world-space direction from the camera centre.

        Returns (colours of the rays that fall inside the image [n_valid, C], validity mask [n]).
        Differentiable with respect to both the image and the directions.
        """
        rot = camera.camera_to_worlds[0, :3, :3]  # columns: right, up, backward
        fx, fy = float(camera.fx.item()), float(camera.fy.item())
        cx, cy = float(camera.cx.item()), float(camera.cy.item())
        width, height = int(camera.width.item()), int(camera.height.item())

        d_cam = directions @ rot  # components along right / up / backward
        with torch.no_grad():
            depth = -d_cam[:, 2]
            safe = depth.clamp(min=1e-6)
            u = fx * d_cam[:, 0] / safe + cx
            v = -fy * d_cam[:, 1] / safe + cy
            # keep a half-pixel margin so bilinear lookups never read outside the image
            valid = (depth > 1e-6) & (u > 0.5) & (u < width - 0.5) & (v > 0.5) & (v < height - 0.5)

        d_valid = d_cam[valid]
        depth = -d_valid[:, 2]
        u = fx * d_valid[:, 0] / depth + cx
        v = -fy * d_valid[:, 1] / depth + cy
        # gsplat samples pixel (i, j) at (j + 0.5, i + 0.5); grid_sample(align_corners=False) matches.
        grid = torch.stack([u / width * 2.0 - 1.0, v / height * 2.0 - 1.0], dim=-1)
        sampled = F.grid_sample(
            image.permute(2, 0, 1)[None], grid[None, None], mode="bilinear", padding_mode="border", align_corners=False
        )
        return sampled[0, :, 0].T, valid

    # ------------------------------------------------------------------ forward

    def get_outputs(self, ray_bundle: Union[RayBundle, Cameras]) -> Dict[str, Union[torch.Tensor, List]]:
        if isinstance(ray_bundle, Cameras):
            # Viewer / novel-view rendering: plain Gaussian splatting.
            return super().get_outputs(ray_bundle)

        origins, directions = ray_bundle.origins, ray_bundle.directions
        if self.training and not bool(self.seeded):
            self._seed_gaussians(origins.detach(), directions.detach())

        with torch.no_grad():
            center = self.ray_focus(origins.detach(), directions.detach())
            axis = F.normalize(directions.detach().mean(dim=0), dim=0)
            forward = sample_cap(axis, self.config.max_view_offset, 1)[0] if self.training else axis
            camera = self.virtual_camera(center, forward)
            if self.training and ray_bundle.camera_indices is not None and len(ray_bundle.camera_indices) > 0:
                self.eye_centers[int(ray_bundle.camera_indices.flatten()[0])] = center

        render = super().get_outputs(camera)
        scene_rgb, valid = self.lookup(render["rgb"], camera, directions)
        # how much of each ray is blocked by Gaussians (0 = it sees straight through to the background)
        coverage, _ = self.lookup(render["accumulation"], camera, directions)

        texture: Union[torch.Tensor, float] = 0.0
        texture_rot: Optional[torch.Tensor] = None
        metadata = ray_bundle.metadata or {}
        if self.config.use_texture_field and "eye_coord" in metadata:
            # same scaling as EyeNeRF
            eye_coord_frac = (metadata["eye_coord"].to(self.device)[valid] / math.sqrt(2)).float()
            texture = self.get_iris_texture(eye_coord_frac)
            if self.training and self.config.rot_loss_mult > 0 and len(eye_coord_frac) > 0:
                subset = torch.randperm(len(eye_coord_frac), device=self.device)[: self.config.rot_loss_points]
                texture_rot = self._rotated_textures(eye_coord_frac[subset])

        correction = self._photo_correction(ray_bundle, valid)
        return {
            "rgb": scene_rgb + texture + correction,
            "correction": correction,
            "scene_rgb": scene_rgb,
            "texture": texture,
            "texture_rot": texture_rot,
            "valid": valid,
            "coverage": coverage,
            "render": render["rgb"],
            "accumulation": render["accumulation"],
            "background": render["background"],
        }

    @torch.no_grad()
    def render_rays(self, ray_bundle: RayBundle, tilt: float = 60.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate every ray of one eye-view (reflection + iris texture) by tiling its reflected
        cone with several fixed virtual cameras. Returns (rgb [n, 3], covered mask [n])."""
        origins, directions = ray_bundle.origins, ray_bundle.directions
        center = self.ray_focus(origins, directions)
        axis = F.normalize(directions.mean(dim=0), dim=0)
        e1, e2 = _orthonormal_basis(axis)
        t = math.radians(tilt)
        forwards = [axis] + [
            math.cos(t) * axis + math.sin(t) * (math.cos(a) * e1 + math.sin(a) * e2)
            for a in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
        ]
        rgb = torch.zeros_like(directions)
        covered = torch.zeros(len(directions), dtype=torch.bool, device=directions.device)
        for forward in forwards:
            camera = self.virtual_camera(center, forward)
            render = super().get_outputs(camera)
            colors, valid = self.lookup(render["rgb"], camera, directions)
            new = valid & ~covered
            rgb[new] = colors[new[valid]]
            covered |= valid
        metadata = ray_bundle.metadata or {}
        if self.config.use_texture_field and "eye_coord" in metadata:
            rgb = rgb + self.get_iris_texture((metadata["eye_coord"].to(self.device) / math.sqrt(2)).float())
        return rgb + self._photo_correction(ray_bundle), covered

    # ------------------------------------------------------------------ losses / metrics

    def _target(self, outputs, batch) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """What the rendered rays are compared with, and the matte (None unless matte_training)."""
        gt = batch["image"].to(self.device)[outputs["valid"]] - self.config.target_pedestal
        if not self.config.matte_training:
            return gt, None
        level = gt.amax(dim=-1, keepdim=True)
        matte = ((level - self.config.matte_low) / (self.config.matte_high - self.config.matte_low)).clamp(0.0, 1.0)
        # The photo holds light on black, i.e. it is already multiplied by its matte, so putting it
        # over the background only adds the background where the matte is below 1.
        return gt + outputs["background"] * (1.0 - matte), matte

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        valid = outputs["valid"]
        gt, _ = self._target(outputs, batch)
        mse = F.mse_loss(outputs["rgb"].detach(), gt) if len(gt) > 0 else torch.zeros((), device=self.device)
        return {
            "psnr": -10.0 * torch.log10(mse.clamp(min=1e-10)),  # same definition as EyeNeRF's metric
            "mse": mse,
            "gaussian_count": float(self.num_points),
            "rays_in_view": float(valid.sum().item()),
        }

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        photo = batch["image"].to(self.device)[outputs["valid"]] - self.config.target_pedestal
        gt, matte = self._target(outputs, batch)
        # `0 * render` keeps the rasterizer in the graph even if no ray lands in the view, which
        # splatfacto's densification bookkeeping relies on.
        difference = torch.abs(outputs["rgb"] - gt)
        if self.config.reflection_only:
            span = self.config.reflection_high - self.config.reflection_low
            counted = ((photo.amax(dim=-1, keepdim=True) - self.config.reflection_low) / span).clamp(0.0, 1.0)
            # still averaged over all pixels, so the counted ones weigh the same as without this option
            difference = counted * difference
        loss_dict = {"l1_loss": difference.mean() + 0.0 * outputs["render"].sum()}
        if matte is not None and self.config.alpha_loss_mult > 0 and len(gt) > 0:
            loss_dict["alpha_loss"] = self.config.alpha_loss_mult * torch.abs(outputs["coverage"] - matte).mean()
        if torch.is_tensor(outputs["correction"]) and len(gt) > 0:
            loss_dict["iris_correction"] = self.config.photo_correction_mult * outputs["correction"].abs().mean()
        if outputs["texture_rot"] is not None:
            loss_dict["rot_loss"] = self.config.rot_loss_mult * self.rotational_loss(outputs["texture_rot"])
        if self.config.empty_loss_mult > 0 and len(photo) > 0:
            black = (1.0 - photo.amax(dim=-1, keepdim=True) / self.config.empty_below).clamp(0.0, 1.0)
            loss_dict["empty_loss"] = self.config.empty_loss_mult * (black * outputs["coverage"]).mean()
        if self.config.ray_length_mult > 0:
            seen = ~torch.isnan(self.eye_centers).any(dim=-1)
            if bool(seen.any()):
                sight = F.normalize(self.means.detach() - self.eye_centers[seen].mean(dim=0), dim=-1)
                axes = quat_to_rotmat(self.quats)  # columns are the Gaussian's own axes
                variance = torch.exp(2.0 * self.scales)
                along = (variance * (sight[:, None, :] @ axes).squeeze(1) ** 2).sum(dim=-1)
                across = (variance.sum(dim=-1) - along) / 2.0
                excess = 0.5 * torch.log((along + 1e-20) / (across + 1e-20)) - math.log(self.config.max_ray_ratio)
                loss_dict["ray_length"] = self.config.ray_length_mult * excess.clamp(min=0.0).mean()
        if self.config.depth_spread_mult > 0:
            spread = self._depth_spread()
            if spread is not None:
                loss_dict["depth_spread"] = self.config.depth_spread_mult * spread
        if self.config.use_scale_regularization and self.step % 10 == 0:
            scale_exp = torch.exp(self.scales)
            ratio = scale_exp.amax(dim=-1) / scale_exp.amin(dim=-1)
            loss_dict["scale_reg"] = 0.1 * (ratio.clamp(min=self.config.max_gauss_ratio) - self.config.max_gauss_ratio).mean()
        return loss_dict

    def _depth_spread(self) -> Optional[torch.Tensor]:
        """How much the Gaussians in one direction from the eye differ in (log) distance.

        Directions are sorted into cells of `depth_spread_cell` degrees. Within a cell the standard
        deviation of log-distance is computed with each Gaussian weighted by its opacity, and the
        cells are averaged by their total opacity. 0 means one surface per direction; a cone filled
        between 0.3 and 1.2 m gives about 0.4.
        """
        seen = ~torch.isnan(self.eye_centers).any(dim=-1)
        if not bool(seen.any()) or self.num_points == 0:
            return None
        offset = self.means - self.eye_centers[seen].mean(dim=0)
        distance = offset.norm(dim=-1).clamp(min=1e-4)
        with torch.no_grad():
            direction = offset / distance[:, None]
            cell = math.radians(self.config.depth_spread_cell)
            polar = torch.floor(torch.acos(direction[:, 2].clamp(-1, 1)) / cell).long()
            # cells of equal width in azimuth at each polar angle, so they stay roughly square
            around = torch.sin((polar.float() + 0.5) * cell).clamp(min=1e-3) * (torch.atan2(direction[:, 1], direction[:, 0]) + math.pi)
            key = polar * 100003 + torch.floor(around / cell).long()
            _, index = torch.unique(key, return_inverse=True)
            cells = int(index.max()) + 1
        weight = torch.sigmoid(self.opacities).flatten()
        log_distance = torch.log(distance)
        total = torch.zeros(cells, device=weight.device).index_add_(0, index, weight)
        mean = torch.zeros(cells, device=weight.device).index_add_(0, index, weight * log_distance) / total.clamp(min=1e-8)
        variance = torch.zeros(cells, device=weight.device).index_add_(0, index, weight * (log_distance - mean[index]) ** 2) / total.clamp(min=1e-8)
        return (total.detach() * torch.sqrt(variance + 1e-8)).sum() / total.detach().sum().clamp(min=1e-8)

    # ------------------------------------------------------------------ densification guards

    def after_train(self, step: int):
        if self.xys.grad is None:  # nothing was visible this step
            return
        super().after_train(step)

    def refinement_after(self, optimizers: Optimizers, step):
        if self.config.log_grad_stats and self.xys_grad_norm is not None and self.vis_counts is not None:
            avg = (self.xys_grad_norm / self.vis_counts) * 0.5 * max(self.last_size[0], self.last_size[1])
            q = torch.quantile(avg, torch.tensor([0.5, 0.9, 0.99], device=avg.device)).tolist()
            CONSOLE.log(
                f"step {step}: screen-space grad median {q[0]:.2e}, p90 {q[1]:.2e}, p99 {q[2]:.2e} "
                f"(densify above {self.config.densify_grad_thresh:.1e})"
            )
        if self.num_points <= self.config.max_gaussians:
            super().refinement_after(optimizers, step)
        else:
            # Over budget: still cull and reset opacities, but do not split or duplicate.
            saved = self.config.densify_grad_thresh
            self.config.densify_grad_thresh = float("inf")
            try:
                super().refinement_after(optimizers, step)
            finally:
                self.config.densify_grad_thresh = saved
        # Only after warm-up: before that splatfacto keeps per-Gaussian statistics that would
        # go out of sync if Gaussians were removed here.
        if self.step > self.config.warmup_length:
            self._cull_near_eyes(optimizers)

    @torch.no_grad()
    def _cull_near_eyes(self, optimizers: Optimizers) -> None:
        seen = ~torch.isnan(self.eye_centers).any(dim=-1)
        if self.config.near_plane <= 0 or not bool(seen.any()):
            return
        near = torch.cdist(self.means.detach(), self.eye_centers[seen]).amin(dim=-1) < self.config.near_plane
        if not bool(near.any()):
            return
        for name in ("means", "scales", "quats", "features_dc", "features_rest", "opacities"):
            setattr(self, name, Parameter(getattr(self, name)[~near].detach()))
        self.remove_from_all_optim(optimizers, near)
        CONSOLE.log(f"Culled {int(near.sum())} gaussians closer than {self.config.near_plane} m to an eye")
