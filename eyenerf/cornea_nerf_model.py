"""
cornea-nerf: EyeNeRF's radiance field with the constraints worked out for `cornea-splat`.

The authors' model (eyenerf_model.py) is used unchanged; this subclass adds, all optional:

  * a black background and a penalty on density along rays whose photo pixel is black, so that
    black means "nothing there" and not "a black surface";
  * one colour per point: no dependence on viewing direction and no per-photo appearance code.
    All eye positions of a capture are within centimetres of each other, so neither is needed,
    and both let the field satisfy every photo separately instead of agreeing on one scene;
  * a stronger distortion loss, which pulls the density along each ray to one distance;
  * joint optimisation of the iris: the photos hold "photo minus an image model's estimate of the
    iris" (plus a pedestal, see scripts/eye_crops.py), and every photo gets a learnable correction
    to that estimate, so that photo = scene + estimated iris + correction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Type, Union

import torch
import torch.nn.functional as F
from torch.nn import Parameter
from typing_extensions import Literal

from eyenerf.eyenerf_model import EyeNeRFModel, EyeNeRFModelConfig
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.spatial_distortions import SceneContraction
from nerfstudio.fields.nerfacto_field import NerfactoField
from nerfstudio.model_components.renderers import RGBRenderer


@dataclass
class CorneaNerfModelConfig(EyeNeRFModelConfig):
    """EyeNeRF with the cornea-splat constraints."""

    _target: Type = field(default_factory=lambda: CorneaNerfModel)

    # --- EyeNeRF settings with different defaults here ---
    background_color: Literal["random", "last_sample", "black", "white"] = "black"
    disable_scene_contraction: bool = False
    """The sample scenes do not fit in EyeNeRF's default scene box, so contraction stays on."""
    use_texture_field: bool = False
    rot_loss_mult: float = 0.0
    near_plane: float = 0.2
    """Nothing is allowed closer to the eye than this (EyeNeRF: 0.05 m). In every run so far the
    scene starts beyond 0.27 m, and density right at the eye is the easiest way to fake a photo."""
    light_offset: float = 0.25
    """The colour network's output is read as light plus this offset, and empty space renders as
    the offset (which is then taken off again). With the iris removed, over 90% of the eye pixels
    are black; a colour output that has to reach exactly 0 for them is driven into the flat end of
    its sigmoid within the first 20 steps and never produces light again. With the offset, black
    sits a quarter of the way up the sigmoid instead."""
    distortion_loss_mult: float = 0.01
    """EyeNeRF uses 0.002. Raised so that each ray settles on one distance."""

    gradient_scaling: bool = True
    """EyeNeRF scales the gradient of every sample by its squared distance from the ray origin
    (capped at 1) to discourage density right in front of the camera. The same scaling also makes
    such density almost impossible to remove once it is there."""

    # --- added constraints ---
    one_colour: bool = True
    """Colour depends on position only: no viewing direction, no per-photo appearance code."""
    empty_loss_mult: float = 0.002
    """Weight of the penalty on how much density a ray meets when its photo pixel is black. The
    penalty is on log(1 + optical depth), not on the ray's opacity: a NeRF starts out fully opaque,
    and an opacity of exactly 1 passes no gradient back, so a penalty on opacity never bites."""
    empty_below: float = 0.05
    """Photo value (brightest channel, 0-1) below which a pixel starts to count as black."""
    solid_loss_mult: float = 0.002
    """Weight of the penalty on a ray passing through its scene when its photo pixel is clearly
    lit (above twice `empty_below`). Without it lit objects come out half transparent: a brighter
    colour at half opacity reproduces the photo just as well."""
    density_ceiling: float = 12.0
    """Soft ceiling on the network output that is exponentiated into density (exp(12) is about
    160,000, far beyond fully opaque). The colour loss, the distortion loss and the solid penalty
    all reward ever higher density; left alone it reaches 1e11 within a few thousand steps, the
    network (half precision inside) overflows, and every later gradient is NaN."""
    density_floor: float = -12.0
    """Soft floor on the same network output (exp(-12) is about 6e-6, far below visible). The
    empty-space penalty rewards ever lower density; the optimiser keeps stepping the output down
    at full speed however small the remaining gain, until the network overflows on the negative
    side. This is what made every NeRF run go invalid after several thousand steps."""
    density_ceiling_mult: float = 1.0
    """Weight of the penalty on going past the ceiling or the floor (squared excess, averaged over samples)."""
    empty_tolerance: float = 0.01
    """Optical depth below which a black ray counts as empty and the empty-space penalty stops
    (0.01 blocks about 1% of the light)."""
    target_pedestal: float = 0.0
    """Constant that was added to the stored eye pixels (scripts/eye_crops.py --pedestal)."""
    photo_correction: bool = False
    """Learn a per-photo correction to the estimated iris (see the top of this file)."""
    photo_correction_res: int = 128
    """Resolution of each photo's correction image, laid out in eye coordinates."""
    photo_correction_mult: float = 0.02
    """Penalty per unit of correction. The photo loss here is a squared error, so a leftover is
    only absorbed where it exceeds half this value (about 2.5 of 255); smaller ones stay with the scene."""
    photo_correction_start: int = 3000
    """Training step at which the corrections switch on, after the scene has taken shape."""


class CorneaNerfModel(EyeNeRFModel):
    """EyeNeRF's field trained with the cornea-splat constraints."""

    config: CorneaNerfModelConfig

    def populate_modules(self):
        super().populate_modules()
        self.user_gradient_scaling = self.config.gradient_scaling
        if self.config.light_offset > 0:
            self.renderer_rgb = RGBRenderer(background_color=torch.full((3,), self.config.light_offset))
        if self.config.one_colour:
            contraction = None if self.config.disable_scene_contraction else SceneContraction(order=float("inf"))
            self.field = NerfactoField(
                self.scene_box.aabb,
                hidden_dim=self.config.hidden_dim,
                num_levels=self.config.num_levels,
                max_res=self.config.max_res,
                log2_hashmap_size=self.config.log2_hashmap_size,
                hidden_dim_color=self.config.hidden_dim_color,
                hidden_dim_transient=self.config.hidden_dim_transient,
                spatial_distortion=contraction,
                num_images=self.num_train_data,
                use_pred_normals=self.config.predict_normals,
                appearance_embedding_dim=0,
            )
            colour_head = self.field.get_outputs

            def same_direction_for_all(ray_samples, density_embedding=None):
                # The colour network still takes a direction; give every sample the same one.
                true_directions = ray_samples.frustums.directions
                fixed = torch.zeros_like(true_directions)
                fixed[..., 2] = 1.0
                ray_samples.frustums.directions = fixed
                try:
                    return colour_head(ray_samples, density_embedding=density_embedding)
                finally:
                    ray_samples.frustums.directions = true_directions

            self.field.get_outputs = same_direction_for_all
        if self.config.photo_correction:
            res = self.config.photo_correction_res
            self.photo_layers = Parameter(torch.zeros(self.num_train_data, 3, res, res))
        # EyeNeRF's get_outputs does not return the densities; keep the latest ones for the penalty.
        self._samples_and_density = None

        def remember(_module, inputs, field_outputs):
            self._samples_and_density = (inputs[0], field_outputs[FieldHeadNames.DENSITY])

        self.field.register_forward_hook(remember)

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        groups = super().get_param_groups()
        if self.config.photo_correction:
            groups["iris_correction"] = [self.photo_layers]
        return groups

    def _photo_correction(self, ray_bundle: RayBundle) -> Union[torch.Tensor, float]:
        """Correction to the estimated iris for every ray ([n, 3]), or 0.0 when off.

        Unlike cornea-splat, one batch mixes rays of all photos, so the photo is looked up per ray.
        """
        metadata = ray_bundle.metadata or {}
        if not self.config.photo_correction or "eye_coord" not in metadata or ray_bundle.camera_indices is None:
            return 0.0
        if self.training and self.step_count < self.config.photo_correction_start:
            return 0.0
        coords = (metadata["eye_coord"].to(self.device) / math.sqrt(2)).float().clamp(-1.0, 1.0).reshape(-1, 2)
        photo = ray_bundle.camera_indices.reshape(-1).to(self.device).float()
        layer = photo / max(self.num_train_data - 1, 1) * 2.0 - 1.0  # exactly on that photo's layer
        grid = torch.cat([coords, layer[:, None]], dim=-1)[None, None, None]
        volume = self.photo_layers.permute(1, 0, 2, 3)[None].float()
        sampled = F.grid_sample(volume, grid, mode="bilinear", padding_mode="border", align_corners=True)
        # Bounded: cells on the rim of the eye are touched by very few rays and can run away.
        return 0.25 * torch.tanh(sampled[0, :, 0, 0].T / 0.25)

    def get_outputs(self, ray_bundle: RayBundle, save_state_dict: bool = False):
        # EyeNeRF dumps its whole state to /tmp every 10,000 steps unless told not to.
        outputs = super().get_outputs(ray_bundle, save_state_dict=False)
        correction = self._photo_correction(ray_bundle)
        light = outputs["rgb"] - self.config.light_offset  # may dip slightly below zero while training
        if not self.training:
            light = light.clamp(min=0.0)
        outputs["scene_rgb"] = light
        outputs["rgb"] = light + correction
        outputs["correction"] = correction
        if self.training and self._samples_and_density is not None:
            samples, density = self._samples_and_density
            # Densities are an exponential and reach 1e11 and beyond on sharp surfaces; one that
            # overflows to infinity would turn the empty-space penalty, and then every weight of
            # the model, into NaN. Past 1e6 a sample is fully opaque anyway.
            density = torch.nan_to_num(density.float(), nan=0.0, posinf=1e6).clamp(max=1e6)
            deltas = torch.nan_to_num(samples.deltas.float(), nan=0.0, posinf=1e3).clamp(max=1e3)
            outputs["optical_depth"] = (density * deltas).sum(dim=-2)
            outputs["density_logit"] = self.field._density_before_activation
        return outputs

    def _signed(self, batch):
        if self.config.target_pedestal == 0.0:
            return batch
        return {**batch, "image": batch["image"] - self.config.target_pedestal}

    def get_metrics_dict(self, outputs, batch):
        return super().get_metrics_dict(outputs, self._signed(batch))

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        batch = self._signed(batch)
        photo = batch["image"].to(self.device)
        correction = outputs["correction"]
        # The scene cannot emit negative light. Where "photo minus estimated iris" is negative (the
        # estimate was too bright), a plain squared error keeps pushing the scene's colour below
        # zero until it sticks at black everywhere. So the scene is only asked for the non-negative
        # part of what the correction leaves over, and the correction is fitted to what the scene
        # leaves over.
        asked_of_scene = (photo - (correction.detach() if torch.is_tensor(correction) else 0.0)).clamp(min=0.0)
        loss_dict = super().get_loss_dict({**outputs, "rgb": outputs["scene_rgb"]}, {**batch, "image": asked_of_scene}, metrics_dict)
        if torch.is_tensor(correction):
            loss_dict["correction_fit"] = self.rgb_loss(photo, outputs["scene_rgb"].detach() + correction)
        if self.config.empty_loss_mult > 0:
            black = (1.0 - photo.amax(dim=-1, keepdim=True) / self.config.empty_below).clamp(0.0, 1.0)
            blocked = (torch.log1p(outputs["optical_depth"]) - math.log1p(self.config.empty_tolerance)).clamp(min=0.0)
            loss_dict["empty_loss"] = self.config.empty_loss_mult * (black * blocked).mean()
        if self.config.density_ceiling_mult > 0 and "density_logit" in outputs:
            logit = outputs["density_logit"].float()
            excess = (logit - self.config.density_ceiling).clamp(min=0.0) + (self.config.density_floor - logit).clamp(min=0.0)
            loss_dict["density_ceiling"] = self.config.density_ceiling_mult * (excess**2).mean()
        if self.config.solid_loss_mult > 0:
            lit = ((photo.amax(dim=-1, keepdim=True) - self.config.empty_below) / self.config.empty_below).clamp(0.0, 1.0)
            loss_dict["solid_loss"] = self.config.solid_loss_mult * (lit * (1.0 - outputs["accumulation"])).mean()
        if torch.is_tensor(outputs["correction"]):
            loss_dict["iris_correction"] = self.config.photo_correction_mult * outputs["correction"].abs().mean()
        return loss_dict
