"""
cornea-nerf: EyeNeRF's radiance field with the constraints worked out for `cornea-splat`
(black background, empty space where the photo is black, one colour per point, stronger depth
concentration, jointly optimised iris). Same data, cornea geometry and pose optimisation as the
`cornea` method. See cornea_nerf_model.py.
"""

from eyenerf.cornea_nerf_model import CorneaNerfModelConfig
from eyenerf.eyenerf_camera_optimizers import CameraOptimizerConfig
from eyenerf.eyenerf_datamanager import EyenerfDataManagerConfig
from eyenerf.eyenerf_dataparser import EyenerfDataParserConfig
from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.plugins.types import MethodSpecification

cornea_nerf_method = MethodSpecification(
    TrainerConfig(
        method_name="cornea-nerf",
        # The EyeNeRF datamanager's eval path does not produce cornea rays, so eval is off.
        steps_per_eval_batch=0,
        steps_per_eval_image=0,
        steps_per_eval_all_images=0,
        steps_per_save=2000,
        max_num_iterations=30000,
        mixed_precision=True,
        pipeline=VanillaPipelineConfig(
            # Datamanager and pose optimiser exactly as in the `cornea` method.
            datamanager=EyenerfDataManagerConfig(
                dataparser=EyenerfDataParserConfig(),
                train_num_rays_per_batch=4096,
                eval_num_rays_per_batch=4096,
                camera_optimizer=CameraOptimizerConfig(
                    mode="depth",
                    optimizer=AdamOptimizerConfig(lr=6e-4, eps=1e-8, weight_decay=1e-2),
                    scheduler=ExponentialDecaySchedulerConfig(lr_final=6e-6, max_steps=200000),
                ),
            ),
            model=CorneaNerfModelConfig(eval_num_rays_per_chunk=1 << 15),
        ),
        optimizers={
            "proposal_networks": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=0.0001, max_steps=200000),
            },
            "fields": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=0.0001, max_steps=200000),
            },
            # Per-photo corrections to an estimated iris (only present with photo_correction).
            "iris_correction": {"optimizer": AdamOptimizerConfig(lr=1e-3, eps=1e-15), "scheduler": None},
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
        vis="viewer+tensorboard",
    ),
    description="EyeNeRF with black background, empty-space, one-colour, depth and joint-iris constraints",
)
