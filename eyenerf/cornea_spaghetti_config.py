"""
cornea-spaghetti: Spaghetti Splatting of the scene reflected in the cornea.

Same data, cornea geometry, pose optimisation and iris-texture model as the `cornea` (EyeNeRF)
and `cornea-splat` methods; the scene is made of Gaussian-convolved line segments rendered with
a closed-form integral along every reflected ray. See cornea_spaghetti_model.py.
"""

from eyenerf.cornea_spaghetti_model import CorneaSpaghettiModelConfig
from eyenerf.cornea_splat_datamanager import CorneaSplatDataManagerConfig
from eyenerf.eyenerf_camera_optimizers import CameraOptimizerConfig
from eyenerf.eyenerf_dataparser import EyenerfDataParserConfig
from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.plugins.types import MethodSpecification

cornea_spaghetti_method = MethodSpecification(
    TrainerConfig(
        method_name="cornea-spaghetti",
        # The EyeNeRF datamanager's eval path does not produce cornea rays, so eval is off.
        steps_per_eval_batch=0,
        steps_per_eval_image=0,
        steps_per_eval_all_images=0,
        steps_per_save=2000,
        max_num_iterations=30000,
        mixed_precision=False,
        pipeline=VanillaPipelineConfig(
            # One whole eye-view per step, as in cornea-splat: the renderer culls per view.
            datamanager=CorneaSplatDataManagerConfig(
                dataparser=EyenerfDataParserConfig(),
                camera_optimizer=CameraOptimizerConfig(mode="depth"),
            ),
            model=CorneaSpaghettiModelConfig(),
        ),
        optimizers={
            # Segment parameters: the same settings cornea-splat uses for its Gaussians.
            "xyz": {
                "optimizer": AdamOptimizerConfig(lr=1.6e-4, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=1.6e-6, max_steps=30000),
            },
            "features_dc": {"optimizer": AdamOptimizerConfig(lr=0.0025, eps=1e-15), "scheduler": None},
            "features_rest": {"optimizer": AdamOptimizerConfig(lr=0.0025 / 20, eps=1e-15), "scheduler": None},
            "opacity": {"optimizer": AdamOptimizerConfig(lr=0.05, eps=1e-15), "scheduler": None},
            "scaling": {"optimizer": AdamOptimizerConfig(lr=0.005, eps=1e-15), "scheduler": None},
            "rotation": {"optimizer": AdamOptimizerConfig(lr=0.001, eps=1e-15), "scheduler": None},
            # Iris texture: EyeNeRF's "fields" settings.
            "texture": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=0.0001, max_steps=200000),
            },
            # Cornea poses: what nerfstudio 1.0.2 assigns to EyeNeRF's camera_opt group by default.
            "camera_opt": {
                "optimizer": AdamOptimizerConfig(lr=1e-3, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=1e-4, max_steps=30000),
            },
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
        vis="viewer+tensorboard",
    ),
    description="Spaghetti Splatting of the scene reflected in the cornea (EyeNeRF geometry + line-segment primitives)",
)
