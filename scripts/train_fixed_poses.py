"""
ns-train, but with the cornea poses taken from an earlier run and held fixed.

Every run of `cornea`, `cornea-splat` or `cornea-nerf` refines the cornea poses together with its
scene, and each run settles on its own combination of poses and scene distance. Reusing one run's
poses lets a second model be trained and compared in exactly the same geometry.

    EYE_POSES_FROM=outputs/<run>/<method>/<time>/nerfstudio_models/step-000029999.ckpt \
        python scripts/train_fixed_poses.py cornea-nerf --data ... (the usual ns-train arguments)

Both runs must use the same photos of the same eye. Run from the repository root.
"""

import os

import torch

from nerfstudio.engine.trainer import Trainer

_setup = Trainer.setup


def setup_with_fixed_poses(self, test_mode="val"):
    _setup(self, test_mode)
    source = torch.load(os.environ["EYE_POSES_FROM"], map_location="cpu")["pipeline"]
    optimizer = self.pipeline.datamanager.train_camera_optimizer
    with torch.no_grad():
        for name in ("pose_adjustment", "pose_adjustment_x", "pose_adjustment_y", "rotation_component"):
            value = source[f"datamanager.train_camera_optimizer.{name}"]
            assert value.shape == getattr(optimizer, name).shape, f"{name}: the two runs use different photos"
            getattr(optimizer, name).copy_(value)
    # Held fixed three ways. No gradient, so the optimiser has nothing to apply. No learning rate
    # and no schedule that could bring one back. And the loaded values are put back before every
    # batch: with a learning rate of 0 an optimiser can still write NaN into a parameter (0 x NaN),
    # after which every ray misses the cornea and training stops on an empty batch.
    names = ("pose_adjustment", "pose_adjustment_x", "pose_adjustment_y", "rotation_component")
    loaded = {name: getattr(optimizer, name).detach().clone() for name in names}
    for name in names:
        getattr(optimizer, name).requires_grad_(False)
    for group in self.optimizers.optimizers["camera_opt"].param_groups:
        group["lr"] = 0.0
    self.optimizers.schedulers.pop("camera_opt", None)
    datamanager = self.pipeline.datamanager
    next_train = datamanager.next_train

    def next_train_with_loaded_poses(step, *args, **kwargs):
        with torch.no_grad():
            for name, value in loaded.items():
                current = getattr(optimizer, name)
                if not torch.equal(current, value):
                    bad = "not finite" if not bool(torch.isfinite(current).all()) else "changed"
                    print(f"step {step}: {name} was {bad}; restored the loaded value", flush=True)
                    current.copy_(value)
        return next_train(step, *args, **kwargs)

    datamanager.next_train = next_train_with_loaded_poses
    print(f"cornea poses loaded from {os.environ['EYE_POSES_FROM']} and held fixed", flush=True)


Trainer.setup = setup_with_fixed_poses

from nerfstudio.scripts.train import entrypoint  # noqa: E402

if __name__ == "__main__":
    entrypoint()
