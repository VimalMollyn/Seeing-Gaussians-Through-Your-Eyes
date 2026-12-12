"""
Datamanager for cornea-splat: identical to EyeNeRF's, except that each training batch holds
every valid cornea pixel of ONE eye-view instead of random pixels from all of them.

A splatting rasterizer renders one camera at a time, so the batch has to be organised per view.
All of the cornea geometry (ray / ellipsoid intersection, reflection, pose optimisation) is
inherited unchanged: only the pixel sampler is swapped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Type

import torch

from eyenerf.eyenerf_datamanager import EyenerfDataManager, EyenerfDataManagerConfig


class PerViewPixelSampler:
    """Drop-in replacement for EyeNeRF's PixelSampler that returns one whole eye-view per call.

    Views are visited in a freshly shuffled order every epoch.
    """

    def __init__(self, nonzero_indices: torch.Tensor, images: torch.Tensor) -> None:
        """
        Args:
            nonzero_indices: [M, 3] (view, row, col) of every valid cornea pixel, on the CPU.
            images: [num_views, H, W, 3] photos, on the CPU.
        """
        self.views: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for view in range(images.shape[0]):
            indices = nonzero_indices[nonzero_indices[:, 0] == view]
            if len(indices) == 0:
                continue
            colors = images[view][indices[:, 1], indices[:, 2]].clone()
            self.views.append((indices, colors))
        self._order: List[int] = []

    def sample(self, image_batch: Dict) -> Dict:
        if not self._order:
            self._order = torch.randperm(len(self.views)).tolist()
        indices, colors = self.views[self._order.pop()]
        return {
            "indices": indices,
            "image": colors,
            "mask": torch.ones((len(indices), 1), dtype=torch.bool),
        }


@dataclass
class CorneaSplatDataManagerConfig(EyenerfDataManagerConfig):
    _target: Type = field(default_factory=lambda: CorneaSplatDataManager)


class CorneaSplatDataManager(EyenerfDataManager):
    config: CorneaSplatDataManagerConfig

    def setup_train(self):
        super().setup_train()
        images = self.train_image_dataloader.cached_collated_batch["image"]
        self.train_pixel_sampler = PerViewPixelSampler(self.nonzero_indices, images)
