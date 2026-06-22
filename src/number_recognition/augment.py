from __future__ import annotations

import random

import torch
from torch import nn

from .config import Config


class SpecAugment(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        x = x.clone()
        batch_size, _, n_freq = x.shape

        for batch_idx in range(batch_size):
            valid_t = int(lengths[batch_idx])

            for _ in range(self.cfg.freq_masks):
                width = random.randint(0, self.cfg.freq_mask_max)
                start = random.randint(0, max(0, n_freq - width))
                x[batch_idx, :valid_t, start : start + width] = 0

            for _ in range(self.cfg.time_masks):
                width = random.randint(0, self.cfg.time_mask_max)
                start = random.randint(0, max(0, valid_t - width))
                x[batch_idx, start : start + width, :] = 0

        return x
