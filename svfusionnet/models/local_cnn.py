from __future__ import annotations

import torch
from torch import nn


class LocalCNN(nn.Module):
    """Extract local patterns from per-read features or pileup images.

    v6:  Input [B, C, H, W] → Conv2d → [B, out_dim]
    v7:  Input [B, C, L]    → Conv1d → [B, out_dim]  (per-read features)
    """

    def __init__(self, in_channels: int, hidden_dim: int = 128, out_dim: int = 256):
        super().__init__()
        h1 = hidden_dim // 2

        # v7: Conv1d path (per-read features)
        self.stem_1d = nn.Sequential(
            nn.Conv1d(in_channels, h1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(h1),
            nn.GELU(),
        )
        self.block1_1d = nn.Sequential(
            nn.Conv1d(h1, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim), nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1, bias=False, groups=hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
        )
        self.skip1_1d = nn.Conv1d(h1, hidden_dim, kernel_size=1, stride=2, bias=False)
        self.block2_1d = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim), nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1, bias=False, groups=hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
        )
        self.skip2_1d = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, stride=2, bias=False)
        self.block3_1d = nn.Sequential(
            nn.Conv1d(hidden_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_dim), nn.GELU(),
            nn.Conv1d(out_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_dim),
        )
        self.pool_1d = nn.AdaptiveAvgPool1d(1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("V12 expects per-read features [batch, reads, 22]; rebuild old NPZ files")
        # v7: [B, L, C] -> [B, C, L]
        x = x.transpose(1, 2).contiguous()
        x = self.stem_1d(x)
        out = self.block1_1d(x)
        x = self.act(out + self.skip1_1d(x))
        out = self.block2_1d(x)
        x = self.act(out + self.skip2_1d(x))
        x = self.block3_1d(x)
        x = self.pool_1d(x).flatten(1)
        return x
