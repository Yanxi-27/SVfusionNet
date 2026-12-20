from __future__ import annotations

import torch
from torch import nn


class SequenceBranch(nn.Module):
    """Junction-sequence branch (Step 7.1).

    Consumes the breakpoint-anchored softclip/insertion sequence pileup produced by
    `data.evidence_encoder` — the modality v7 never had — and turns it into one
    d_model vector per candidate.

    Input:  seq [B, 2, 4, L]  (2 breakpoints, 4 base channels, L positions from the junction)
    Output: [B, d_model]
    """

    def __init__(self, in_channels: int = 4, d_model: int = 256, dropout: float = 0.1, num_breakpoints: int = 2):
        super().__init__()
        self.num_breakpoints = num_breakpoints
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(128, d_model, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        # combine the two breakpoint vectors (zeros when an event has only one breakpoint)
        self.combine = nn.Sequential(
            nn.Linear(d_model * num_breakpoints, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        B, K, C, L = seq.shape
        x = seq.reshape(B * K, C, L)
        x = self.encoder(x)
        x = self.pool(x).squeeze(-1)          # [B*K, d_model]
        x = x.reshape(B, K, -1)               # [B, K, d_model]
        x = x.reshape(B, K * x.size(-1))      # [B, K*d_model]
        return self.combine(x)
