from __future__ import annotations

import torch
from torch import nn

from svfusionnet.constants import BP_BIN_COUNT, BP_BIN_SIZE, LEN_BIN_COUNT


class MultiTaskHeads(nn.Module):
    """V12 type/eventness, two breakpoint bins/residuals and SV length.

    Eventness is 1 - P(NONE). No unsupervised genotype, AF or mate veto heads.
    """

    def __init__(self, d_model: int, num_classes: int, num_gt_classes: int = 4):
        super().__init__()
        self.fine_classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, num_classes),
        )
        self.bp_bin_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, BP_BIN_COUNT * 2),  # 50 start + 50 end = 100
        )
        self.len_bin_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, LEN_BIN_COUNT),  # 30 bins
        )
        self.bp_residual_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2)
        )
        # ── Length head residual (within-bin refinement on top of the log-scale bin) ──
        self.len_residual_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1)
        )

    def forward(self, fused: torch.Tensor) -> dict[str, torch.Tensor]:
        fine_logits = self.fine_classifier(fused)

        # Residuals are bounded so a bad prediction can never move an endpoint further than
        # half a bin, nor change the length by more than ±15 %: the bin keeps the model
        # honest and the residual only sharpens it.
        bp_residual = torch.tanh(self.bp_residual_head(fused)) * (BP_BIN_SIZE / 2.0)
        len_residual = torch.tanh(self.len_residual_head(fused)).squeeze(-1) * 0.15

        return {
            "logits": fine_logits,
            "fine_logits": fine_logits,
            "bp_bin_logits": self.bp_bin_head(fused),
            "len_bin_logits": self.len_bin_head(fused),
            "bp_residual": bp_residual,
            "len_residual": len_residual,
        }
