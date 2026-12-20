from __future__ import annotations

import torch
from torch import nn


class CrossAttentionAlign(nn.Module):
    """Align local image feature with global token sequence via multi-query cross-attention."""

    def __init__(self, d_model: int, nhead: int = 8, dropout: float = 0.1, num_queries: int = 4):
        super().__init__()
        self.num_queries = num_queries
        self.query_embed = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.aggregate = nn.Sequential(
            nn.Linear(d_model * (num_queries + 1), d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        local_feat: torch.Tensor,
        token_seq: torch.Tensor,
        token_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = local_feat.size(0)
        queries = self.query_embed.expand(B, -1, -1)

        aligned, weights = self.attn(
            query=queries,
            key=token_seq,
            value=token_seq,
            key_padding_mask=token_padding_mask,
            need_weights=True,
        )
        aligned = self.norm_q(queries + self.dropout(aligned))
        aligned = self.norm_ffn(aligned + self.dropout(self.ffn(aligned)))

        aligned_flat = aligned.reshape(B, -1)
        combined = torch.cat([local_feat, aligned_flat], dim=-1)
        out = self.aggregate(combined)

        weights_mean = weights.mean(dim=1)
        return out, weights_mean


class GatedFusion(nn.Module):
    """Adaptive feature weighting among local/global/aligned/evidence/sequence.

    The 5th slot carries the junction-sequence branch (Step 7.1). It is ALWAYS present so
    there is a single code path: passing zeros for `seq_feat` reproduces the pre-Step-7
    model exactly, which is how the ablation "sequence vs no-sequence" is run.
    """

    def __init__(self, d_model: int, coverage_feature_dim: int = 20, num_extra_slots: int = 0):
        super().__init__()
        self.coverage_feature_dim = coverage_feature_dim
        # local, global, aligned, evidence, seq, + rule / depth / link
        self.num_slots = 5 + num_extra_slots

        # ── Evidence MLP: independent branch for read-level signals ──
        self.evidence_mlp = nn.Sequential(
            nn.LayerNorm(coverage_feature_dim),  # normalize heterogeneous scales
            nn.Linear(coverage_feature_dim, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, d_model),  # project to d_model for uniform stacking
            nn.GELU(),
        )

        self.gate = nn.Sequential(
            nn.Linear(d_model * self.num_slots, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.num_slots),
        )
        self.out = nn.Sequential(
            nn.Linear(d_model * self.num_slots, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        local_feat: torch.Tensor,
        global_feat: torch.Tensor,
        aligned_feat: torch.Tensor,
        coverage_features: torch.Tensor | None = None,
        seq_feat: torch.Tensor | None = None,
        extra_feats: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if coverage_features is None:
            coverage_features = torch.zeros(
                local_feat.size(0),
                self.coverage_feature_dim,
                device=local_feat.device,
                dtype=local_feat.dtype,
            )
        elif coverage_features.size(-1) != self.coverage_feature_dim:
            if coverage_features.size(-1) > self.coverage_feature_dim:
                coverage_features = coverage_features[..., : self.coverage_feature_dim]
            else:
                pad = torch.zeros(
                    coverage_features.size(0),
                    self.coverage_feature_dim - coverage_features.size(-1),
                    device=coverage_features.device,
                    dtype=coverage_features.dtype,
                )
                coverage_features = torch.cat([coverage_features, pad], dim=-1)

        evidence_feat = self.evidence_mlp(coverage_features)

        if seq_feat is None:
            seq_feat = torch.zeros_like(local_feat)

        slots = [local_feat, global_feat, aligned_feat, evidence_feat, seq_feat]
        # An absent extra channel contributes exact zeros, so the gate sees `num_slots`
        # entries either way and "channel off" is reproducible for the ablation.
        for extra in (extra_feats or []):
            slots.append(torch.zeros_like(local_feat) if extra is None else extra)

        concat = torch.cat(slots, dim=-1)
        gate_logits = self.gate(concat)
        gate = torch.softmax(gate_logits, dim=-1)  # [B, num_slots]

        stacked = torch.stack(slots, dim=1)
        weighted = (stacked * gate.unsqueeze(-1)).reshape(local_feat.size(0), -1)
        fused = self.out(weighted)
        return fused, gate
