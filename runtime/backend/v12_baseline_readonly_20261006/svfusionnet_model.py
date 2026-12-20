from __future__ import annotations

import torch
from torch import nn

from .fusion import CrossAttentionAlign
from .global_transformer import GlobalTransformer
from .heads import MultiTaskHeads
from .local_cnn import LocalCNN


class SVFusionNet(nn.Module):
    """
    V12 lightweight dual-channel candidate refinement network.

    Channel A:
        per-read alignment geometry + per-position local evidence.

    Channel B:
        candidate/context features including Stage1 confidence and CSC.

    Outputs:
        6-class NONE/DEL/INS/DUP/INV/BND
        breakpoint bin + residual
        SVLEN bin + residual

    Legacy seq/rule/depth/link/assembly arguments are accepted only for
    dataloader/inference compatibility and are intentionally ignored.
    """

    def __init__(
        self,
        image_channels: int,
        token_dim: int,
        coverage_feature_dim: int,
        num_classes: int,
        num_gt_classes: int = 4,
        d_model: int = 256,
        nhead: int = 8,
        num_transformer_layers: int = 3,
        dropout: float = 0.1,
        use_v7: bool = True,
        patch_stride: int = 8,
        **kwargs,
    ) -> None:
        super().__init__()

        if image_channels != 22:
            raise ValueError(
                f"V12 requires 22 per-read features, got {image_channels}"
            )

        if token_dim != 18:
            raise ValueError(
                f"V12 requires 18 per-position features, got {token_dim}"
            )

        if num_classes != 6:
            raise ValueError(
                f"V12 requires 6 classes, got {num_classes}"
            )

        # ------------------------------------------------------------------
        # Channel A: read evidence
        # ------------------------------------------------------------------
        self.local_branch = LocalCNN(
            image_channels,
            hidden_dim=d_model // 2,
            out_dim=d_model,
        )

        self.global_branch = GlobalTransformer(
            input_dim=token_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_transformer_layers,
            dropout=dropout,
            use_patch_embed=True,
            patch_stride=patch_stride,
        )

        self.align = CrossAttentionAlign(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
        )

        self.evidence_fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
        )

        # ------------------------------------------------------------------
        # Channel B: candidate / Stage1 / CSC context
        # ------------------------------------------------------------------
        self.context_branch = nn.Sequential(
            nn.Linear(coverage_feature_dim, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model),
            nn.GELU(),
        )

        # ------------------------------------------------------------------
        # Lightweight learned fusion of two semantic channels
        # ------------------------------------------------------------------
        self.channel_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

        self.post_fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.heads = MultiTaskHeads(
            d_model=d_model,
            num_classes=num_classes,
            num_gt_classes=num_gt_classes,
        )

    def forward(
        self,
        image: torch.Tensor,
        tokens: torch.Tensor,
        coverage_features: torch.Tensor | None = None,
        token_padding_mask: torch.Tensor | None = None,
        seq: torch.Tensor | None = None,
        rule: torch.Tensor | None = None,
        depth: torch.Tensor | None = None,
        link: torch.Tensor | None = None,
        assembly: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:

        # ==============================================================
        # Channel A
        # ==============================================================

        local_feat = self.local_branch(image)

        token_seq, global_feat = self.global_branch(
            tokens,
            padding_mask=token_padding_mask,
        )

        aligned_feat, cross_weights = self.align(
            local_feat,
            token_seq,
            token_padding_mask=token_padding_mask,
        )

        evidence_feat = self.evidence_fusion(
            torch.cat(
                [
                    local_feat,
                    global_feat,
                    aligned_feat,
                ],
                dim=-1,
            )
        )

        # ==============================================================
        # Channel B
        # ==============================================================

        if coverage_features is None:
            context_feat = torch.zeros_like(evidence_feat)
        else:
            context_feat = self.context_branch(
                coverage_features
            )

        # ==============================================================
        # Dual-channel gated fusion
        # ==============================================================

        gate_logits = self.channel_gate(
            torch.cat(
                [
                    evidence_feat,
                    context_feat,
                ],
                dim=-1,
            )
        )

        gate = torch.softmax(
            gate_logits,
            dim=-1,
        )

        fused_feat = (
            gate[:, 0:1] * evidence_feat
            +
            gate[:, 1:2] * context_feat
        )

        fused_feat = self.post_fusion(
            fused_feat
        )

        outputs = self.heads(
            fused_feat
        )

        outputs.update(
            {
                "local_feat": local_feat,
                "global_feat": global_feat,
                "aligned_feat": aligned_feat,
                "evidence_feat": evidence_feat,
                "context_feat": context_feat,
                "fusion_gate": gate,
                "cross_attention": cross_weights,
            }
        )

        return outputs
