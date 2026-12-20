from __future__ import annotations

import torch
from torch import nn


class GlobalTransformer(nn.Module):
    """Model long-range context over per-position statistics.

    v6: Input [B, 32, 16] → Linear → Transformer → pooled [B, d_model]
    v7: Input [B, 1024, 18] → Conv1d patch → Linear → Transformer → pooled [B, d_model]
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_patch_embed: bool = False,
        patch_stride: int = 8,
    ) -> None:
        super().__init__()
        self.use_patch_embed = use_patch_embed

        if use_patch_embed:
            # v7: Conv1d downsampling: [B, 1024, 18] → [B, 128, d_model]
            self.patch_conv = nn.Sequential(
                nn.Conv1d(input_dim, d_model // 2, kernel_size=patch_stride * 2,
                          stride=patch_stride, padding=patch_stride // 2, bias=False),
                nn.BatchNorm1d(d_model // 2),
                nn.GELU(),
                nn.Conv1d(d_model // 2, d_model, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm1d(d_model),
                nn.GELU(),
            )
            # After conv: channels=input_dim→d_model, length=1024/patch_stride=128
            # Need to transpose: [B, d_model, 128] → [B, 128, d_model]
            self.input_proj = None  # patch_conv already projects to d_model
        else:
            # v6: simple linear projection
            self.patch_conv = None
            self.input_proj = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, padding_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.patch_conv is not None:
            # v7: [B, L, D] → [B, D, L] → Conv1d → [B, d_model, L'] → [B, L', d_model]
            x = tokens.transpose(1, 2)  # [B, D, L]
            x = self.patch_conv(x)      # [B, d_model, L']
            x = x.transpose(1, 2)        # [B, L', d_model]
        else:
            x = self.input_proj(tokens)  # [B, L, d_model]

        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x = self.norm(x)
        pooled = x.mean(dim=1)
        return x, pooled
