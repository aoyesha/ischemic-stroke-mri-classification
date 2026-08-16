"""Attention Gate mechanism (manuscript p.13-14, p.55-58; Schlemper et al., 2019).

Adapted for this study's plain encoder-only classifier (Figure 3.1), which has
no decoder/skip-connection pathway to source an external, cross-layer gating
signal from -- unlike the original Attention U-Net design. Each gate instead
derives its own gating signal from the same feature map via global average
pooling, which collapses all spatial detail into a single per-channel summary
vector: a legitimate "coarser-scale representation" (the manuscript's own
phrase, p.56) of that same block's output, just self-referential rather than
cross-layer since there is no separate decoder to borrow one from.

Given a feature map x of shape (B, C, H, W):
  1. theta_x = 1x1 conv on x                      -> (B, F_int, H, W)
  2. g       = global-average-pool(x)              -> (B, C, 1, 1)
     phi_g   = 1x1 conv on g                       -> (B, F_int, 1, 1)
  3. combined = ReLU(theta_x + phi_g)              -> (B, F_int, H, W), phi_g broadcasts
  4. psi     = sigmoid(1x1 conv(combined))         -> (B, 1, H, W), per-pixel attention in [0, 1]
  5. output  = x * psi                             -> (B, C, H, W), same shape as input
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AttentionGate(nn.Module):
    """Self-gated spatial attention block, applied after a conv+pool stage."""

    def __init__(self, in_channels: int, inter_channels: int | None = None) -> None:
        super().__init__()
        inter_channels = inter_channels or max(1, in_channels // 2)

        self.theta_x = nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=True)
        self.phi_g = nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=True)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        theta_x = self.theta_x(x)                    # (B, F_int, H, W)

        g = self.global_pool(x)                       # (B, C, 1, 1) -- coarser-scale representation
        phi_g = self.phi_g(g)                          # (B, F_int, 1, 1)

        combined = self.relu(theta_x + phi_g)          # broadcasts phi_g across H, W
        attention = self.sigmoid(self.psi(combined))    # (B, 1, H, W)

        return x * attention                            # elementwise, broadcasts across channels