"""Learned residual refinement on top of a hand-designed equalizer (e.g. SIC).

Motivation
----------
SIC / MMSE-IRC are *Bayes-optimal under the Gaussian assumption* on the
transmitted symbols. But in this system the symbols are produced by a
neural encoder; their distribution is non-Gaussian and shaped by training.
A learned module on the equalized stream can pick up encoder-specific
structure (e.g. clustering, soft-constellation regularities, residual MAI
that correlates across neighbouring symbols) that the classical estimator
throws away.

Design (v5: sequence-aware)
---------------------------
Two modes, selected by `n_blocks`:

* `n_blocks == 0` — point-wise MLP (legacy v3 behaviour). Per-symbol
  features get a 2-layer MLP and a per-symbol residual is added to (r1, r2).
* `n_blocks > 0`  — sequence-aware refiner. After an input projection to
  `hidden` channels, `n_blocks` residual Conv1d blocks operate over the
  symbol axis with kernel size `kernel`. This lets the network exploit
  *neighbouring* symbols, which is exactly where MAI residuals live after
  the per-user interleaver scrambles the second user's signature.

Input feature per symbol (11-dim):
    [r1.real, r1.imag, r2.real, r2.imag,           # SIC output
     h1.real, h1.imag, h2.real, h2.imag,           # CSI
     |h1|², |h2|², log(σ²)]                        # power summary
Output: residual (4-dim, real+imag for both users), added to (r1, r2).

Initialisation
--------------
The module is initialised so the *output is zero* (last layer's weights and
bias = 0). At step 0 the refiner is a pure identity; gradients only modify
behaviour where it actively helps. This keeps SIC's good initial behaviour
and prevents early-training divergence even when `n_blocks > 0`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


IN_DIM = 11
OUT_DIM = 4


class _ResConvBlock(nn.Module):
    """Pre-norm residual Conv1d block over the symbol axis.

    Layout: x = x + Conv1d(k) -> GELU -> Conv1d(1)  (depthwise-style mix
    -> pointwise-style mix). LayerNorm over channel axis is applied first
    so the block stays stable when `n_blocks` is increased.
    """

    def __init__(self, channels: int, kernel: int = 5):
        super().__init__()
        pad = kernel // 2
        self.norm = nn.LayerNorm(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel, padding=pad)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)  -- LayerNorm wants channels last.
        h = self.norm(x)
        # Conv1d wants (B, C, L). Permute, conv, permute back.
        h = h.transpose(1, 2)
        h = self.conv1(h)
        h = self.act(h)
        h = self.conv2(h)
        h = h.transpose(1, 2)
        return x + h


class _TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block over the symbol axis.

    Unlike `_ResConvBlock` (kernel=5, local context), this lets every symbol
    attend to every other symbol -- which matters because the per-user
    interleaver scrambles MAI residue across non-adjacent positions.
    """

    def __init__(self, channels: int, n_heads: int = 4, ff_mult: int = 2,
                 dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, n_heads,
                                          dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * ff_mult),
            nn.GELU(),
            nn.Linear(channels * ff_mult, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        h = self.norm2(x)
        x = x + self.ff(h)
        return x


class ReceiverRefiner(nn.Module):
    """Learned residual refinement.

    Three modes selected by (`refiner_type`, `n_blocks`):
      - ("conv1d", 0):    point-wise MLP (legacy v3)
      - ("conv1d", >0):   sequence-aware Conv1d residual blocks (v5..v9 default)
      - ("transformer", N): self-attention residual blocks (v10 -- global context)
    """

    def __init__(self, hidden: int = 32, init_zero_output: bool = True,
                 n_blocks: int = 0, kernel: int = 5,
                 refiner_type: str = "conv1d",
                 n_heads: int = 4):
        super().__init__()
        self.n_blocks = n_blocks
        self.refiner_type = refiner_type

        if n_blocks <= 0:
            # Legacy v3 path: per-symbol MLP.
            self.in_proj = None
            self.blocks = None
            self.net = nn.Sequential(
                nn.Linear(IN_DIM, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, OUT_DIM),
            )
            zero_target = self.net[-1]
        else:
            # Sequence-aware path: choose conv1d vs transformer.
            self.in_proj = nn.Linear(IN_DIM, hidden)
            if refiner_type == "transformer":
                self.blocks = nn.ModuleList([
                    _TransformerBlock(hidden, n_heads=n_heads)
                    for _ in range(n_blocks)
                ])
            else:
                self.blocks = nn.ModuleList([
                    _ResConvBlock(hidden, kernel=kernel)
                    for _ in range(n_blocks)
                ])
            self.net = nn.Linear(hidden, OUT_DIM)
            zero_target = self.net

        if init_zero_output:
            nn.init.zeros_(zero_target.weight)
            nn.init.zeros_(zero_target.bias)

    def forward(self, r1: torch.Tensor, r2: torch.Tensor,
                h1: torch.Tensor, h2: torch.Tensor,
                sigma2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """All complex tensors are (B, L). sigma2 is scalar / (B,) / (B,1).

        Returns refined (r1', r2') = (r1 + Δr1, r2 + Δr2).
        """
        # Build per-symbol feature vector (B, L, 11)
        p1 = h1.real.pow(2) + h1.imag.pow(2)
        p2 = h2.real.pow(2) + h2.imag.pow(2)
        # log(sigma2) — broadcast to (B, L)
        if sigma2.dim() == 0:
            log_s2 = torch.full_like(r1.real, math.log(float(sigma2.item()) + 1e-12))
        else:
            s = sigma2
            while s.dim() < r1.dim():
                s = s.unsqueeze(-1)
            log_s2 = torch.log(s + 1e-12).expand_as(r1.real)

        feats = torch.stack([
            r1.real, r1.imag, r2.real, r2.imag,
            h1.real, h1.imag, h2.real, h2.imag,
            p1, p2, log_s2,
        ], dim=-1)  # (B, L, 11)

        if self.n_blocks <= 0:
            delta = self.net(feats)  # (B, L, 4)
        else:
            h = self.in_proj(feats)  # (B, L, hidden)
            for blk in self.blocks:
                h = blk(h)
            delta = self.net(h)      # (B, L, 4)

        d1 = torch.complex(delta[..., 0], delta[..., 1])
        d2 = torch.complex(delta[..., 2], delta[..., 3])
        return r1 + d1, r2 + d2
