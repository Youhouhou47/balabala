"""Multi-layer Transformer semantic decoder (mirrors encoder.py).

Maps the equalized + de-interleaved real latent vector back to a 512-D
estimate of the original CLIP feature.

If `num_users > 1`, the *body* of the decoder (input proj + transformer +
norm) is shared across users, but the *output projection* is per-user.
Rationale: the channel-induced corruption pattern is the same for all users
(both face the same Rayleigh+SIC pipeline), so most of the de-noising work
can be shared; only the final mapping back to the modality-specific CLIP
sub-manifold needs to specialise.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SemanticDecoder(nn.Module):
    def __init__(self,
                 in_dim: int = 256,
                 out_dim: int = 512,
                 n_tokens: int = 16,
                 d_model: int = 128,
                 n_heads: int = 4,
                 n_layers: int = 4,
                 ff_mult: int = 4,
                 dropout: float = 0.1,
                 num_users: int = 1):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.num_users = num_users

        self.input_proj = nn.Linear(in_dim, n_tokens * d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        if num_users > 1:
            self.output_proj = nn.ModuleList([
                nn.Linear(n_tokens * d_model, out_dim) for _ in range(num_users)
            ])
        else:
            self.output_proj = nn.Linear(n_tokens * d_model, out_dim)

    def forward(self, z_hat: torch.Tensor, user_id: int = 0) -> torch.Tensor:
        """z_hat: (B, in_dim) -> f_hat: (B, out_dim).

        `user_id` is ignored if num_users == 1.
        """
        B = z_hat.size(0)
        h = self.input_proj(z_hat).view(B, self.n_tokens, self.d_model)
        h = h + self.pos_emb
        h = self.transformer(h)
        h = self.norm(h)
        flat = h.flatten(1)
        if self.num_users > 1:
            f_hat = self.output_proj[user_id](flat)
        else:
            f_hat = self.output_proj(flat)
        return f_hat
