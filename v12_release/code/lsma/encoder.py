"""Multi-layer Transformer semantic encoder.

Maps a 512-D CLIP feature into a real-valued latent vector of length
`latent_real_dim` (e.g. 256 -> 128 complex symbols downstream).

Design
------
A vector input has no natural sequence dimension. We project it linearly
into `n_tokens × d_model`, add a learned positional embedding, run a stack
of standard `TransformerEncoderLayer`s, and project the flattened output
back to `latent_real_dim`. This is faithful to "multi-layer Transformer
encoder" while keeping parameter count ~1-2M.

If `num_users > 1`, the *input projection* is per-user (modality-specific)
while the Transformer body and output projection are shared. This mirrors
the decoder design and lets the encoder adapt to each modality's statistics
(image-CLIP vs text-CLIP have different distribution shapes).

Anti-overfit:
    Dropout in attention / FFN, GELU activation, weight decay (set in optimizer).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _FiLMHead(nn.Module):
    """v7-α: SNR-conditioned modulation of the encoder output.

    Maps a (per-batch) SNR value (in dB) into per-dim affine parameters
    (γ, β). Output is `(1+γ)*z + β`, so when (γ,β) = 0 the modulation is
    the identity (we initialize the last layer to zero to start from
    identity). This lets the encoder learn SNR-specific allocation
    strategies (e.g. concentrate energy in fewer dims at high SNR vs
    distribute for diversity at low SNR) without changing param count
    much.
    """

    def __init__(self, out_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * out_dim),
        )
        # zero-init the last layer so the modulation starts as identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, snr_db: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # snr_db: scalar tensor or (B,) or (B,1)
        if snr_db.dim() == 0:
            snr_db = snr_db.view(1, 1)
        elif snr_db.dim() == 1:
            snr_db = snr_db.unsqueeze(-1)
        # Normalize SNR_dB to [-1, 1] approximately (training range -5..25)
        snr_norm = (snr_db.to(torch.float32) - 10.0) / 15.0
        gb = self.net(snr_norm)             # (B or 1, 2*out_dim)
        gamma, beta = gb.chunk(2, dim=-1)   # each (B or 1, out_dim)
        return gamma, beta


class SemanticEncoder(nn.Module):
    def __init__(self,
                 in_dim: int = 512,
                 out_dim: int = 256,
                 n_tokens: int = 16,
                 d_model: int = 128,
                 n_heads: int = 4,
                 n_layers: int = 4,
                 ff_mult: int = 4,
                 dropout: float = 0.1,
                 num_users: int = 1,
                 bipolar_head: bool = False,
                 bipolar_scale: float = 1.0,
                 film_snr: bool = False,
                 film_hidden: int = 32):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.num_users = num_users
        # ---- v6-A: optional bipolar squash on encoder output ----
        # When `bipolar_head=True`, the post-projection latent is wrapped in a
        # `bipolar_scale * tanh(...)`, pushing each dim toward ±bipolar_scale
        # for non-trivial inputs. This biases the encoder toward sign-only
        # information carriage, which is exactly what L_bit rewards. The
        # subsequent `real_to_complex_norm` still rescales to unit avg power,
        # so the only effective change is the *shape* of the latent (more
        # bipolar) — not its absolute scale.
        self.bipolar_head = bipolar_head
        self.bipolar_scale = bipolar_scale
        # ---- v7-α: SNR-conditioned FiLM head ----
        # If enabled, the encoder takes (f, snr_db) and modulates its output
        # via per-batch (γ, β). Identity at init thanks to zero-init.
        self.film_snr = film_snr
        if film_snr:
            self.film = _FiLMHead(out_dim, hidden=film_hidden)
        else:
            self.film = None

        if num_users > 1:
            self.input_proj = nn.ModuleList([
                nn.Linear(in_dim, n_tokens * d_model) for _ in range(num_users)
            ])
        else:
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
        self.output_proj = nn.Linear(n_tokens * d_model, out_dim)

    def forward(self, x: torch.Tensor, user_id: int = 0,
                snr_db: torch.Tensor | float | None = None) -> torch.Tensor:
        """x: (B, in_dim) -> z: (B, out_dim).

        `user_id` is ignored if num_users == 1.
        `snr_db` is only used when `film_snr=True`; otherwise ignored.
        """
        B = x.size(0)
        if self.num_users > 1:
            h = self.input_proj[user_id](x).view(B, self.n_tokens, self.d_model)
        else:
            h = self.input_proj(x).view(B, self.n_tokens, self.d_model)
        h = h + self.pos_emb
        h = self.transformer(h)
        h = self.norm(h)
        z = self.output_proj(h.flatten(1))
        # ---- v7-α: FiLM modulation by SNR ----
        if self.film is not None and snr_db is not None:
            if not isinstance(snr_db, torch.Tensor):
                snr_db = torch.tensor(float(snr_db), device=z.device)
            else:
                snr_db = snr_db.to(z.device)
            gamma, beta = self.film(snr_db)
            # Broadcast (1, D) to (B, D) when SNR is a scalar
            if gamma.size(0) == 1 and B > 1:
                gamma = gamma.expand(B, -1)
                beta = beta.expand(B, -1)
            z = (1.0 + gamma) * z + beta
        if self.bipolar_head:
            z = self.bipolar_scale * torch.tanh(z)
        return z
