"""User-specific deterministic interleaver.

Role in LSMA
------------
The PDF blueprint warns that "embedding distance ≠ separability after the channel"
(§3). The user requirement asks: *if two messages have high cosine similarity,
scatter them via a rule analogous to traditional interleaving so the receiver can
still recover them.* We adopt the **always-on per-user interleaver** form:

    π_u(z) = Sign_u ⊙ Permute_u(z)

where `Permute_u` is a fixed random permutation and `Sign_u` is a fixed ±1 mask,
both derived deterministically from a per-user seed and shared with the receiver.

Why "always on" rather than gated by the threshold:
    * Cleanly removes the need to side-signal "interleaved or not" to Rx.
    * Strict generalization: dissimilar pairs are unaffected up to a fixed
      orthogonal-like map; similar pairs become decorrelated.
    * Identical to the role of a CDMA spreading sequence (here applied to a
      latent vector instead of a chip sequence).

The cosine-similarity threshold becomes a **diagnostic** flag indicating which
batches actually "needed" scattering — useful for analysis and possible future
adaptive scheduling, but not required for correctness.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class UserInterleaver(nn.Module):
    """Per-user permutation + sign-flip; identical at TX and RX."""

    def __init__(self, dim: int, num_users: int = 2, seed: int = 1234,
                 enabled: bool = True):
        super().__init__()
        self.dim = dim
        self.num_users = num_users
        self.enabled = enabled

        g = torch.Generator().manual_seed(seed)
        perms = torch.stack([torch.randperm(dim, generator=g) for _ in range(num_users)])
        signs = torch.stack([
            (torch.randint(0, 2, (dim,), generator=g) * 2 - 1).float()
            for _ in range(num_users)
        ])
        # Pre-compute inverse permutations once
        inv_perms = torch.stack([torch.argsort(p) for p in perms])
        # Register as buffers so they move with .to(device) and are saved in checkpoints
        self.register_buffer("perms", perms)         # (U, dim) long
        self.register_buffer("inv_perms", inv_perms) # (U, dim) long
        self.register_buffer("signs", signs)         # (U, dim) float

    def interleave(self, z: torch.Tensor, user_id: int) -> torch.Tensor:
        """z: (B, dim) -> (B, dim), apply π_u."""
        if not self.enabled:
            return z
        return z[:, self.perms[user_id]] * self.signs[user_id].unsqueeze(0)

    def deinterleave(self, z_tilde: torch.Tensor, user_id: int) -> torch.Tensor:
        """Inverse of `interleave`. Sign mask is its own inverse (±1)."""
        if not self.enabled:
            return z_tilde
        z = z_tilde * self.signs[user_id].unsqueeze(0)
        return z[:, self.inv_perms[user_id]]
