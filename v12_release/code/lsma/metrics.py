"""Evaluation-only metrics for the LSMA / Semantic-NOMA system.

Why these definitions?
----------------------
Semantic communication has no explicit bitstream, so the classical BER / BLER
metrics need a careful re-interpretation. We adopt the following conventions
so the curves remain directly comparable to traditional NOMA / OFDM papers:

  * **Sign-bit BER**:  treat the sign of each latent dimension as one
    transmitted bit. BER = Hamming(sign(z), sign(ẑ)) / D. With D = 256, this
    gives 256 bits per "semantic packet". This is the only bit-level definition
    that is (a) channel-symbol-aligned and (b) requires no extra quantizer.

  * **Cosine-threshold BLER**:  a semantic block is "received correctly" iff
    cos(f, f̂) ≥ τ (default τ = 0.5).  BLER = fraction of test samples below τ.
    This corresponds to "the receiver's reconstruction is good enough to drive
    a downstream task (zero-shot CLIP classification, retrieval, …)".

  * **True PAPR (dB)**:  max|x|² / mean|x|², averaged across batch, in dB.
    Different from `losses.py`'s soft surrogate that is used for training.

  * **Throughput (bits / channel use)**:
        T = U × (D / L) × (1 − BLER)
    where U = #users (2), D = latent real-dim (256), L = complex symbols (128).
    Ceiling = 4 bits/use; (1 − BLER) is the fraction of transmissions that
    deliver a useful semantic block. Equivalent to spectral efficiency on a
    unit-bandwidth channel.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


# ---------- per-sample primitives (return tensor of shape (B,)) ----------

def sign_bit_errors(z_orig: torch.Tensor, z_hat: torch.Tensor) -> torch.Tensor:
    """Per-sample sign-bit BER. Inputs (B, D). Output (B,)."""
    b_orig = (z_orig > 0)
    b_hat = (z_hat > 0)
    return (b_orig != b_hat).float().mean(dim=-1)


def cosine_block_errors(f: torch.Tensor, f_hat: torch.Tensor,
                        threshold: float = 0.5) -> torch.Tensor:
    """Per-sample block-error indicator: 1 if cos(f, f̂) < threshold."""
    cos = F.cosine_similarity(f, f_hat, dim=-1)
    return (cos < threshold).float()


def papr_linear(x_complex: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-sample true PAPR (linear). Input (B, L) complex. Output (B,)."""
    p = x_complex.real.pow(2) + x_complex.imag.pow(2)        # (B, L)
    return p.max(dim=-1).values / (p.mean(dim=-1) + eps)


def papr_db(x_complex: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-sample PAPR in dB."""
    return 10.0 * torch.log10(papr_linear(x_complex) + eps)


# ---------- aggregated batch metrics ----------

def throughput_bits_per_use(num_users: int, D_real: int, L_complex: int,
                            bler: float) -> float:
    """System throughput (bits / channel use)."""
    return float(num_users) * (float(D_real) / float(L_complex)) * (1.0 - float(bler))


def evaluate_batch(out: Dict[str, torch.Tensor],
                   f1: torch.Tensor, f2: torch.Tensor,
                   bler_threshold: float = 0.5) -> Dict[str, torch.Tensor]:
    """Compute all eval-time metrics for a single forward pass.

    Returns a dict of *per-sample* tensors (shape (B,)) so the caller can
    average across the test set without losing the per-sample distribution.
    """
    return {
        # BER (per-user and joint)
        "ber_user1": sign_bit_errors(out["z1"], out["z1_hat"]),
        "ber_user2": sign_bit_errors(out["z2"], out["z2_hat"]),

        # BLER (per-user and joint)
        "bler_user1": cosine_block_errors(f1, out["f1_hat"], bler_threshold),
        "bler_user2": cosine_block_errors(f2, out["f2_hat"], bler_threshold),

        # Cosine reconstruction quality (also returned by main loss but kept
        # here as a per-sample tensor for consistency)
        "cos_user1": F.cosine_similarity(f1, out["f1_hat"], dim=-1),
        "cos_user2": F.cosine_similarity(f2, out["f2_hat"], dim=-1),

        # MSE per-sample
        "mse_user1": (f1 - out["f1_hat"]).pow(2).mean(dim=-1),
        "mse_user2": (f2 - out["f2_hat"]).pow(2).mean(dim=-1),

        # PAPR (in dB) per user
        "papr_user1_db": papr_db(out["x1"]),
        "papr_user2_db": papr_db(out["x2"]),
    }
