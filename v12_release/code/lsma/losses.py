"""Multi-objective loss following PDF blueprint §7.

L = λ₁·L_semantic + λ₂·L_separation + λ₃·L_power + λ₄·L_PAPR + λ₅·L_fairness

Adjustments vs. the blueprint
-----------------------------
* L_semantic uses MSE between reconstructed CLIP feature `f̂_u` and the original
  `f_u`, plus a small cosine-distance term to encourage direction recovery
  (cosine matters for downstream zero-shot CLIP classification).
* L_separation = squared cosine similarity between the *post-interleaver*
  transmitted vectors `\tilde{z}_1` and `\tilde{z}_2`. Drives them to be
  orthogonal in the access space, i.e. low coherence after our (admittedly
  trivial) physical mapping.
* L_power = (E|x|² - 1)². Already near zero thanks to hard normalization in
  `channel.real_to_complex_norm`; kept as a sanity term.
* L_PAPR = log-sum-exp soft maximum of |x|² normalized by mean — a
  differentiable surrogate for true PAPR, encouraging hardware-friendly
  waveforms even though no PA non-linearity is modeled here.
* L_fairness = squared difference of per-user reconstruction errors —
  prevents the optimizer from sacrificing one user.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossWeights:
    semantic: float = 1.0
    separation: float = 0.2
    power: float = 0.05
    papr: float = 0.01
    fairness: float = 0.05
    papr_alpha: float = 8.0  # log-sum-exp temperature
    cos_share: float = 0.1   # weight of cosine-distance term inside L_semantic
                             # (final coefficient on (1-cos) is semantic·cos_share·0.5)
    # ---- v5: explicit bit-fidelity term on encoder/decoder latent signs ----
    bit_fidelity: float = 0.0    # set > 0 to enable; 0.0 disables it (back-compat)
    signbit_beta: float = 1.0    # tanh sharpness; ramped from beta_start -> beta_end
                                 # by the trainer over the course of training.
    # ---- V12: LDPC parity loss (codebook projection) -----------------------
    parity: float = 0.0          # set > 0 to enable; 0.0 disables it
    parity_beta: float = 1.0     # tanh sharpness for parity_loss surrogate;
                                 # ramped by trainer (parity_beta_start ->
                                 # parity_beta_end) like signbit_beta.

    @classmethod
    def from_cfg(cls, cfg: dict) -> "LossWeights":
        return cls(
            semantic=cfg.get("lambda_semantic", 1.0),
            separation=cfg.get("lambda_separation", 0.2),
            power=cfg.get("lambda_power", 0.05),
            papr=cfg.get("lambda_papr", 0.01),
            fairness=cfg.get("lambda_fairness", 0.05),
            papr_alpha=cfg.get("papr_alpha", 8.0),
            cos_share=cfg.get("cos_share", 0.1),
            bit_fidelity=cfg.get("lambda_bit_fidelity", 0.0),
            signbit_beta=cfg.get("signbit_beta_start", 1.0),
            parity=cfg.get("lambda_parity", 0.0),
            parity_beta=cfg.get("parity_beta_start", 1.0),
        )


def _cos_sim(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=-1, eps=eps)


def _soft_papr(x_complex: torch.Tensor, alpha: float = 8.0,
               eps: float = 1e-8) -> torch.Tensor:
    """Differentiable PAPR proxy.

    True PAPR = max|x|² / mean|x|². We replace `max` by `(1/α) log Σ exp(α·|x|²)`
    which upper-bounds it. As α->∞ it tends to the true PAPR.

    Returns: scalar mean over batch.
    """
    p = x_complex.real.pow(2) + x_complex.imag.pow(2)        # (B, L)
    mean_p = p.mean(dim=-1, keepdim=True) + eps
    soft_max = torch.logsumexp(alpha * p, dim=-1, keepdim=True) / alpha
    papr = soft_max.squeeze(-1) / mean_p.squeeze(-1)
    return papr.mean()


def signbit_fidelity_loss(z: torch.Tensor, z_hat: torch.Tensor,
                          beta: float = 10.0) -> torch.Tensor:
    """Soft Hamming-like loss between sign(z) and sign(z_hat).

    For large `beta`, tanh(beta·z) ≈ sign(z), so the product
    tanh(beta·z) · tanh(beta·z_hat) ≈ +1 when signs agree, -1 when they
    differ. Returning 0.5·(1 - mean(product)) yields a value in [0, 1]:
    0 = perfect sign agreement on every dim, 1 = always-flipped.

    The function is fully differentiable, so the encoder gets a clear
    gradient pushing each dimension's pre-channel sign to survive the
    channel + equalizer round-trip. We *do not* hard-binarize z because
    that would zero out gradients at low |z|, exactly where BER is worst.

    Args:
        z:     (B, D) — pre-channel encoder output
        z_hat: (B, D) — post-channel decoder input (after deinterleave)
        beta:  tanh sharpness. Trainer ramps it up over epochs so the
               loss starts soft (smooth gradient) and ends near hard sign.
    """
    return 0.5 * (1.0 - (torch.tanh(beta * z) * torch.tanh(beta * z_hat)).mean())


class LSMALoss(nn.Module):
    """Compute the composite loss and return per-component dict for logging."""

    def __init__(self, weights: LossWeights):
        super().__init__()
        self.w = weights

    def forward(self, out: Dict[str, torch.Tensor],
                f1: torch.Tensor, f2: torch.Tensor) -> tuple[torch.Tensor, Dict[str, float]]:
        f1_hat = out["f1_hat"]
        f2_hat = out["f2_hat"]
        z1t = out["z1_tilde"]
        z2t = out["z2_tilde"]
        x1 = out["x1"]
        x2 = out["x2"]

        # ---- L_semantic: MSE + (1 - cos) ----
        mse1 = F.mse_loss(f1_hat, f1)
        mse2 = F.mse_loss(f2_hat, f2)
        cos1 = (1.0 - _cos_sim(f1_hat, f1)).mean()
        cos2 = (1.0 - _cos_sim(f2_hat, f2)).mean()
        L_semantic = 0.5 * (mse1 + mse2) + self.w.cos_share * 0.5 * (cos1 + cos2)

        # ---- L_separation: post-interleaver coherence ----
        sep = _cos_sim(z1t, z2t)
        L_separation = (sep ** 2).mean()

        # ---- L_power: enforce unit avg power per user ----
        p1 = (x1.real.pow(2) + x1.imag.pow(2)).mean()
        p2 = (x2.real.pow(2) + x2.imag.pow(2)).mean()
        L_power = (p1 - 1.0).pow(2) + (p2 - 1.0).pow(2)

        # ---- L_PAPR: soft max-to-mean ratio ----
        L_papr = 0.5 * (_soft_papr(x1, self.w.papr_alpha) +
                        _soft_papr(x2, self.w.papr_alpha))

        # ---- L_fairness: variance of per-user error ----
        e1 = F.mse_loss(f1_hat, f1, reduction="none").mean(dim=-1)
        e2 = F.mse_loss(f2_hat, f2, reduction="none").mean(dim=-1)
        L_fair = ((e1.mean() - e2.mean()) ** 2)

        # ---- L_bit (v5): sign-fidelity between pre-channel z and post-channel ẑ ----
        # Cheap when bit_fidelity == 0: skip the tensor work entirely so old
        # configs (v1..v4) still get exactly the same loss values.
        if self.w.bit_fidelity > 0.0 and "z1" in out and "z1_hat" in out:
            L_bit = 0.5 * (signbit_fidelity_loss(out["z1"], out["z1_hat"],
                                                 beta=self.w.signbit_beta)
                          + signbit_fidelity_loss(out["z2"], out["z2_hat"],
                                                  beta=self.w.signbit_beta))
        else:
            L_bit = torch.zeros((), device=f1.device, dtype=f1.dtype)

        # ---- L_parity (V12): LDPC codebook-projection on TX-side z ----
        # System.forward computes ``out['L_parity_raw']`` (zero when LDPC is
        # disabled). The trainer anneals ``parity_beta`` epoch-wise.
        L_parity = out.get("L_parity_raw",
                           torch.zeros((), device=f1.device, dtype=f1.dtype))
        cb_viol = out.get("codebook_violation",
                          torch.zeros((), device=f1.device, dtype=f1.dtype))

        total = (self.w.semantic    * L_semantic
                 + self.w.separation * L_separation
                 + self.w.power      * L_power
                 + self.w.papr       * L_papr
                 + self.w.fairness   * L_fair
                 + self.w.bit_fidelity * L_bit
                 + self.w.parity      * L_parity)

        comps = {
            "loss":            total.detach().item(),
            "L_semantic":      L_semantic.detach().item(),
            "L_separation":    L_separation.detach().item(),
            "L_power":         L_power.detach().item(),
            "L_PAPR":          L_papr.detach().item(),
            "L_fairness":      L_fair.detach().item(),
            "L_bit":           L_bit.detach().item(),
            "signbit_beta":    float(self.w.signbit_beta),
            "L_parity":        L_parity.detach().item(),
            "parity_beta":     float(self.w.parity_beta),
            "codebook_viol":   cb_viol.detach().item(),
            "mse_user1":       mse1.detach().item(),
            "mse_user2":       mse2.detach().item(),
            "cos_user1":       (1.0 - cos1).detach().item(),  # cos-sim
            "cos_user2":       (1.0 - cos2).detach().item(),
            "post_pi_cos":     sep.mean().detach().item(),
        }
        return total, comps
