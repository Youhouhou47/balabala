"""Physical layer: real <-> complex mapping, Rayleigh+AWGN channel, MMSE-IRC equalizer.

Setup
-----
  * Both users transmit `L` complex symbols on the same time-frequency resource block.
  * Per-symbol independent Rayleigh fading: `h_u[ℓ] ~ CN(0,1)`.
  * AWGN: `n[ℓ] ~ CN(0, σ²)`. SNR is defined as 1/σ² with unit average symbol power.
  * Equal transmit power: each user is hard-normalized to mean symbol power = 1.
  * "Ideal channel equalization" -> perfect CSI of *both* users at the receiver.
    With one observation per symbol and two unknowns the inverse problem is
    rank-deficient; we apply MMSE-IRC per user, which produces the best linear
    estimate given the observation. The neural decoder then exploits the learned
    semantic prior to disambiguate the residual co-channel interference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import math
import torch


# ---------- real <-> complex helpers ----------

def real_to_complex_norm(z: torch.Tensor, target_power: float = 1.0,
                         eps: float = 1e-8) -> torch.Tensor:
    """(B, 2L) real -> (B, L) complex with per-row average symbol power = `target_power`.

    Power normalization is applied in the COMPLEX domain so each user has the same
    average transmit power regardless of latent norm. This satisfies the user
    requirement "equal transmit power" without a learnable PA.
    """
    B, two_L = z.shape
    assert two_L % 2 == 0, "latent dim must be even for complex pairing"
    L = two_L // 2
    z = z.view(B, L, 2)
    x = torch.complex(z[..., 0].contiguous(), z[..., 1].contiguous())  # (B, L)
    pwr = (x.real.pow(2) + x.imag.pow(2)).mean(dim=-1, keepdim=True)
    scale = torch.sqrt(target_power / (pwr + eps))
    return x * scale


def complex_to_real(x: torch.Tensor) -> torch.Tensor:
    """(B, L) complex -> (B, 2L) real."""
    return torch.stack([x.real, x.imag], dim=-1).reshape(x.size(0), -1)


# ---------- channel ----------

def _crandn(shape, device, dtype=torch.complex64):
    """Standard complex Gaussian samples with unit total variance per element."""
    real = torch.randn(shape, device=device)
    imag = torch.randn(shape, device=device)
    return torch.complex(real, imag).to(dtype) / math.sqrt(2.0)


@dataclass
class ChannelOutput:
    y: torch.Tensor       # (B, L) complex received samples
    h1: torch.Tensor      # (B, L) complex channel of user 1
    h2: torch.Tensor      # (B, L) complex channel of user 2
    sigma2: torch.Tensor  # () or (B,) noise variance used


def rayleigh_awgn_2user(x1: torch.Tensor, x2: torch.Tensor,
                       snr_db: float | torch.Tensor,
                       fading: str = "rayleigh") -> ChannelOutput:
    """Two-user superposition over the same resource block.

    SNR is defined per single user transmit symbol (`E[|x|²]=1`).
    With two users superposed at equal power, total received signal power is 2.
    """
    assert x1.shape == x2.shape and x1.is_complex()
    B, L = x1.shape
    device = x1.device

    if fading == "rayleigh":
        h1 = _crandn((B, L), device)
        h2 = _crandn((B, L), device)
    elif fading == "awgn":
        h1 = torch.ones((B, L), dtype=torch.complex64, device=device)
        h2 = torch.ones((B, L), dtype=torch.complex64, device=device)
    else:
        raise ValueError(f"unknown fading: {fading}")

    if isinstance(snr_db, (int, float)):
        snr_db_t = torch.tensor(float(snr_db), device=device)
    else:
        snr_db_t = snr_db.to(device)
    sigma2 = 10.0 ** (-snr_db_t / 10.0)
    n = _crandn((B, L), device) * torch.sqrt(sigma2)

    y = h1 * x1 + h2 * x2 + n
    return ChannelOutput(y=y, h1=h1, h2=h2, sigma2=sigma2)


# ---------- ideal MMSE-IRC equalizer ----------

def mmse_irc_equalize(y: torch.Tensor, h_self: torch.Tensor, h_other: torch.Tensor,
                      sigma2: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-symbol MMSE-IRC for the SISO 2-user superposition channel.

    With perfect CSI of both users:
        r_u[ℓ] = h_u*[ℓ] · y[ℓ] / (|h_1[ℓ]|² + |h_2[ℓ]|² + σ²)

    This is the linear MMSE estimate of `x_u[ℓ]` given `y[ℓ]` under unit per-user
    transmit power, treating the other user's signal as Gaussian interference and
    rejecting it as much as possible.
    """
    p1 = h_self.real.pow(2) + h_self.imag.pow(2)
    p2 = h_other.real.pow(2) + h_other.imag.pow(2)
    denom = p1 + p2 + sigma2 + eps
    return torch.conj(h_self) * y / denom


def zf_equalize(y: torch.Tensor, h_self: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Single-user zero-forcing (ignores the co-channel user); included for ablation."""
    p = h_self.real.pow(2) + h_self.imag.pow(2)
    return torch.conj(h_self) * y / (p + eps)


def mmse_pic_equalize_2user(y: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor,
                            sigma2: torch.Tensor, n_iters: int = 2,
                            eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    r"""MMSE-PIC for the 2-user superposition channel (P1 improvement over SIC).

    Unlike plain SIC which treats the cancelled-out interferer's residual as a
    constant ``sigma2``, MMSE-PIC tracks the *per-symbol posterior variance* of
    each user's estimate and feeds it back into the next iteration. This is the
    receiver-side dual of soft interference cancellation in classical NOMA /
    turbo equalisation literature (Wang & Poor 1999; Hochwald & ten Brink 2003).

    Bayesian derivation
    -------------------
    Model each transmit symbol as a Gaussian RV with unit prior variance:
        x_u ~ CN(mu_u, nu_u)        where  initially  mu_u = 0,  nu_u = 1
    After partial cancellation,
        y' = y - h_other * mu_other = h_self * x_self + h_other * (x_other - mu_other) + n
    The residual interferer term has variance ``p_other * nu_other``. So the
    effective noise on the self-user channel is::
        var_eff = p_other * nu_other + sigma2
    The MMSE estimator and its posterior variance are then::
        mu_self  = conj(h_self) * y' / (p_self + var_eff)
        nu_self  = var_eff / (p_self + var_eff)
    For ``nu_other = 1`` (no info about the other user) this reduces to MMSE-IRC.
    For ``nu_other -> 0`` (perfect cancellation) it reduces to single-user MMSE.
    So MMSE-PIC strictly *interpolates between MMSE-IRC and single-user MMSE*
    using the actual current uncertainty - which is exactly the information the
    plain SIC routine throws away.

    Iteration is **Jacobi-style** (both users updated from previous snapshot) so
    that the iteration is symmetric and order-independent, matching the existing
    ``sic_equalize_2user``. Set ``n_iters=0`` to recover MMSE-IRC exactly.

    Args:
        y:       (B, L) received complex samples.
        h1, h2:  (B, L) per-user channel coefficients (perfect CSI).
        sigma2:  noise variance, broadcastable.
        n_iters: number of refinement passes after the iter-0 MMSE-IRC init.

    Returns:
        (x_hat_1, x_hat_2), each (B, L) complex. These are the posterior means
        used by the rest of the system; the posterior variances are computed
        internally but not exposed (they are diagnostic-only).
    """
    p1 = h1.real.pow(2) + h1.imag.pow(2)
    p2 = h2.real.pow(2) + h2.imag.pow(2)

    # ---- iteration 0: MMSE-IRC init (nu_other = 1) ----
    denom_irc = p1 + p2 + sigma2 + eps
    mu1 = torch.conj(h1) * y / denom_irc
    mu2 = torch.conj(h2) * y / denom_irc
    # Posterior variances after iter 0:
    nu1 = (p2 + sigma2) / denom_irc
    nu2 = (p1 + sigma2) / denom_irc

    # ---- refinement passes (Jacobi) ----
    for _ in range(n_iters):
        mu1_prev, nu1_prev = mu1, nu1
        mu2_prev, nu2_prev = mu2, nu2

        # Effective noise on each user's channel given the OTHER user's
        # current posterior uncertainty.
        var_eff_for_1 = p2 * nu2_prev + sigma2
        var_eff_for_2 = p1 * nu1_prev + sigma2

        denom1 = p1 + var_eff_for_1 + eps
        denom2 = p2 + var_eff_for_2 + eps

        # Soft cancellation using previous posterior means.
        y_for_1 = y - h2 * mu2_prev
        y_for_2 = y - h1 * mu1_prev

        mu1 = torch.conj(h1) * y_for_1 / denom1
        mu2 = torch.conj(h2) * y_for_2 / denom2

        # Posterior variances for the next iteration.
        nu1 = var_eff_for_1 / denom1
        nu2 = var_eff_for_2 / denom2

    return mu1, mu2


def sic_equalize_2user_ordered(y: torch.Tensor, h1: torch.Tensor,
                               h2: torch.Tensor, sigma2: torch.Tensor,
                               n_iters: int = 2, eps: float = 1e-8
                               ) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Adaptive-ordered SIC for the 2-user channel (P2 attempt).

    Classical NOMA SIC decodes the strong user first, treating the weak user
    as noise, then subtracts and decodes the weak user. The pre-existing
    ``sic_equalize_2user`` uses Jacobi-style symmetric updates which throws
    away this ordering information.

    Per-symbol ordering: we examine ``|h_u|^2`` element-wise and decode
    whichever user has the larger channel gain FIRST in each iteration, then
    use that updated estimate to refine the weaker user (Gauss-Seidel style).
    This is the per-symbol analog of classical ordered SIC.

    Equivalent to ``sic_equalize_2user`` when ``|h1|^2 == |h2|^2``. Returns
    identical iter-0 estimates as plain SIC; differences accumulate at
    later iterations.

    Note: this is an INFERENCE-time swap of a component the encoder was
    trained against. P1 showed such swaps tend to produce negative transfer
    -- treat with caution.
    """
    p1 = h1.real.pow(2) + h1.imag.pow(2)
    p2 = h2.real.pow(2) + h2.imag.pow(2)

    # ---- iteration 0: MMSE-IRC for both ----
    denom_irc = p1 + p2 + sigma2 + eps
    x1_hat = torch.conj(h1) * y / denom_irc
    x2_hat = torch.conj(h2) * y / denom_irc

    # Per-symbol mask: True where user 1 is "stronger" and should be decoded first.
    u1_first = (p1 > p2)        # (B, L), bool

    # Pre-compute single-user denominators (used in each refinement step).
    denom_su_1 = p1 + sigma2 + eps
    denom_su_2 = p2 + sigma2 + eps

    for _ in range(n_iters):
        # Gauss-Seidel: order depends on per-symbol channel strength.
        # Branch 1: where u1_first is True, update u1 from prev u2, then u2 from new u1.
        x1_new_from1 = torch.conj(h1) * (y - h2 * x2_hat) / denom_su_1
        x2_new_from1 = torch.conj(h2) * (y - h1 * x1_new_from1) / denom_su_2

        # Branch 2: where u1_first is False, update u2 first, then u1 from new u2.
        x2_new_from2 = torch.conj(h2) * (y - h1 * x1_hat) / denom_su_2
        x1_new_from2 = torch.conj(h1) * (y - h2 * x2_new_from2) / denom_su_1

        # Per-symbol select based on the precomputed mask.
        x1_hat = torch.where(u1_first, x1_new_from1, x1_new_from2)
        x2_hat = torch.where(u1_first, x2_new_from1, x2_new_from2)

    return x1_hat, x2_hat


def sic_equalize_2user(y: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor,
                       sigma2: torch.Tensor, n_iters: int = 2,
                       eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric iterative SIC for the 2-user superposition channel.

    Why bidirectional/iterative (vs. classical ordered SIC)
    -------------------------------------------------------
    Classical NOMA SIC decodes the *strong* user first, treating the weak user
    as noise, then subtracts and decodes the weak one. With our equal-power
    setup neither user is dominant, so we instead refine both users in
    parallel: at iteration k, each user is re-estimated from
    `y - h_other · x̂_other^{(k-1)}` using a *single-user* MMSE rule. The
    initial estimate `x̂^{(0)}` is the linear MMSE-IRC solution.

    All operations are real or complex tensor ops with no hard decisions, so
    gradients flow back through both users — the encoder/decoder thus learn
    to *cooperate with* the iterative receiver during training.

    Args:
        y:       (B, L) received complex samples
        h1, h2:  (B, L) per-user channel coefficients (perfect CSI)
        sigma2:  noise variance (scalar, (B,) or broadcastable)
        n_iters: number of refinement passes (each refines both users once).
                 0 ⇒ behaves identically to plain MMSE-IRC.

    Returns:
        (x̂₁, x̂₂)  each (B, L) complex.
    """
    p1 = h1.real.pow(2) + h1.imag.pow(2)
    p2 = h2.real.pow(2) + h2.imag.pow(2)

    # ---- iteration 0: linear MMSE-IRC for both ----
    denom_irc = p1 + p2 + sigma2 + eps
    x1_hat = torch.conj(h1) * y / denom_irc
    x2_hat = torch.conj(h2) * y / denom_irc

    # ---- refinement passes ----
    for _ in range(n_iters):
        # Use the previous iterate of the *other* user — note we read
        # x1_hat/x2_hat snapshot then update both, so the iteration is
        # symmetric (Jacobi-style, not Gauss–Seidel).
        x1_prev = x1_hat
        x2_prev = x2_hat

        y_for_1 = y - h2 * x2_prev
        y_for_2 = y - h1 * x1_prev

        # Single-user MMSE on the residual; σ² approximates residual variance.
        x1_hat = torch.conj(h1) * y_for_1 / (p1 + sigma2 + eps)
        x2_hat = torch.conj(h2) * y_for_2 / (p2 + sigma2 + eps)

    return x1_hat, x2_hat
