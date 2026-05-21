"""LDPC outer-code wrapper for V12 = V9 + 1/3-rate LDPC.

This module bridges V9's continuous-latent JSCC pipeline (``lsma.system``) and
the bit-domain Gallager LDPC code in :mod:`lsma.digital_ldpc`.

See ``runs/v9_release/V12_LDPC_DESIGN.md`` for the full mathematical setup.

What this module provides
-------------------------
1. ``LDPCOuter`` — a ``nn.Module`` that holds a single ``LDPCCode`` instance
   and exposes V9-friendly methods:

   * :meth:`parity_loss` — soft codeword-projection loss (training-time term
     to push ``sign(z)`` into the LDPC codebook manifold; STE-friendly via
     a smooth ``tanh``-based surrogate).
   * :meth:`correct_signs` — RX-side BP correction that flips wrong signs
     while keeping ``|z|`` intact (V12 §7.2-§7.3).
   * :meth:`extract_sign_llr` — real latent → channel LLR for BP.
   * :meth:`encode_info_bits` / :meth:`info_bits_from_codeword` /
     :meth:`info_bits_from_signs` — helpers for tests and metrics.
   * :meth:`codebook_violation` — diagnostic: fraction of parity checks
     violated by ``sign(z)``.

Bit / sign convention (matches :mod:`lsma.digital_ldpc`)
--------------------------------------------------------
* codeword bit ``c ∈ {0, 1}``  ↔  BPSK symbol ``x = 1 − 2c ∈ {+1, −1}``
* For V9 latents:  ``bit = (z < 0)``  (so ``z > 0`` → bit = 0).
* Channel LLR convention: ``LLR > 0  ⇒  P(bit=0) > P(bit=1)``  ⇒  favours
  ``z > 0``. Therefore ``LLR ≈ 2 z / σ²``.

This convention is consistent throughout V9 (``signbit_fidelity_loss``
treats ``sign(z) > 0`` as bit = 0, see ``lsma/losses.py`` and ``metrics.py``).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .digital_ldpc import LDPCCode


# =============================================================================
# LDPCOuter
# =============================================================================

class LDPCOuter(nn.Module):
    """V9-friendly nn.Module wrapper around :class:`LDPCCode`.

    Parameters
    ----------
    n        : codeword length (must equal V9's ``latent_real_dim``).
    d_v, d_c : regular LDPC degrees. Code rate ``r ≈ 1 − d_v / d_c``.
               Recommended: ``(d_v, d_c) = (4, 6)`` for rate 1/3 (V12 default).
    seed     : RNG seed for the deterministic Gallager construction.
    max_iter : default BP iteration count for ``correct_signs``.

    Attributes
    ----------
    n, k, m  : code length / info bits / parity bits.
    rate     : ``k / n``.
    code     : the underlying :class:`LDPCCode` instance.

    Buffers (registered for ``.to(device)`` portability)
    ----------------------------------------------------
    * ``H_buf``           — **regular** Gallager parity-check matrix
                            ``(m_full, n)`` float32 {0,1}. Each row has
                            exactly ``d_c`` ones. This is ``LDPCCode.H_full``
                            (sparse regular), *not* the row-reduced
                            systematic ``LDPCCode.H`` whose sparsity gets
                            destroyed by Gauss-Jordan. The two matrices
                            describe the **same codebook** (their row spaces
                            are equal), but only ``H_full`` preserves the
                            regular ``(d_v, d_c)`` structure that
                            :meth:`parity_loss` exploits for an
                            ``(m, d_c)`` vectorised gather.
    * ``G_buf``           — generator matrix ``(k, n)`` float32 {0,1}.
    * ``info_cols_buf``   — systematic info-bit column indices ``(k,)`` long.
    * ``per_chk_vars_buf``— ``(m_full, d_c)`` long table: variable nodes per
                            check (used by :meth:`parity_loss` for vectorised
                            soft parity computation).
    """

    def __init__(self, n: int = 510, d_v: int = 4, d_c: int = 6,
                 seed: int = 42, max_iter: int = 30):
        super().__init__()
        self.code = LDPCCode(n=n, d_v=d_v, d_c=d_c, seed=seed,
                             max_iter=max_iter)
        self.n = self.code.n
        self.k = self.code.k
        self.m = self.code.m
        self.d_v = d_v
        self.d_c = d_c
        self.rate = self.k / self.n

        # IMPORTANT: use ``H_full`` (Gallager-regular, sparsity preserved),
        # not ``H`` (RREF-systematic, sparsity destroyed). Both describe the
        # same codebook; ``H_full`` is regular ``(d_v, d_c)``, which is what
        # ``parity_loss`` needs for the ``(m_full, d_c)`` vectorised gather.
        H_full = self.code.H_full                                  # (m_full, n)
        self.m_full = int(H_full.shape[0])

        self.register_buffer(
            "H_buf",
            torch.from_numpy(H_full.astype(np.float32))
        )
        self.register_buffer(
            "G_buf",
            torch.from_numpy(self.code.G.astype(np.float32))
        )
        self.register_buffer(
            "info_cols_buf",
            torch.from_numpy(self.code.info_cols.astype(np.int64))
        )

        # Pre-compute (m_full, d_c) table of variable indices per check row.
        per_chk_vars = np.zeros((self.m_full, d_c), dtype=np.int64)
        for c in range(self.m_full):
            v_idx = np.flatnonzero(H_full[c])
            if len(v_idx) != d_c:
                raise RuntimeError(
                    f"LDPC row {c} has degree {len(v_idx)}, expected "
                    f"d_c={d_c}. Check seed / rate compatibility."
                )
            per_chk_vars[c] = v_idx
        self.register_buffer(
            "per_chk_vars_buf",
            torch.from_numpy(per_chk_vars)
        )

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (f"n={self.n}, k={self.k}, m={self.m}, "
                f"d_v={self.d_v}, d_c={self.d_c}, rate={self.rate:.4f}")

    # ------------------------------------------------------------------
    # Encoding (info bits → codeword) — wraps LDPCCode for nn.Module
    # ------------------------------------------------------------------
    def encode_info_bits(self, info_bits: torch.Tensor) -> torch.Tensor:
        """``info_bits: (B, k) {0,1} -> codeword (B, n) uint8``."""
        if info_bits.shape[-1] != self.k:
            raise ValueError(
                f"info_bits last dim {info_bits.shape[-1]} != k={self.k}"
            )
        return self.code.encode(info_bits)

    def info_bits_from_codeword(self, codeword: torch.Tensor) -> torch.Tensor:
        """``codeword: (B, n) -> info_bits (B, k)`` (systematic projection)."""
        return self.code.info_from_codeword(codeword)

    @torch.no_grad()
    def info_bits_from_signs(self, z: torch.Tensor) -> torch.Tensor:
        """Extract systematic info bits from ``sign(z)`` *without* BP.

        Useful for measuring "raw" info-BER (before BP correction).
        """
        hard_bits = (z < 0).to(torch.uint8)
        return hard_bits.index_select(dim=-1, index=self.info_cols_buf)

    # ------------------------------------------------------------------
    # Soft parity loss (training-time, end-to-end differentiable via STE)
    # ------------------------------------------------------------------
    def parity_loss(self, z: torch.Tensor, beta: float = 1.0,
                    reduction: str = "mean") -> torch.Tensor:
        """Soft codeword-projection loss (V12 §6.2).

        For each parity-check row j of H (with d_c variable neighbours):

            parity_j(b) = (1 − ∏_{i ∈ chk_j} (1 − 2 b_i)) / 2     [d_c even]
                        = (1 + ∏_{i ∈ chk_j} (1 − 2 b_i)) / 2     [d_c odd]

        We use ``t_i = tanh(β z_i / 2) ≈ 1 − 2 σ(β z_i) ∈ (−1, +1)`` (V9 sign
        convention: ``b_i = 1 ↔ z_i < 0 ↔ t_i < 0``), then:

            parity_j = (1 − sign_corr · ∏ t_i) / 2

        Zero when every check is satisfied (``sign(z)`` is a valid codeword);
        positive otherwise; bounded in [0, 1].

        Parameters
        ----------
        z         : ``(B, n)`` real-valued latent (encoder output).
        beta      : temperature for the soft binarisation. Higher β ⇒
                    sharper indicator. Anneal during training (V12 §10.1).
        reduction : 'mean' (scalar), 'sum' (scalar), 'none' (B, m).

        Returns
        -------
        Tensor : reduced loss.
        """
        if z.shape[-1] != self.n:
            raise ValueError(
                f"latent dim {z.shape[-1]} != LDPC n={self.n}"
            )
        # Soft (±1) indicator. tanh(0) = 0 → parity = 0.5 (mid-saturation),
        # which is the desired "no information" baseline at init.
        t = torch.tanh(0.5 * beta * z)                          # (B, n)
        # Gather t over each check's d_c variable indices in one shot.
        idx = self.per_chk_vars_buf                              # (m, d_c)
        t_chk = t[:, idx]                                        # (B, m, d_c)
        prod_chk = t_chk.prod(dim=-1)                            # (B, m)
        # d_c-parity formula. With our convention (1 − 2 b = +t when b = 0 ?):
        #   b_i = 1 iff z_i < 0 iff t_i < 0 → (1 − 2 b_i) = +t_i / |t_i|.
        #   For exact (±1) inputs, prod_chk = ∏ (1 − 2 b_i) = +1 iff XOR_i b_i = 0
        # (even # of 1s in the row). So parity satisfied ⇔ prod_chk = +1, and
        # parity_j = (1 − prod_chk) / 2 is the loss. (This formula is the same
        # for both d_c-even and d_c-odd because b ∈ {0,1} XOR semantics live
        # in {±1} multiplicatively without parity-bit adjustment.)
        parity = 0.5 * (1.0 - prod_chk)                          # (B, m) in [0,1]
        if reduction == "mean":
            return parity.mean()
        if reduction == "sum":
            return parity.sum()
        if reduction == "none":
            return parity
        raise ValueError(f"unknown reduction='{reduction}'")

    # ------------------------------------------------------------------
    # RX-side sign correction (BP-based)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_sign_llr(self, z_hat: torch.Tensor,
                         sigma2: torch.Tensor) -> torch.Tensor:
        """Convert real RX latent to per-bit channel LLR for BP.

        LLR convention (matches ``LDPCCode.decode_llr``):
            ``LLR > 0  ⇔  P(bit=0) > P(bit=1)``.
        With ``bit = (z < 0)`` and BPSK-like amplitude near 1:
            ``LLR_i ≈ 2 · z_hat_i / σ²_eff_i``.

        Parameters
        ----------
        z_hat  : ``(B, n)`` real latent.
        sigma2 : effective per-dim noise variance. Accepted shapes:
                 scalar, ``(B,)``, ``(B, n)``. Auto-broadcast.

        Returns
        -------
        LLR ``(B, n)`` float on the same device/dtype as ``z_hat``.
        """
        if z_hat.shape[-1] != self.n:
            raise ValueError(
                f"z_hat last dim {z_hat.shape[-1]} != LDPC n={self.n}"
            )
        if not isinstance(sigma2, torch.Tensor):
            sigma2 = torch.as_tensor(sigma2, dtype=z_hat.dtype,
                                     device=z_hat.device)
        sigma2 = sigma2.to(dtype=z_hat.dtype, device=z_hat.device)
        if sigma2.dim() == 0:
            sigma2 = sigma2.view(1, 1).expand_as(z_hat)
        elif sigma2.dim() == 1:
            sigma2 = sigma2.view(-1, 1).expand_as(z_hat)
        eps = 1e-8
        return 2.0 * z_hat / (sigma2 + eps)

    @torch.no_grad()
    def correct_signs(self, z_hat: torch.Tensor, sigma2: torch.Tensor,
                      soft: bool = True,
                      max_iter: Optional[int] = None,
                      return_info: bool = False):
        """BP-decode ``sign(z_hat)`` and produce a magnitude-preserving latent.

        Steps (V12 §7.2-§7.3):
            1. ``LLR = 2·z_hat / σ²``                                       — §7.1
            2. ``(ĉ, llr_total) = LDPC.BP(LLR, max_iter, return_marginals)``
            3. soft:   ``sign_clean = tanh(llr_total / 2) ∈ (−1, +1)``     — §7.3
               hard:   ``sign_clean = 2 ĉ − 1 ∈ {−1, +1}``
            4. ``z_clean[i] = sign_clean[i] · |z_hat[i]|``                  — §7.2

        Parameters
        ----------
        z_hat   : ``(B, n)`` real RX latent.
        sigma2  : per-dim effective noise variance (see :meth:`extract_sign_llr`).
        soft    : if True, use soft sign (default); else hard binary correction.
        max_iter: BP iteration cap. Defaults to ``self.code.max_iter``.
        return_info : if True, also returns a dict with
                      ``{'codeword': ĉ, 'llr_total': llr_total,
                        'info_bits': ĉ_info}``.

        Returns
        -------
        z_clean : ``(B, n)`` real-valued, same dtype/device as z_hat.
        (optionally) info dict as described above.
        """
        if z_hat.shape[-1] != self.n:
            raise ValueError(
                f"z_hat last dim {z_hat.shape[-1]} != LDPC n={self.n}"
            )
        llr = self.extract_sign_llr(z_hat, sigma2)
        # NB: ``LDPCCode.decode_llr(..., return_marginals=True)`` returns
        # ``(info_hat (B,k), llr_total (B,n))``. We derive the full ``(B,n)``
        # codeword from ``llr_total`` directly (sign-of-marginal hard
        # decision), since we want bit/sign correction on the *whole* latent,
        # not just the systematic columns.
        _info_hat, llr_total = self.code.decode_llr(
            llr, max_iter=max_iter, early_stop=True,
            return_marginals=True
        )
        codeword = (llr_total < 0).to(torch.uint8)              # (B, n)
        if soft:
            # LDPC convention: LLR > 0 favours bit = 0 (z > 0).
            # tanh(llr/2) > 0 ⇒ sign +1 (z>0 estimate). ✓
            sign_clean = torch.tanh(0.5 * llr_total).to(z_hat.dtype)
        else:
            # codeword: 1 ↔ bit=1 ↔ z<0; turn into ±1 with bit=0 → +1.
            sign_clean = 1.0 - 2.0 * codeword.to(z_hat.dtype)
        z_clean = sign_clean * z_hat.abs()

        if return_info:
            info_bits = self.info_bits_from_codeword(codeword)
            return z_clean, {
                "codeword": codeword,
                "llr_total": llr_total,
                "info_bits": info_bits,
            }
        return z_clean

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    @torch.no_grad()
    def codebook_violation(self, z: torch.Tensor) -> torch.Tensor:
        """Fraction of parity checks that ``sign(z)`` violates.

        ``(B,)`` float in [0, 1]. ``0`` means ``sign(z)`` is a valid codeword.
        """
        hard_bits = (z < 0).to(torch.long)                       # (B, n)
        idx = self.per_chk_vars_buf                              # (m, d_c)
        b_chk = hard_bits[:, idx]                                # (B, m, d_c)
        synd = b_chk.sum(dim=-1) % 2                             # (B, m)
        return synd.to(torch.float32).mean(dim=-1)               # (B,)

    @torch.no_grad()
    def signs_to_codeword(self, z: torch.Tensor) -> torch.Tensor:
        """Convert ``sign(z) → codeword (B, n) uint8`` (no BP)."""
        return (z < 0).to(torch.uint8)


__all__ = ["LDPCOuter"]
