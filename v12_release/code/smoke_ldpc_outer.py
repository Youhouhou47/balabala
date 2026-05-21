"""Smoke / unit tests for ``lsma.ldpc_outer.LDPCOuter`` (V12 module).

Run::

    python smoke_ldpc_outer.py

Exits 0 on all-pass, 1 on first failure. Prints one PASS/FAIL line per check
plus a final summary. No pytest dependency (matches workspace convention).

Spec targets (from ``runs/v9_release/V12_LDPC_DESIGN.md``):
  * (n, d_v, d_c) = (510, 4, 6)  -- regular Gallager, but rank-deficient by
    3 rows under seed=42 so actual (k, m) = (173, 337), rate = 0.339.
  * encode then noiseless decode  -> 100%% codeword recovery
  * AWGN single-user sigma2=0.4   -> info-BER << uncoded BER
  * parity_loss(codeword latent)  -> 0  (at large beta)
  * parity_loss(random latent)    -> 0.5
  * parity_loss monotone w.r.t. hamming distance from codeword
  * correct_signs(hard) preserves |z| exactly
  * codebook_violation(codeword)  = 0; (random) ~ 0.5

ASCII-only output for Windows GBK consoles.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
from typing import Callable

import numpy as np
import torch

from lsma.ldpc_outer import LDPCOuter

# Force UTF-8 on Windows when supported; harmless on Linux/macOS.
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass


# =============================================================================
# Test infra
# =============================================================================

PASS = "[PASS]"
FAIL = "[FAIL]"
_results: list[tuple[str, bool, str]] = []


def _check(name: str, cond: bool, detail: str = "") -> bool:
    tag = PASS if cond else FAIL
    print(f"{tag} {name}" + (f"  ({detail})" if detail else ""))
    _results.append((name, cond, detail))
    return cond


def _run(name: str, fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        _check(f"{name} — exception", False, repr(e))


# =============================================================================
# Test 1 — Construction + shape + rate sanity
# =============================================================================

def test_shape_rate() -> None:
    print("\n-- T1: shape & rate sanity --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    # Gallager (4,6) on n=510 is rank-deficient by 3 rows under seed=42.
    # Theoretical m_full = n*d_v/d_c = 340; actual systematic m = 337,
    # so k = n - m = 173 (not the textbook 170). Rate ~ 0.339 ~ 1/3.
    EXPECTED_K = 173
    EXPECTED_M = 337
    EXPECTED_MFULL = 340
    _check("n == 510", code.n == 510)
    _check(f"k == {EXPECTED_K} (rank-deficient)",
           code.k == EXPECTED_K, f"got k={code.k}")
    _check(f"m == {EXPECTED_M}",
           code.m == EXPECTED_M, f"got m={code.m}")
    _check(f"m_full == {EXPECTED_MFULL}",
           code.m_full == EXPECTED_MFULL, f"got m_full={code.m_full}")
    _check("rate ~= 1/3 (within 1%%)",
           abs(code.rate - 1/3) < 0.01,
           f"rate={code.rate:.6f}")
    _check(f"H_buf shape ({EXPECTED_MFULL}, 510)",
           tuple(code.H_buf.shape) == (EXPECTED_MFULL, 510),
           f"got {tuple(code.H_buf.shape)}")
    _check(f"G_buf shape ({EXPECTED_K}, 510)",
           tuple(code.G_buf.shape) == (EXPECTED_K, 510),
           f"got {tuple(code.G_buf.shape)}")
    _check(f"info_cols shape ({EXPECTED_K},)",
           tuple(code.info_cols_buf.shape) == (EXPECTED_K,),
           f"got {tuple(code.info_cols_buf.shape)}")
    _check(f"per_chk_vars shape ({EXPECTED_MFULL}, 6)",
           tuple(code.per_chk_vars_buf.shape) == (EXPECTED_MFULL, 6),
           f"got {tuple(code.per_chk_vars_buf.shape)}")
    _check("per_chk_vars in [0, n)",
           (code.per_chk_vars_buf >= 0).all().item()
           and (code.per_chk_vars_buf < code.n).all().item())


# =============================================================================
# Test 2 — G H^T = 0 over GF(2) (systematic code legality)
# =============================================================================

def test_gh_orthogonality() -> None:
    print("\n-- T2: G H^T = 0 (mod 2) --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    G = code.G_buf.to(torch.long)            # (k, n)
    H = code.H_buf.to(torch.long)            # (m, n)
    prod = (G @ H.T) % 2
    _check("G H^T mod 2 == 0", prod.sum().item() == 0,
           f"nonzero entries: {prod.sum().item()}")
    # Variable-node degree all == d_v
    var_deg = (H.sum(dim=0))                 # (n,)
    chk_deg = (H.sum(dim=1))                 # (m,)
    _check("all var_deg == d_v=4",
           (var_deg == 4).all().item(),
           f"unique deg: {var_deg.unique().tolist()}")
    _check("all chk_deg == d_c=6",
           (chk_deg == 6).all().item(),
           f"unique deg: {chk_deg.unique().tolist()}")


# =============================================================================
# Test 3 — Noiseless encode → decode round-trip
# =============================================================================

def test_noiseless_roundtrip() -> None:
    print("\n-- T3: noiseless encode / decode round-trip --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    B = 16
    torch.manual_seed(0)
    info_bits = torch.randint(0, 2, (B, code.k), dtype=torch.long)
    codeword = code.encode_info_bits(info_bits)              # (B, n) uint8
    # Re-extract info from codeword → should equal input.
    info_back = code.info_bits_from_codeword(codeword)
    _check("info round-trip via codeword",
           (info_back.long() == info_bits).all().item())
    # Verify codeword satisfies all parity checks.
    H = code.H_buf                                            # (m, n)
    synd = (codeword.float() @ H.T) % 2                       # (B, m)
    _check("all codewords pass parity",
           synd.sum().item() == 0,
           f"failed checks: {int(synd.sum().item())}")


# =============================================================================
# Test 4 — AWGN single-user BER lift (LDPC vs uncoded)
# =============================================================================

def test_awgn_ber_lift() -> None:
    print("\n-- T4: LDPC info-BER < uncoded BER on AWGN --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42, max_iter=50)
    torch.manual_seed(1)
    B = 256

    def _run_snr(sigma2: float) -> tuple[float, float]:
        info = torch.randint(0, 2, (B, code.k), dtype=torch.long)
        c = code.encode_info_bits(info)                          # (B, n)
        x = 1.0 - 2.0 * c.float()                                # BPSK +/-1
        y = x + torch.randn_like(x) * math.sqrt(sigma2)
        # Uncoded info-BER on info_cols only.
        uncoded_info_bits = (y < 0).to(torch.long).index_select(
            dim=-1, index=code.info_cols_buf)
        uncoded_ber = (uncoded_info_bits != info).float().mean().item()
        # LDPC-corrected info-BER.
        _, info_dict = code.correct_signs(
            y, torch.tensor(sigma2), soft=False, return_info=True)
        coded_ber = (info_dict["info_bits"].long() != info).float().mean().item()
        return uncoded_ber, coded_ber

    # (a) Moderate SNR: BP should at least reduce BER substantially.
    u_mod, c_mod = _run_snr(0.4)
    print(f"      sigma2=0.40  uncoded={u_mod:.4f}  LDPC={c_mod:.4f}")
    _check("LDPC BER < uncoded BER @ sigma2=0.4",
           c_mod < u_mod, f"uncoded {u_mod:.4f} vs LDPC {c_mod:.4f}")
    _check("LDPC BER < 0.8 * uncoded BER @ sigma2=0.4 (Gallager penalty)",
           c_mod < 0.8 * u_mod,
           f"LDPC {c_mod:.4f} >= 0.8 * uncoded {u_mod:.4f}")

    # (b) High SNR: BP should drive BER toward zero (waterfall regime).
    u_hi, c_hi = _run_snr(0.15)        # Es/N0 ~ 5.2 dB, Eb/N0 ~ 10 dB
    print(f"      sigma2=0.15  uncoded={u_hi:.4f}  LDPC={c_hi:.4f}")
    _check("LDPC BER < 1e-3 @ sigma2=0.15",
           c_hi < 1e-3, f"got {c_hi:.4e}")


# =============================================================================
# Test 5 — parity_loss(codeword latent) ≈ 0
# =============================================================================

def test_parity_loss_codeword() -> None:
    print("\n-- T5: parity_loss on codeword latent ≈ 0 --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    torch.manual_seed(2)
    B = 8
    info = torch.randint(0, 2, (B, code.k), dtype=torch.long)
    c = code.encode_info_bits(info).float()                    # (B, n)
    # Construct BPSK-like latent z = +1 for bit=0, -1 for bit=1 (V9 convention).
    z = 1.0 - 2.0 * c
    # At beta=30, tanh(15) is numerically 1.0 -> parity must be 0.
    L = code.parity_loss(z, beta=30.0).item()
    _check("parity_loss(BPSK codeword, beta=30) < 1e-6",
           L < 1e-6, f"got {L:.6e}")
    # With beta=10, tanh(5)=0.9999... so prod^6 = 0.9994 -> parity ~ 3e-4.
    L_b10 = code.parity_loss(z, beta=10.0).item()
    _check("parity_loss(BPSK codeword, beta=10) < 1e-3",
           L_b10 < 1e-3, f"got {L_b10:.6e}")
    # codebook_violation must be exactly 0 (hard sign check).
    cv = code.codebook_violation(z).mean().item()
    _check("codebook_violation(codeword) == 0", cv == 0.0,
           f"got {cv:.4e}")


# =============================================================================
# Test 6 — parity_loss(random signs) ≈ 0.5
# =============================================================================

def test_parity_loss_random() -> None:
    print("\n-- T6: parity_loss on random signs ≈ 0.5 --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    torch.manual_seed(3)
    B = 32
    # Random ±1 signs (each check sees ~50% chance of holding).
    z = torch.sign(torch.randn(B, code.n))
    L = code.parity_loss(z, beta=10.0).item()
    _check("parity_loss(random sign, beta=10) in [0.4, 0.6]",
           0.4 < L < 0.6, f"got {L:.4f}")
    cv = code.codebook_violation(z).mean().item()
    _check("codebook_violation(random) in [0.4, 0.6]",
           0.4 < cv < 0.6, f"got {cv:.4f}")


# =============================================================================
# Test 7 — parity_loss monotone w.r.t. hamming distance from codeword
# =============================================================================

def test_parity_loss_monotone() -> None:
    print("\n-- T7: parity_loss grows with hamming distance --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    torch.manual_seed(4)
    info = torch.randint(0, 2, (1, code.k), dtype=torch.long)
    c = code.encode_info_bits(info).float()                    # (1, n)
    z0 = 1.0 - 2.0 * c                                          # codeword latent
    L_prev = 0.0
    increasing = True
    table = []
    for n_flip in [0, 1, 5, 20, 50, 100, 200]:
        z = z0.clone()
        if n_flip > 0:
            idx = torch.randperm(code.n)[:n_flip]
            z[0, idx] *= -1
        L = code.parity_loss(z, beta=30.0).item()
        cv = code.codebook_violation(z).item()
        table.append((n_flip, L, cv))
        if n_flip > 0 and L < L_prev - 1e-6:
            increasing = False
        L_prev = L
    for n_flip, L, cv in table:
        print(f"      n_flip={n_flip:4d}  parity_loss={L:.6f}  violation={cv:.6f}")
    _check("parity_loss monotone non-decreasing", increasing)
    _check("parity_loss(0 flip) ~= 0 (beta=30)", table[0][1] < 1e-5,
           f"got {table[0][1]:.6e}")
    _check("parity_loss(200 flip) > parity_loss(0 flip)",
           table[-1][1] > table[0][1] + 0.01)


# =============================================================================
# Test 8 — correct_signs preserves magnitude exactly
# =============================================================================

def test_correct_signs_preserves_magnitude() -> None:
    print("\n-- T8: correct_signs preserves |z| --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    torch.manual_seed(5)
    B = 16
    z_hat = torch.randn(B, code.n) * 1.5                       # arbitrary magnitudes
    sigma2 = torch.tensor(0.5)
    z_clean_soft = code.correct_signs(z_hat, sigma2, soft=True)
    z_clean_hard = code.correct_signs(z_hat, sigma2, soft=False)
    diff_hard = (z_clean_hard.abs() - z_hat.abs()).abs().max().item()
    diff_soft_max = (z_clean_soft.abs() - z_hat.abs()).max().item()
    _check("hard correction |z_clean| == |z_hat|", diff_hard < 1e-5,
           f"max diff = {diff_hard:.2e}")
    # Soft correction shrinks magnitudes by |tanh(LLR/2)| <= 1.
    _check("soft correction |z_clean| <= |z_hat|",
           diff_soft_max < 1e-5, f"max excess = {diff_soft_max:.2e}")


# =============================================================================
# Test 9 — extract_sign_llr sanity & sign convention
# =============================================================================

def test_llr_sign_convention() -> None:
    print("\n-- T9: extract_sign_llr sign convention --")
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    z_hat = torch.tensor([[1.0, -1.0, 0.5, -0.5] + [0.0] * (510 - 4)])
    llr = code.extract_sign_llr(z_hat, torch.tensor(1.0))
    # LLR_i = 2 z_i / σ². With σ²=1 → llr = 2 z.
    expected = 2.0 * z_hat
    diff = (llr - expected).abs().max().item()
    _check("LLR == 2 z / sigma2", diff < 1e-5, f"max diff = {diff:.2e}")
    _check("LLR > 0 when z > 0 (bit=0 favoured)",
           (llr[0, 0] > 0).item() and (llr[0, 2] > 0).item())
    _check("LLR < 0 when z < 0 (bit=1 favoured)",
           (llr[0, 1] < 0).item() and (llr[0, 3] < 0).item())


# =============================================================================
# Test 10 — buffer device migration (CPU → CUDA optional)
# =============================================================================

def test_device_migration() -> None:
    print("\n-- T10: buffer device migration --")
    if not torch.cuda.is_available():
        print("      (skipped: no CUDA)")
        return
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42).cuda()
    z = torch.randn(4, 510, device="cuda")
    L = code.parity_loss(z, beta=1.0)
    _check("parity_loss runs on CUDA", L.device.type == "cuda")
    sigma2 = torch.tensor(0.5, device="cuda")
    z_clean = code.correct_signs(z, sigma2, soft=True)
    _check("correct_signs runs on CUDA",
           z_clean.device.type == "cuda" and z_clean.shape == (4, 510))


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    t0 = time.time()
    print("=" * 70)
    print("LDPCOuter smoke tests  (target: V12 = V9 + 1/3-rate LDPC outer)")
    print("=" * 70)

    _run("T1 shape & rate", test_shape_rate)
    _run("T2 G H^T = 0", test_gh_orthogonality)
    _run("T3 round-trip", test_noiseless_roundtrip)
    _run("T4 AWGN BER lift", test_awgn_ber_lift)
    _run("T5 parity_loss(codeword)", test_parity_loss_codeword)
    _run("T6 parity_loss(random)", test_parity_loss_random)
    _run("T7 parity_loss monotone", test_parity_loss_monotone)
    _run("T8 magnitude preservation", test_correct_signs_preserves_magnitude)
    _run("T9 LLR sign convention", test_llr_sign_convention)
    _run("T10 CUDA migration", test_device_migration)

    print("\n" + "=" * 70)
    n_pass = sum(1 for _, ok, _ in _results if ok)
    n_fail = sum(1 for _, ok, _ in _results if not ok)
    elapsed = time.time() - t0
    print(f"Summary: {n_pass} PASS, {n_fail} FAIL   ({elapsed:.1f}s)")
    if n_fail:
        print("\nFailed checks:")
        for name, ok, detail in _results:
            if not ok:
                print(f"  {FAIL} {name}  {detail}")
    print("=" * 70)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
