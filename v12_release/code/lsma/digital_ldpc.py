"""Regular (d_v, d_c) LDPC code with sum-product belief-propagation decoder.

Used by the digital baseline (``lsma.digital_baseline``) as Tier-3 FEC. We
hand-roll the code so the comparison is reproducible without external deps.

Construction
------------
Gallager-style regular construction: each variable node has degree d_v, each
check node has degree d_c. We build the parity-check matrix ``H`` by stacking
``d_v`` row-blocks, each a column-permutation of an identity-like block whose
columns are partitioned into groups of d_c with one '1' per group. With a
deterministic seed this gives a reproducible code that is *not* state-of-the-
art (no PEG, no QC structure) but is strong enough as a paper-grade baseline.

Encoding
--------
We compute a systematic generator from ``H = [P | I_m]`` via GF(2) Gauss-Jordan.
If ``H`` is rank-deficient we drop redundant rows and update ``k = n - rank(H)``;
the public ``self.k`` reflects the actual info dimension.

Decoding
--------
Sum-product BP in the log domain using the boxplus operator. Messages are
stored on edges (a flat (B, E) tensor) with scatter/gather between edges and
variable/check nodes. Each iteration touches every edge twice.

All ops are batched on the same device as the input LLR tensor. No host loops
except the LDPC graph construction (done once at init).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


# =============================================================================
# GF(2) helpers
# =============================================================================

def _gf2_rref(A: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Row-reduced echelon form over GF(2) with column pivoting.

    Returns the reduced matrix and the list of pivot column indices in row order.
    A is modified-in-place (caller may copy).
    """
    A = A.copy().astype(np.uint8) & 1
    m, n = A.shape
    pivots: list[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        # find a row at >= r with a 1 in column c
        rows_with_one = np.flatnonzero(A[r:, c]) + r
        if len(rows_with_one) == 0:
            continue
        # swap into position r
        sw = rows_with_one[0]
        if sw != r:
            A[[r, sw]] = A[[sw, r]]
        # eliminate all other rows
        for i in range(m):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    return A, pivots


# =============================================================================
# LDPC code
# =============================================================================

@dataclass
class LDPCCode:
    """Regular ``(d_v, d_c)`` LDPC code with systematic encoder + SPA decoder.

    Parameters
    ----------
    n        : code length (number of variable nodes).
    d_v      : variable-node degree.
    d_c      : check-node degree. (rate r ≈ 1 - d_v / d_c).
    seed     : RNG seed for the deterministic Gallager construction.
    max_iter : default number of BP iterations (decoder also accepts override).

    Attributes
    ----------
    k     : info-bit count derived after GF(2) row reduction (<= n - n*d_v/d_c).
    m     : number of (independent) parity-check rows used = n - k.
    rate  : k / n
    """

    n: int
    d_v: int = 3
    d_c: int = 6
    seed: int = 42
    max_iter: int = 30

    def __post_init__(self) -> None:
        if (self.n * self.d_v) % self.d_c != 0:
            raise ValueError(f"n*d_v ({self.n*self.d_v}) must be divisible by d_c ({self.d_c})")
        self._build_H()
        self._build_systematic_G()
        self._build_edge_indices()

    # ---------------- construction ----------------

    def _build_H(self) -> None:
        """Gallager-style regular LDPC parity-check matrix.

        Builds ``d_v`` row blocks, each ``m1 = n / d_c`` rows. Within each block,
        columns are partitioned into ``m1`` groups of ``d_c`` columns and the
        block is the indicator of these groups. We then column-permute blocks
        2..d_v with a deterministic RNG.
        """
        n, dv, dc = self.n, self.d_v, self.d_c
        m1 = n // dc
        # base block: m1 rows, n cols; row i has ones in columns [i*dc : (i+1)*dc]
        block0 = np.zeros((m1, n), dtype=np.uint8)
        for i in range(m1):
            block0[i, i * dc : (i + 1) * dc] = 1

        rng = np.random.default_rng(self.seed)
        blocks = [block0]
        for _ in range(dv - 1):
            perm = rng.permutation(n)
            blocks.append(block0[:, perm])
        H = np.vstack(blocks).astype(np.uint8)
        self.H_full = H  # (dv*m1, n)

    def _build_systematic_G(self) -> None:
        """Reduce ``H`` to systematic form to derive a generator matrix.

        After RREF we get ``H' = [A | I_m']`` (after column permutation pi). The
        systematic G is then ``G' = [I_k | A^T]`` over the same column ordering;
        we record the inverse permutation so encode/decode operate on natural
        column indices.
        """
        H = self.H_full
        m_full, n = H.shape

        # 1. RREF with column pivoting -> rank = number of pivots = m'.
        Hr, pivots = _gf2_rref(H)
        m = len(pivots)
        k = n - m
        # 2. Reorder columns so pivot columns come last (parity part).
        non_pivots = [c for c in range(n) if c not in pivots]
        col_order = non_pivots + pivots                  # length n
        # Permutation: new_col[i] = old_col[col_order[i]]
        # We want H'[:, j] for j in [0..k-1] = non-pivot cols; [k..n-1] = pivot cols.
        pi = np.array(col_order, dtype=np.int64)         # forward permutation
        inv_pi = np.argsort(pi)                          # inverse permutation
        # Trim to the first m rows (rank).
        Hr_used = Hr[:m]
        Hp = Hr_used[:, pi]                              # (m, n) reordered
        # Now Hp = [A | I_m], A is (m, k).
        A = Hp[:, :k]
        if not np.array_equal(Hp[:, k:], np.eye(m, dtype=np.uint8)):
            # Should always hold after RREF + pivot reorder; sanity check.
            raise RuntimeError("LDPC systematic form failed: parity block != I")

        # Systematic G' (over reordered cols) = [I_k | A^T] -> shape (k, n).
        G_p = np.zeros((k, n), dtype=np.uint8)
        G_p[:, :k] = np.eye(k, dtype=np.uint8)
        G_p[:, k:] = A.T
        # Map back to natural column ordering: G_nat[:, j] = G_p[:, inv_pi_inv[j]]
        # Specifically G_nat[i, j] = G_p[i, inv_pi[j]] (since col_order = pi,
        # natural j corresponds to G_p column inv_pi[j]).
        G_nat = G_p[:, inv_pi]
        H_nat = Hr_used                                   # already in natural order
        # Verify G H^T = 0 over GF(2).
        prod = (G_nat @ H_nat.T) & 1
        if prod.any():
            raise RuntimeError("LDPC systematic G check failed: G H^T != 0")

        self.k = int(k)
        self.m = int(m)
        self.G = G_nat                                    # (k, n)
        self.H = H_nat                                    # (m, n)
        # Information-bit columns in natural order = the first k entries of pi.
        self.info_cols = np.array(pi[:k], dtype=np.int64)

    def _build_edge_indices(self) -> None:
        """Build (var_idx, chk_idx) flat edge arrays for batched BP.

        We index edges in row-major order of H (i.e. iterate check rows, then
        the d_c variables in each row). Variable->check ordering is derived as
        the same edges grouped by column. For each edge we also store its
        position within the variable-node and check-node neighbour lists, so
        the BP update can compute "extrinsic" sums in O(E) using two scatter
        operations.
        """
        H = self.H
        m, n = H.shape
        # Edge list (var, chk) sorted by check then variable.
        edges_vc = []
        for c in range(m):
            for v in np.flatnonzero(H[c]):
                edges_vc.append((int(v), c))
        E = len(edges_vc)
        var_idx = np.array([e[0] for e in edges_vc], dtype=np.int64)
        chk_idx = np.array([e[1] for e in edges_vc], dtype=np.int64)
        self.E = E
        self.var_idx = torch.from_numpy(var_idx)        # (E,)
        self.chk_idx = torch.from_numpy(chk_idx)        # (E,)
        # Variable-node degree counts (should all equal d_v for a regular code).
        self.var_deg = torch.bincount(self.var_idx, minlength=n)
        self.chk_deg = torch.bincount(self.chk_idx, minlength=m)

    # ---------------- encode ----------------

    def encode(self, info_bits: torch.Tensor) -> torch.Tensor:
        """info_bits: (B, k) in {0,1} uint8/long -> codeword (B, n) uint8.

        Matmul is in float32 to support CUDA (long @ long isn't kernel-backed),
        then projected back to GF(2) via parity (``% 2``).
        """
        info_f = info_bits.to(torch.float32)
        if not hasattr(self, "_G_buf") or self._G_buf.device != info_f.device:
            self._G_buf = torch.from_numpy(self.G).to(
                dtype=torch.float32, device=info_f.device
            )
        # row-vector @ matrix in float, then GF(2) projection.
        c_real = info_f @ self._G_buf
        c = (c_real.long() & 1).to(torch.uint8)
        return c

    def info_from_codeword(self, codeword: torch.Tensor) -> torch.Tensor:
        """Extract systematic info bits from a (B, n) codeword."""
        info_cols = torch.from_numpy(self.info_cols).to(codeword.device)
        return codeword.index_select(dim=-1, index=info_cols)

    # ---------------- BP decode ----------------

    @torch.no_grad()
    def decode_llr(self, llr_ch: torch.Tensor, max_iter: Optional[int] = None,
                   early_stop: bool = True,
                   return_marginals: bool = False):
        """Sum-product BP decoder.

        Args:
            llr_ch:           (B, n) channel LLRs. Convention: LLR > 0 favours bit = 0.
            max_iter:         BP iterations (defaults to ``self.max_iter``).
            early_stop:       if True, stop when all parity checks are satisfied.
            return_marginals: if True, also return ``total_v`` (B, n) — the
                              codeword-bit a-posteriori LLRs after BP. Used
                              by turbo equalization / soft-SIC to feed back
                              FEC-aided soft symbols.

        Returns:
            ``info_hat`` (B, k) decoded info bits in {0, 1} uint8 (systematic),
            optionally with ``llr_total`` (B, n) full codeword APP LLRs.
        """
        if max_iter is None:
            max_iter = self.max_iter
        device = llr_ch.device
        dtype = llr_ch.dtype
        B, n = llr_ch.shape
        assert n == self.n
        E = self.E
        var_idx = self.var_idx.to(device)
        chk_idx = self.chk_idx.to(device)

        # Edge messages variable->check (initialized with channel LLR per variable).
        # Each edge starts holding the channel LLR of its variable (extrinsic
        # convention: at iter 0 the var-to-check msg == channel LLR).
        msg_vc = llr_ch[:, var_idx].clone()              # (B, E)

        # For boxplus over a check node's incoming variable-to-check msgs we use
        # the tanh form:  L_c->v = 2 * atanh( prod( tanh(L_v'->c / 2) ) ).
        # We compute the *full* product over all edges of a check, then divide
        # out the self-edge contribution per edge (with a small clip to avoid
        # tanh saturation to ±1).
        EPS = 1e-7

        # For variable update: sum of channel LLR + all incoming check-to-var
        # msgs except the one going back on the self edge.
        # Implementation: total_v = ch_llr_v + sum_{edges of v} L_c->v
        #                 L_v->c  = total_v - L_c->v (extrinsic).

        # Hard decision at end uses the marginal (total_v with all msgs).
        codeword_hat = torch.zeros(B, n, dtype=torch.uint8, device=device)
        # Initialize APP marginals with channel LLRs so the function is
        # well-defined when ``max_iter == 0`` (degenerate but legal).
        total_v = llr_ch.clone()

        # If the channel itself already decodes (e.g. very high SNR), we still
        # want to run at least one iteration so the returned bits respect H.
        for it in range(max_iter):
            # ---- check-to-variable update via boxplus product/divide ----
            t = torch.tanh(0.5 * msg_vc).clamp(min=-1.0 + EPS, max=1.0 - EPS)
            # logT_v = log(|t_v|) per edge; sign_v per edge.
            sign = torch.where(t >= 0, torch.ones_like(t), -torch.ones_like(t))
            log_abs = torch.log(t.abs().clamp(min=EPS))
            # Aggregate by check node (sum logs, prod signs).
            sum_log_per_chk = torch.zeros(B, self.m, device=device, dtype=dtype)
            sum_log_per_chk.scatter_add_(1, chk_idx.unsqueeze(0).expand(B, -1), log_abs)
            # Use signed log trick for product of signs: count negatives mod 2.
            neg_mask = (sign < 0).to(dtype)
            neg_count_per_chk = torch.zeros(B, self.m, device=device, dtype=dtype)
            neg_count_per_chk.scatter_add_(1, chk_idx.unsqueeze(0).expand(B, -1), neg_mask)
            # Extrinsic: divide out self -> subtract this edge's log_abs and
            # XOR-out this edge's sign.
            log_excl = sum_log_per_chk[:, chk_idx] - log_abs   # (B, E)
            neg_excl = neg_count_per_chk[:, chk_idx] - neg_mask
            sign_excl = torch.where(((neg_excl.long() & 1) == 0),
                                    torch.ones_like(log_excl),
                                    -torch.ones_like(log_excl))
            t_excl = sign_excl * torch.exp(log_excl).clamp(max=1.0 - EPS)
            msg_cv = 2.0 * torch.atanh(t_excl.clamp(min=-1.0 + EPS, max=1.0 - EPS))

            # ---- variable-to-check update ----
            sum_cv_per_var = torch.zeros(B, n, device=device, dtype=dtype)
            sum_cv_per_var.scatter_add_(1, var_idx.unsqueeze(0).expand(B, -1), msg_cv)
            total_v = llr_ch + sum_cv_per_var                # marginals
            # Extrinsic var->check = total - msg_cv on this edge.
            msg_vc = total_v[:, var_idx] - msg_cv

            # Hard decision and parity check.
            codeword_hat = (total_v < 0).to(torch.uint8)
            if early_stop:
                # syndrome = H * c^T mod 2; compute via scatter-add on long.
                synd = torch.zeros(B, self.m, dtype=torch.long, device=device)
                v_at_edges = codeword_hat[:, var_idx].long()
                synd.scatter_add_(1, chk_idx.unsqueeze(0).expand(B, -1),
                                  v_at_edges)
                synd = synd & 1
                if not synd.any():
                    break

        info_hat = self.info_from_codeword(codeword_hat)
        if return_marginals:
            return info_hat, total_v
        return info_hat
