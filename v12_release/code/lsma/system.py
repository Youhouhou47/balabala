"""End-to-end LSMA / Semantic-NOMA system.

Pipeline (training & inference identical):

    f_u  --[Sem-Encoder Eθ]-->  z_u
    z_u  --[π_u interleaver]-->  z̃_u
    z̃_u --[real->complex]-->  x_u  (per-user power = 1)
    y    = h_1·x_1 + h_2·x_2 + n   (Rayleigh + AWGN, perfect CSI)
    r_u  = MMSE-IRC(y, h_1, h_2; σ²)        # ideal equalization
    r_u  --[complex->real]-->  z̃_hat_u
    z̃_hat_u --[π_u^{-1}]-->  z_hat_u
    z_hat_u --[Sem-Decoder Dφ]-->  f_hat_u

Both users share the same encoder/decoder weights (typical for symmetric
multi-user BS/UE pairs); only the interleaver `π_u` is user-specific.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

from .channel import (ChannelOutput, complex_to_real, mmse_irc_equalize,
                      mmse_pic_equalize_2user, rayleigh_awgn_2user,
                      real_to_complex_norm, sic_equalize_2user,
                      sic_equalize_2user_ordered, zf_equalize)
from .decoder import SemanticDecoder
from .encoder import SemanticEncoder
from .interleaver import UserInterleaver
from .ldpc_outer import LDPCOuter
from .receiver_refiner import ReceiverRefiner
from .utils import cosine_similarity


@dataclass
class SystemConfig:
    feat_dim: int = 512
    latent_real_dim: int = 256
    n_tokens: int = 16
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ff_mult: int = 4
    dropout: float = 0.1
    num_users: int = 2
    interleaver_seed: int = 1234
    interleaver_enabled: bool = True
    similarity_threshold: float = 0.7
    fading: str = "rayleigh"
    equalizer: str = "mmse_irc"
    sic_iters: int = 2                  # only used when equalizer == 'sic'
    encoder_per_user: bool = False      # per-user input head on the encoder
    decoder_per_user: bool = False      # per-user output head on the decoder
    receiver_refiner: bool = False      # learned residual MLP after equalizer
    refiner_hidden: int = 32
    refiner_blocks: int = 0             # 0 -> legacy point-wise MLP; >0 -> seq-aware
    refiner_kernel: int = 5             # only used when refiner_type == 'conv1d'
    refiner_type: str = "conv1d"        # 'conv1d' (default) or 'transformer' (v10)
    refiner_heads: int = 4              # only used when refiner_type == 'transformer'
    bipolar_head: bool = False          # v6-A: tanh squash on encoder output to bias bipolar
    bipolar_scale: float = 1.0          # v6-A: scale of the tanh squash
    film_snr: bool = False              # v7-α: SNR-conditioned encoder via FiLM
    film_hidden: int = 32               # v7-α: FiLM head hidden width
    turbo_iters: int = 0                # v7-α: extra hard-decision turbo passes after SIC+Refiner
    turbo_beta: float = 8.0             # v7-α: tanh sharpness for soft-hard re-encoding
    # ---- v8: Decoder-Feedback Turbo (the right kind of turbo) -----------------
    # Re-encode f̂ through the TX encoder (frozen weights) to get a CLEAN
    # estimate of the transmitted x. Use it for MAI cancellation. Unlike v7-α's
    # tanh hard-decision (which forced constant-modulus and broke), DFT respects
    # the actual amplitude distribution of the encoder. Inference-only by
    # default; can be enabled at training-time as well if desired.
    dft_iters: int = 0                  # v8: number of decoder-feedback turbo iters
    dft_use_refiner: bool = True        # v8: whether to re-run Refiner inside the loop
    dft_grad: bool = False              # v8: allow gradients through DFT loop (training)
    # ---- v10: SNR-adaptive DFT depth ----------------------------------------
    # Disable DFT at low SNR (where decoder feedback is unreliable and would
    # amplify errors). Effective dft_iters becomes a step function of snr_db:
    #   snr_db <  dft_low_snr   -> 0 iters
    #   snr_db <  dft_mid_snr   -> max(1, dft_iters // 2) iters
    #   snr_db >= dft_mid_snr   -> dft_iters iters
    dft_adaptive: bool = False
    dft_low_snr: float = 5.0
    dft_mid_snr: float = 15.0
    # ---- V12: LDPC outer code -----------------------------------------------
    # When enabled, an outer (n, k) regular Gallager LDPC code constrains the
    # signs of the first ``ldpc_n`` latent dims to a codebook manifold. The
    # remaining (latent_real_dim - ldpc_n) dims are unconstrained padding so
    # that V9 weights (latent_real_dim=512) remain strict-loadable while LDPC
    # uses n=510 (the largest n divisible by d_c=6 below 512).
    #
    # Training: ``forward()`` returns ``L_parity_raw`` in the output dict;
    #   the loss term in losses.py multiplies it by ``lambda_parity``.
    # Eval:    when ``ldpc_correct_signs=True``, BP is run RX-side to fix
    #   sign(z_hat[:, :ldpc_n]) before the decoder. Magnitudes are kept.
    ldpc_enabled: bool = False
    ldpc_n: int = 510
    ldpc_d_v: int = 4
    ldpc_d_c: int = 6
    ldpc_seed: int = 42
    ldpc_max_iter: int = 30           # BP iters when correct_signs=True
    ldpc_correct_signs: bool = False  # eval-time RX BP correction
    ldpc_soft_correct: bool = True    # tanh-soft (True) vs hard binary (False)
    parity_beta: float = 1.0          # tanh sharpness for parity_loss surrogate

    @classmethod
    def from_cfg(cls, cfg: dict) -> "SystemConfig":
        m = cfg["model"]
        ch = cfg["channel"]
        il = cfg["interleaver"]
        return cls(
            feat_dim=m["feat_dim"],
            latent_real_dim=m["latent_real_dim"],
            n_tokens=m["n_tokens"],
            d_model=m["d_model"],
            n_heads=m["n_heads"],
            n_layers=m["n_layers"],
            ff_mult=m["ff_mult"],
            dropout=m["dropout"],
            num_users=ch["num_users"],
            interleaver_seed=il["seed"],
            interleaver_enabled=il["enabled"],
            similarity_threshold=il["similarity_threshold"],
            fading=ch["fading"],
            equalizer=ch["equalizer"],
            sic_iters=ch.get("sic_iters", 2),
            encoder_per_user=m.get("encoder_per_user", False),
            decoder_per_user=m.get("decoder_per_user", False),
            receiver_refiner=m.get("receiver_refiner", False),
            refiner_hidden=m.get("refiner_hidden", 32),
            refiner_blocks=m.get("refiner_blocks", 0),
            refiner_kernel=m.get("refiner_kernel", 5),
            refiner_type=m.get("refiner_type", "conv1d"),
            refiner_heads=m.get("refiner_heads", 4),
            bipolar_head=m.get("bipolar_head", False),
            bipolar_scale=m.get("bipolar_scale", 1.0),
            film_snr=m.get("film_snr", False),
            film_hidden=m.get("film_hidden", 32),
            turbo_iters=ch.get("turbo_iters", 0),
            turbo_beta=ch.get("turbo_beta", 8.0),
            dft_iters=ch.get("dft_iters", 0),
            dft_use_refiner=ch.get("dft_use_refiner", True),
            dft_grad=ch.get("dft_grad", False),
            dft_adaptive=ch.get("dft_adaptive", False),
            dft_low_snr=ch.get("dft_low_snr", 5.0),
            dft_mid_snr=ch.get("dft_mid_snr", 15.0),
            # V12 LDPC (all default-off so V1-V11 configs unchanged)
            ldpc_enabled=ch.get("ldpc_enabled", False),
            ldpc_n=ch.get("ldpc_n", 510),
            ldpc_d_v=ch.get("ldpc_d_v", 4),
            ldpc_d_c=ch.get("ldpc_d_c", 6),
            ldpc_seed=ch.get("ldpc_seed", 42),
            ldpc_max_iter=ch.get("ldpc_max_iter", 30),
            ldpc_correct_signs=ch.get("ldpc_correct_signs", False),
            ldpc_soft_correct=ch.get("ldpc_soft_correct", True),
            parity_beta=cfg.get("loss", {}).get("parity_beta_start", 1.0),
        )


class LSMASystem(nn.Module):
    def __init__(self, cfg: SystemConfig):
        super().__init__()
        assert cfg.num_users == 2, "this implementation is fixed to 2 users"
        assert cfg.latent_real_dim % 2 == 0, "latent_real_dim must be even"

        self.cfg = cfg
        self.encoder = SemanticEncoder(
            in_dim=cfg.feat_dim, out_dim=cfg.latent_real_dim,
            n_tokens=cfg.n_tokens, d_model=cfg.d_model,
            n_heads=cfg.n_heads, n_layers=cfg.n_layers,
            ff_mult=cfg.ff_mult, dropout=cfg.dropout,
            num_users=cfg.num_users if cfg.encoder_per_user else 1,
            bipolar_head=cfg.bipolar_head,
            bipolar_scale=cfg.bipolar_scale,
            film_snr=cfg.film_snr,
            film_hidden=cfg.film_hidden,
        )
        self.decoder = SemanticDecoder(
            in_dim=cfg.latent_real_dim, out_dim=cfg.feat_dim,
            n_tokens=cfg.n_tokens, d_model=cfg.d_model,
            n_heads=cfg.n_heads, n_layers=cfg.n_layers,
            ff_mult=cfg.ff_mult, dropout=cfg.dropout,
            num_users=cfg.num_users if cfg.decoder_per_user else 1,
        )
        self.interleaver = UserInterleaver(
            dim=cfg.latent_real_dim, num_users=cfg.num_users,
            seed=cfg.interleaver_seed, enabled=cfg.interleaver_enabled,
        )
        self.refiner = (ReceiverRefiner(hidden=cfg.refiner_hidden,
                                        n_blocks=cfg.refiner_blocks,
                                        kernel=cfg.refiner_kernel,
                                        refiner_type=cfg.refiner_type,
                                        n_heads=cfg.refiner_heads)
                        if cfg.receiver_refiner else None)
        # ---- V12: LDPC outer code (optional, default off) ------------------
        if cfg.ldpc_enabled:
            assert cfg.ldpc_n <= cfg.latent_real_dim, (
                f"ldpc_n={cfg.ldpc_n} cannot exceed latent_real_dim="
                f"{cfg.latent_real_dim}; LDPC covers the first ldpc_n dims, "
                f"the remainder is unconstrained padding.")
            self.ldpc = LDPCOuter(n=cfg.ldpc_n, d_v=cfg.ldpc_d_v,
                                  d_c=cfg.ldpc_d_c, seed=cfg.ldpc_seed,
                                  max_iter=cfg.ldpc_max_iter)
        else:
            self.ldpc = None

    @property
    def L_complex(self) -> int:
        return self.cfg.latent_real_dim // 2

    def _equalize(self, ch: ChannelOutput) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-user equalized complex stream (r1, r2)."""
        sigma2 = ch.sigma2
        eq = self.cfg.equalizer
        if eq == "mmse_irc":
            r1 = mmse_irc_equalize(ch.y, ch.h1, ch.h2, sigma2)
            r2 = mmse_irc_equalize(ch.y, ch.h2, ch.h1, sigma2)
        elif eq == "sic":
            r1, r2 = sic_equalize_2user(ch.y, ch.h1, ch.h2, sigma2,
                                        n_iters=self.cfg.sic_iters)
        elif eq == "mmse_pic":
            # MMSE-PIC reuses the sic_iters knob (same semantics: number of
            # refinement passes after the iter-0 MMSE-IRC init). Re-using the
            # name avoids a config schema churn; the equalizer string fully
            # disambiguates which algorithm runs.
            r1, r2 = mmse_pic_equalize_2user(ch.y, ch.h1, ch.h2, sigma2,
                                             n_iters=self.cfg.sic_iters)
        elif eq == "sic_ordered":
            # Per-symbol Gauss-Seidel SIC: decode whichever user has the
            # larger |h_u|^2 first at each symbol position (P2 experiment).
            r1, r2 = sic_equalize_2user_ordered(ch.y, ch.h1, ch.h2, sigma2,
                                                n_iters=self.cfg.sic_iters)
        elif eq == "zf":
            r1 = zf_equalize(ch.y, ch.h1)
            r2 = zf_equalize(ch.y, ch.h2)
        else:
            raise ValueError(f"unknown equalizer: {eq}")
        return r1, r2

    def forward(self, f1: torch.Tensor, f2: torch.Tensor,
                snr_db: float | torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run the full TX -> channel -> RX pipeline.

        Args:
            f1, f2: (B, feat_dim) CLIP features for users 1 and 2.
            snr_db: scalar or (B,) per-batch SNR in dB.

        Returns dict with everything needed for loss + diagnostics.
        """
        # --- TX: semantic encoding (optionally SNR-conditioned via FiLM) ---
        z1 = self.encoder(f1, user_id=0, snr_db=snr_db)         # (B, latent_real_dim)
        z2 = self.encoder(f2, user_id=1, snr_db=snr_db)

        # --- diagnostic: pre-interleaver cosine similarity ---
        sim_pre = cosine_similarity(z1, z2)
        flag_scatter = (sim_pre.abs() >= self.cfg.similarity_threshold)

        # --- TX: per-user interleaver (always on) ---
        z1_tilde = self.interleaver.interleave(z1, user_id=0)
        z2_tilde = self.interleaver.interleave(z2, user_id=1)

        # --- TX: real -> complex with unit avg power ---
        x1 = real_to_complex_norm(z1_tilde, target_power=1.0)
        x2 = real_to_complex_norm(z2_tilde, target_power=1.0)

        # --- channel ---
        ch = rayleigh_awgn_2user(x1, x2, snr_db=snr_db, fading=self.cfg.fading)

        # --- RX: ideal equalization ---
        r1, r2 = self._equalize(ch)

        # --- RX (optional): learned residual refinement ---
        if self.refiner is not None:
            r1, r2 = self.refiner(r1, r2, ch.h1, ch.h2, ch.sigma2)

        # ====================================================================
        # --- v7-α: TURBO EQUALIZATION ---------------------------------------
        # After the initial SIC+Refiner pass we have soft estimates (r1, r2).
        # In each turbo iter we:
        #   1. Soft-hard re-encode the previous estimates (tanh(β·z) keeps
        #      gradients flowing while approaching ±1 in magnitude).
        #   2. Subtract the re-encoded MAI from y, leaving (almost) only the
        #      target user + noise -> single-user MMSE on the residual.
        #   3. Optionally re-apply the Refiner to clean up residual MAI.
        # The hard-decision feedback gives a coding-style gain because each
        # successful sign decision in iter k removes ~1 dim worth of MAI in
        # iter k+1.
        # ====================================================================
        if self.cfg.turbo_iters > 0:
            p1 = ch.h1.real.pow(2) + ch.h1.imag.pow(2)
            p2 = ch.h2.real.pow(2) + ch.h2.imag.pow(2)
            beta = self.cfg.turbo_beta
            eps = 1e-8
            for _ in range(self.cfg.turbo_iters):
                # 1. soft-hard re-encode  (preserve gradients via tanh)
                z1t_hard = torch.tanh(beta * complex_to_real(r1))
                z2t_hard = torch.tanh(beta * complex_to_real(r2))
                x1_hard = real_to_complex_norm(z1t_hard, target_power=1.0)
                x2_hard = real_to_complex_norm(z2t_hard, target_power=1.0)
                # 2. subtract MAI and equalize each user single-user style
                y_for_1 = ch.y - ch.h2 * x2_hard
                y_for_2 = ch.y - ch.h1 * x1_hard
                r1 = torch.conj(ch.h1) * y_for_1 / (p1 + ch.sigma2 + eps)
                r2 = torch.conj(ch.h2) * y_for_2 / (p2 + ch.sigma2 + eps)
                # 3. re-apply learned Refiner if present
                if self.refiner is not None:
                    r1, r2 = self.refiner(r1, r2, ch.h1, ch.h2, ch.sigma2)

        # --- RX: complex -> real ---
        z1_hat_tilde = complex_to_real(r1)
        z2_hat_tilde = complex_to_real(r2)

        # --- RX: de-interleave ---
        z1_hat = self.interleaver.deinterleave(z1_hat_tilde, user_id=0)
        z2_hat = self.interleaver.deinterleave(z2_hat_tilde, user_id=1)

        # --- RX: semantic decoding ---
        f1_hat = self.decoder(z1_hat, user_id=0)
        f2_hat = self.decoder(z2_hat, user_id=1)

        # ====================================================================
        # --- v8: DECODER-FEEDBACK TURBO (DFT) -------------------------------
        # Re-encode f̂ through the SAME TX encoder to obtain a clean estimate
        # of x (with the correct amplitude distribution -- unlike v7-α's
        # tanh hard-decision which forced constant-modulus and broke).
        #
        # Each iter:
        #   1. z̄_u = E(f̂_u)               # re-encode (semantic clean-up)
        #   2. x̄_u = R→C(π_u(z̄_u))         # re-modulate exactly as TX did
        #   3. y_target = y - h_other ⊙ x̄_other     # MAI cancellation
        #   4. r_u = MMSE(y_target | h_u, σ²)         # single-user equalize
        #   5. (optional) refiner pass
        #   6. re-decode f̂_u
        #
        # Convergence intuition: once decoder cos(f̂, f) is high (e.g. >0.9),
        # E(f̂) ≈ E(f) = z, so x̄ ≈ x_true and MAI cancels almost perfectly.
        # The residual is bounded by encoder Lipschitz × decoder error.
        # ====================================================================
        # ---- v10: SNR-adaptive effective dft_iters --------------------------
        # If dft_adaptive is on, we step-down the iter count at low SNR where
        # decoder feedback is unreliable. snr_db can be scalar or per-batch
        # tensor; we use the (mean) value to gate the loop.
        eff_dft_iters = self.cfg.dft_iters
        if self.cfg.dft_adaptive and eff_dft_iters > 0:
            if isinstance(snr_db, torch.Tensor):
                snr_val = float(snr_db.float().mean().item())
            else:
                snr_val = float(snr_db)
            if snr_val < self.cfg.dft_low_snr:
                eff_dft_iters = 0
            elif snr_val < self.cfg.dft_mid_snr:
                eff_dft_iters = max(1, self.cfg.dft_iters // 2)
            # else: keep full dft_iters

        if eff_dft_iters > 0:
            p1 = ch.h1.real.pow(2) + ch.h1.imag.pow(2)
            p2 = ch.h2.real.pow(2) + ch.h2.imag.pow(2)
            eps = 1e-8

            # context manager: optionally disable autograd through the loop
            grad_ctx = torch.enable_grad() if self.cfg.dft_grad else torch.no_grad()
            with grad_ctx:
                for _ in range(eff_dft_iters):
                    # 1. Re-encode f̂ (uses same FiLM SNR conditioning as TX)
                    z1_redo = self.encoder(f1_hat, user_id=0, snr_db=snr_db)
                    z2_redo = self.encoder(f2_hat, user_id=1, snr_db=snr_db)
                    # 2. Re-interleave + R→C with same power normalization
                    z1t_redo = self.interleaver.interleave(z1_redo, user_id=0)
                    z2t_redo = self.interleaver.interleave(z2_redo, user_id=1)
                    x1_redo = real_to_complex_norm(z1t_redo, target_power=1.0)
                    x2_redo = real_to_complex_norm(z2t_redo, target_power=1.0)
                    # 3. MAI cancellation: subtract OTHER user's clean estimate
                    y_for_1 = ch.y - ch.h2 * x2_redo
                    y_for_2 = ch.y - ch.h1 * x1_redo
                    # 4. Single-user MMSE on the residual
                    r1 = torch.conj(ch.h1) * y_for_1 / (p1 + ch.sigma2 + eps)
                    r2 = torch.conj(ch.h2) * y_for_2 / (p2 + ch.sigma2 + eps)
                    # 5. Optional learned refiner cleanup
                    if self.refiner is not None and self.cfg.dft_use_refiner:
                        r1, r2 = self.refiner(r1, r2, ch.h1, ch.h2, ch.sigma2)
                    # 6. Re-decode
                    z1_hat_tilde = complex_to_real(r1)
                    z2_hat_tilde = complex_to_real(r2)
                    z1_hat = self.interleaver.deinterleave(z1_hat_tilde, user_id=0)
                    z2_hat = self.interleaver.deinterleave(z2_hat_tilde, user_id=1)
                    f1_hat = self.decoder(z1_hat, user_id=0)
                    f2_hat = self.decoder(z2_hat, user_id=1)

        # ====================================================================
        # --- V12: LDPC RX-side BP sign correction (eval-time only) ----------
        # The decoder produced f1_hat / f2_hat above using the *raw* z_hat.
        # If LDPC is enabled and we're in eval mode (training would break BP's
        # @torch.no_grad), run BP on sign(z_hat[:, :n]) to flip wrong signs
        # while keeping magnitudes. Then re-decode to get the corrected f_hat.
        # The padding tail z_hat[:, n:] is not LDPC-protected and passes
        # through unchanged.
        # ====================================================================
        z1_hat_raw = z1_hat                                  # keep for diagnostics
        z2_hat_raw = z2_hat
        if (self.ldpc is not None
                and self.cfg.ldpc_correct_signs
                and not self.training):
            n = self.cfg.ldpc_n
            z1_corr = self.ldpc.correct_signs(
                z1_hat[:, :n], ch.sigma2,
                soft=self.cfg.ldpc_soft_correct,
                max_iter=self.cfg.ldpc_max_iter)
            z2_corr = self.ldpc.correct_signs(
                z2_hat[:, :n], ch.sigma2,
                soft=self.cfg.ldpc_soft_correct,
                max_iter=self.cfg.ldpc_max_iter)
            if n < z1_hat.shape[-1]:
                z1_hat = torch.cat([z1_corr, z1_hat[:, n:]], dim=-1)
                z2_hat = torch.cat([z2_corr, z2_hat[:, n:]], dim=-1)
            else:
                z1_hat, z2_hat = z1_corr, z2_corr
            f1_hat = self.decoder(z1_hat, user_id=0)
            f2_hat = self.decoder(z2_hat, user_id=1)

        # ====================================================================
        # --- V12: parity_loss (TX-side, training term) ----------------------
        # Pushes sign(z) onto the LDPC codebook manifold via a smooth tanh
        # surrogate. Computed on the first ldpc_n dims of the *TX-side* z;
        # the remaining dims are unconstrained padding.
        # ====================================================================
        if self.ldpc is not None:
            n = self.cfg.ldpc_n
            L_parity_raw = 0.5 * (
                self.ldpc.parity_loss(z1[:, :n], beta=self.cfg.parity_beta)
                + self.ldpc.parity_loss(z2[:, :n], beta=self.cfg.parity_beta))
            cb_violation_raw = 0.5 * (
                self.ldpc.codebook_violation(z1[:, :n]).mean()
                + self.ldpc.codebook_violation(z2[:, :n]).mean())
        else:
            L_parity_raw = torch.zeros((), device=f1.device, dtype=f1.dtype)
            cb_violation_raw = torch.zeros((), device=f1.device, dtype=f1.dtype)

        return {
            "z1": z1, "z2": z2,
            "z1_tilde": z1_tilde, "z2_tilde": z2_tilde,
            "x1": x1, "x2": x2,
            "y": ch.y, "h1": ch.h1, "h2": ch.h2, "sigma2": ch.sigma2,
            "z1_hat": z1_hat, "z2_hat": z2_hat,
            "z1_hat_raw": z1_hat_raw, "z2_hat_raw": z2_hat_raw,
            "f1_hat": f1_hat, "f2_hat": f2_hat,
            "sim_pre": sim_pre,
            "flag_scatter": flag_scatter,
            "L_parity_raw": L_parity_raw,
            "codebook_violation": cb_violation_raw,
        }
