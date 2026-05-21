"""Trainer for the LSMA system: training loop, checkpointing, fit-monitoring, resume.

Features
--------
* Mixed train / val pass per epoch.
* Random SNR sampled per batch from [snr_db_min, snr_db_max] -> robust over SNR range.
* Cosine LR schedule with linear warmup.
* Rolling checkpoint (`last.pt`) + best-val checkpoint (`best.pt`) + every-N-epoch
  numbered checkpoints (`epoch_XX.pt`) limited by `keep_last_n_ckpt`.
* Resume from `last.pt` restores model, optimizer, scheduler, history, RNG state.
* Over-/Under-fit detection (see _detect_overfit / _detect_underfit).
* Early stopping on patience.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .losses import LSMALoss, LossWeights
from .system import LSMASystem


@dataclass
class FitDiagnosis:
    overfit: bool = False
    underfit: bool = False
    overfit_reason: str = ""
    underfit_reason: str = ""


def _build_scheduler(optimizer, total_steps: int, warmup_steps: int,
                     mode: str) -> LambdaLR:
    if mode == "none":
        return LambdaLR(optimizer, lr_lambda=lambda s: 1.0)
    if mode == "cosine":
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return LambdaLR(optimizer, lr_lambda=lr_lambda)
    raise ValueError(f"unknown scheduler mode: {mode}")


class Trainer:
    def __init__(self,
                 system: LSMASystem,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 cfg: dict,
                 device: torch.device,
                 logger):
        self.system = system.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.logger = logger
        self.cfg = cfg

        tr = cfg["train"]
        self.epochs = tr["epochs"]
        self.grad_clip = tr["grad_clip"]
        self.log_every = tr["log_every"]
        self.ckpt_every = tr["ckpt_every"]
        self.keep_last_n = tr["keep_last_n_ckpt"]
        self.snr_min = cfg["channel"]["snr_db_min"]
        self.snr_max = cfg["channel"]["snr_db_max"]
        # v10: optional biased mixture sampling. If `snr_mix` is set, we draw
        # batches from a high-SNR sub-range with probability `mix_hi_prob` and
        # from a low-SNR sub-range otherwise. This lets us focus on the high-
        # SNR working point (where DFT helps) while still exposing the model
        # to low-SNR conditions so it doesn't catastrophically forget them.
        ch_cfg = cfg["channel"]
        self.snr_mix_enabled = bool(ch_cfg.get("snr_mix", False))
        self.snr_mix_hi_prob = float(ch_cfg.get("snr_mix_hi_prob", 0.7))
        self.snr_mix_hi_min = float(ch_cfg.get("snr_mix_hi_min", 5.0))
        self.snr_mix_hi_max = float(ch_cfg.get("snr_mix_hi_max", 30.0))
        self.snr_mix_lo_min = float(ch_cfg.get("snr_mix_lo_min", -10.0))
        self.snr_mix_lo_max = float(ch_cfg.get("snr_mix_lo_max", 5.0))

        self.output_dir = Path(cfg["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.ckpt_dir.mkdir(exist_ok=True)

        # Loss
        self.loss_fn = LSMALoss(LossWeights.from_cfg(cfg["loss"])).to(device)

        # Optimizer
        self.optimizer = AdamW(self.system.parameters(),
                               lr=tr["lr"],
                               weight_decay=tr["weight_decay"])
        steps_per_epoch = max(1, len(train_loader))
        total_steps = self.epochs * steps_per_epoch
        warmup_steps = tr["warmup_epochs"] * steps_per_epoch
        self.scheduler = _build_scheduler(self.optimizer, total_steps, warmup_steps,
                                          tr["scheduler"])

        # State
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.no_improve_epochs = 0
        self.history: dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "components": [],
            "lr": [],
            "epoch_time": [],
        }
        self.diagnosis = FitDiagnosis()

        # Monitor params
        m = cfg["monitor"]
        self.early_stop_patience = m["early_stop_patience"]
        self.overfit_ratio = m["overfit_ratio"]
        self.overfit_window = m["overfit_window"]
        self.underfit_loss_threshold = m["underfit_loss_threshold"]
        self.underfit_plateau_window = m["underfit_plateau_window"]
        self.underfit_plateau_eps = m["underfit_plateau_eps"]

    # ----------------- I/O -----------------

    def _ckpt_path(self, name: str) -> Path:
        return self.ckpt_dir / name

    def save_checkpoint(self, epoch: int, name: str) -> Path:
        path = self._ckpt_path(name)
        payload = {
            "epoch": epoch,
            "global_step": self.global_step,
            "system": self.system.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "history": self.history,
            "best_val_loss": self.best_val_loss,
            "no_improve_epochs": self.no_improve_epochs,
            "diagnosis": asdict(self.diagnosis),
            "cfg": self.cfg,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": (torch.cuda.get_rng_state_all()
                               if torch.cuda.is_available() else None),
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: Path | str) -> None:
        path = Path(path)
        ckpt = torch.load(path, map_location=self.device)
        self.system.load_state_dict(ckpt["system"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.history = ckpt["history"]
        self.best_val_loss = ckpt["best_val_loss"]
        self.no_improve_epochs = ckpt.get("no_improve_epochs", 0)
        self.start_epoch = ckpt["epoch"] + 1
        self.global_step = ckpt.get("global_step", 0)
        d = ckpt.get("diagnosis", {})
        self.diagnosis = FitDiagnosis(**d) if d else FitDiagnosis()
        torch.set_rng_state(ckpt["rng_state"])
        if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        self.logger.info(f"Resumed from {path} (next epoch={self.start_epoch}, "
                         f"best_val={self.best_val_loss:.4f})")

    def init_from_weights(self, path: Path | str, strict: bool = True) -> None:
        """Load **only** the model weights from another checkpoint.

        Unlike ``load_checkpoint`` this does NOT restore optimizer / scheduler /
        epoch / history / RNG state. Use this to transfer-learn from a prior
        checkpoint while keeping a fresh training run -- e.g. P4 phase 1 -> 2
        curriculum where phase 2 wants a fresh cosine LR schedule.

        Args:
            path:   path to a checkpoint produced by ``save_checkpoint``.
            strict: forwarded to ``nn.Module.load_state_dict``. Set to False
                if the architecture has changed (e.g. additional heads).
        """
        path = Path(path)
        ckpt = torch.load(path, map_location=self.device)
        sd = ckpt.get("system", ckpt)   # accept raw state_dict too
        missing, unexpected = self.system.load_state_dict(sd, strict=strict)
        msg = f"Initialised model weights from {path}"
        if missing:
            msg += f"  (missing keys: {len(missing)})"
        if unexpected:
            msg += f"  (unexpected keys: {len(unexpected)})"
        self.logger.info(msg)

    def _rotate_checkpoints(self) -> None:
        """Keep at most `keep_last_n` numbered checkpoints (best + last preserved)."""
        files = sorted(self.ckpt_dir.glob("epoch_*.pt"),
                       key=lambda p: int(p.stem.split("_")[1]))
        while len(files) > self.keep_last_n:
            f = files.pop(0)
            try:
                f.unlink()
            except OSError:
                pass

    # ----------------- training step -----------------

    def _sample_snr(self, batch_size: int) -> torch.Tensor:
        # Per-batch scalar SNR. Two modes:
        #   - default (uniform): U[snr_db_min, snr_db_max]
        #   - snr_mix=true (biased mixture): with prob `hi_prob` draw from the
        #     high-SNR sub-range, else from the low-SNR sub-range. This puts
        #     more gradient weight on the application working point (high SNR)
        #     while still preventing catastrophic forgetting of low-SNR.
        if self.snr_mix_enabled:
            if torch.rand(1).item() < self.snr_mix_hi_prob:
                lo, hi = self.snr_mix_hi_min, self.snr_mix_hi_max
            else:
                lo, hi = self.snr_mix_lo_min, self.snr_mix_lo_max
            snr = lo + (hi - lo) * torch.rand(1).item()
        else:
            snr = self.snr_min + (self.snr_max - self.snr_min) * torch.rand(1).item()
        return torch.tensor(snr, device=self.device)

    def _step(self, batch, train: bool) -> dict:
        f1, _, f2, _ = [b.to(self.device, non_blocking=True) for b in batch]
        snr_db = self._sample_snr(f1.size(0))
        out = self.system(f1, f2, snr_db=snr_db)
        loss, comps = self.loss_fn(out, f1, f2)
        if train:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.system.parameters(), self.grad_clip)
            self.optimizer.step()
            self.scheduler.step()
            self.global_step += 1
        comps["snr_db"] = float(snr_db.item())
        comps["scatter_rate"] = float(out["flag_scatter"].float().mean().item())
        return comps

    # ----------------- epoch loops -----------------

    def _run_epoch(self, loader: DataLoader, train: bool) -> dict:
        self.system.train(train)
        torch.set_grad_enabled(train)
        agg: dict[str, float] = {}
        n_batches = 0
        for it, batch in enumerate(loader):
            comps = self._step(batch, train)
            for k, v in comps.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            n_batches += 1
            if train and (it % self.log_every == 0):
                self.logger.info(
                    f"  step {self.global_step:>6d}  "
                    f"loss={comps['loss']:.4f}  "
                    f"L_sem={comps['L_semantic']:.4f}  "
                    f"L_sep={comps['L_separation']:.4f}  "
                    f"cos1={comps['cos_user1']:.3f} cos2={comps['cos_user2']:.3f}  "
                    f"lr={self.optimizer.param_groups[0]['lr']:.2e}"
                )
        for k in agg:
            agg[k] /= max(1, n_batches)
        torch.set_grad_enabled(True)
        return agg

    # ----------------- fit detection -----------------

    def _detect_overfit(self) -> tuple[bool, str]:
        tr = self.history["train_loss"]
        va = self.history["val_loss"]
        if len(va) < self.overfit_window:
            return False, ""
        recent_va = va[-self.overfit_window :]
        recent_tr = tr[-self.overfit_window :]
        ratio = recent_va[-1] / max(recent_tr[-1], 1e-8)
        if ratio > self.overfit_ratio:
            return True, f"val/train ratio = {ratio:.2f} > {self.overfit_ratio}"
        # Trend: val rising while train falling
        if (recent_va[-1] > recent_va[0] * 1.05) and (recent_tr[-1] < recent_tr[0]):
            return True, ("val_loss rose by "
                          f"{(recent_va[-1]/recent_va[0]-1)*100:.1f}% while "
                          f"train_loss fell over last {self.overfit_window} epochs")
        return False, ""

    def _detect_underfit(self) -> tuple[bool, str]:
        tr = self.history["train_loss"]
        if len(tr) < self.underfit_plateau_window:
            return False, ""
        recent = tr[-self.underfit_plateau_window :]
        spread = max(recent) - min(recent)
        if spread < self.underfit_plateau_eps and recent[-1] > self.underfit_loss_threshold:
            return True, (f"train_loss plateaued at {recent[-1]:.4f} "
                          f"(spread {spread:.4f} < {self.underfit_plateau_eps}) "
                          f"and is above {self.underfit_loss_threshold}")
        return False, ""

    # ----------------- top-level fit() -----------------

    def _anneal_signbit_beta(self, epoch: int) -> None:
        """Linearly ramp the tanh sharpness used by L_bit from beta_start to
        beta_end across training. No-op when bit_fidelity is disabled or the
        config does not specify both endpoints."""
        loss_cfg = self.cfg.get("loss", {})
        b0 = loss_cfg.get("signbit_beta_start", None)
        b1 = loss_cfg.get("signbit_beta_end", None)
        if b0 is None or b1 is None or self.loss_fn.w.bit_fidelity <= 0:
            return
        denom = max(1, self.epochs - 1)
        progress = min(1.0, max(0.0, epoch / denom))
        self.loss_fn.w.signbit_beta = float(b0 + (b1 - b0) * progress)

    def _anneal_parity_beta(self, epoch: int) -> None:
        """V12: Linearly ramp tanh sharpness used by L_parity (LDPC codebook
        projection). No-op when LDPC parity_loss is disabled or endpoints are
        not in the config. Synchronises with ``system.cfg.parity_beta`` which
        ``LSMASystem.forward`` reads at each forward pass.
        """
        loss_cfg = self.cfg.get("loss", {})
        b0 = loss_cfg.get("parity_beta_start", None)
        b1 = loss_cfg.get("parity_beta_end", None)
        if b0 is None or b1 is None or self.loss_fn.w.parity <= 0:
            return
        denom = max(1, self.epochs - 1)
        progress = min(1.0, max(0.0, epoch / denom))
        beta = float(b0 + (b1 - b0) * progress)
        self.loss_fn.w.parity_beta = beta
        # System reads parity_beta from its config when computing parity_loss.
        if hasattr(self.system, "cfg"):
            self.system.cfg.parity_beta = beta

    def fit(self) -> dict:
        self.logger.info(f"Starting training: epochs={self.epochs}  "
                         f"start_epoch={self.start_epoch}  device={self.device}")
        for epoch in range(self.start_epoch, self.epochs):
            self._anneal_signbit_beta(epoch)
            self._anneal_parity_beta(epoch)
            t0 = time.time()
            train_metrics = self._run_epoch(self.train_loader, train=True)
            val_metrics = self._run_epoch(self.val_loader, train=False)
            dt = time.time() - t0

            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["components"].append({
                "train": {k: v for k, v in train_metrics.items() if k != "loss"},
                "val":   {k: v for k, v in val_metrics.items()   if k != "loss"},
            })
            self.history["lr"].append(self.optimizer.param_groups[0]["lr"])
            self.history["epoch_time"].append(dt)

            extra = ""
            if self.loss_fn.w.bit_fidelity > 0:
                extra += (f"  β_b={self.loss_fn.w.signbit_beta:.2f}  "
                          f"L_bit={val_metrics.get('L_bit', float('nan')):.3f}")
            if self.loss_fn.w.parity > 0:
                extra += (f"  β_p={self.loss_fn.w.parity_beta:.2f}  "
                          f"L_par={val_metrics.get('L_parity', float('nan')):.3f}  "
                          f"cb_viol={val_metrics.get('codebook_viol', float('nan')):.4f}")
            self.logger.info(
                f"[Epoch {epoch+1}/{self.epochs}] "
                f"train_loss={train_metrics['loss']:.4f}  "
                f"val_loss={val_metrics['loss']:.4f}  "
                f"val_cos1={val_metrics['cos_user1']:.3f}  "
                f"val_cos2={val_metrics['cos_user2']:.3f}  "
                f"scatter_rate={val_metrics['scatter_rate']:.2f}  "
                f"time={dt:.1f}s" + extra
            )

            # ---- fit diagnosis ----
            of, of_reason = self._detect_overfit()
            uf, uf_reason = self._detect_underfit()
            self.diagnosis.overfit = of
            self.diagnosis.underfit = uf
            self.diagnosis.overfit_reason = of_reason
            self.diagnosis.underfit_reason = uf_reason
            if of:
                self.logger.warning(f"[OVERFIT] {of_reason}")
            if uf:
                self.logger.warning(f"[UNDERFIT] {uf_reason}")

            # ---- best tracking ----
            improved = val_metrics["loss"] < self.best_val_loss - 1e-6
            if improved:
                self.best_val_loss = val_metrics["loss"]
                self.no_improve_epochs = 0
                self.save_checkpoint(epoch, "best.pt")
                self.logger.info(f"  -> new best val_loss={self.best_val_loss:.4f}, "
                                 f"saved best.pt")
            else:
                self.no_improve_epochs += 1

            # ---- rolling checkpoints ----
            if (epoch + 1) % self.ckpt_every == 0:
                self.save_checkpoint(epoch, f"epoch_{epoch+1:03d}.pt")
                self._rotate_checkpoints()
            self.save_checkpoint(epoch, "last.pt")

            # ---- early stopping ----
            if self.no_improve_epochs >= self.early_stop_patience:
                self.logger.warning(
                    f"Early stopping: no val improvement for "
                    f"{self.no_improve_epochs} epochs."
                )
                break

        # Persist history JSON for plotting
        with open(self.output_dir / "history.json", "w", encoding="utf-8") as fp:
            json.dump(self.history, fp, indent=2)
        self.logger.info(f"Done. best_val_loss={self.best_val_loss:.4f}")
        return self.history
