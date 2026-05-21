"""LSMA / Semantic-NOMA training entry point.

Usage
-----
  Smoke test (no datasets, no CLIP download):
      python train.py --smoke-test

  Real training:
      python train.py --config config.yaml

  Resume from last checkpoint:
      python train.py --config config.yaml --resume
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from lsma.data import PairedFeatureDataset, build_clip_paired_datasets
from lsma.system import LSMASystem, SystemConfig
from lsma.trainer import Trainer
from lsma.utils import get_logger, select_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config.yaml",
                   help="Path to YAML config")
    p.add_argument("--resume", action="store_true",
                   help="Resume from checkpoints/last.pt under output_dir")
    p.add_argument("--resume-from", type=str, default=None,
                   help="Explicit checkpoint path to resume from")
    p.add_argument("--init-from", type=str, default=None,
                   help="Initialise model WEIGHTS ONLY from this checkpoint "
                        "(fresh optimizer/scheduler/epoch). Used for P4 "
                        "phase 1 -> phase 2 curriculum transfer.")
    p.add_argument("--init-strict", action="store_true",
                   help="Require an exact state_dict match for --init-from. "
                        "Off by default so architecture tweaks are allowed.")
    p.add_argument("--smoke-test", action="store_true",
                   help="Run a tiny end-to-end pipeline check using random tensors")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override config's train.epochs")
    p.add_argument("--device", type=str, default=None,
                   help="auto | cuda | cpu (overrides config)")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------- Smoke test ----------

def run_smoke_test() -> None:
    """Tiny synthetic-data run that exercises the entire pipeline.

    Goal: catch wiring / shape / dtype issues without any dataset download.
    """
    print("=" * 60)
    print("SMOKE TEST: 2 synthetic batches through the full LSMA pipeline.")
    print("=" * 60)

    # Minimal config — small dims so this finishes in a few seconds on CPU.
    cfg = {
        "seed": 0,
        "device": "cpu",
        "output_dir": "./runs/smoke",
        "model": {
            "feat_dim": 64, "latent_real_dim": 32, "n_tokens": 4,
            "d_model": 32, "n_heads": 2, "n_layers": 2, "ff_mult": 2,
            "dropout": 0.1,
        },
        "channel": {
            "num_users": 2, "snr_db_min": 5.0, "snr_db_max": 15.0,
            "fading": "rayleigh", "equalizer": "mmse_irc",
        },
        "interleaver": {
            "enabled": True, "mode": "per_user_fixed",
            "similarity_threshold": 0.7, "seed": 42,
        },
        "loss": {
            "lambda_semantic": 1.0, "lambda_separation": 0.2,
            "lambda_power": 0.05, "lambda_papr": 0.01, "lambda_fairness": 0.05,
            "papr_alpha": 8.0,
        },
        "train": {
            "epochs": 2, "batch_size": 8, "lr": 1e-3, "weight_decay": 1e-4,
            "grad_clip": 1.0, "scheduler": "cosine", "warmup_epochs": 0,
            "log_every": 1, "ckpt_every": 1, "keep_last_n_ckpt": 2,
        },
        "monitor": {
            "early_stop_patience": 100, "overfit_ratio": 5.0,
            "overfit_window": 3, "underfit_loss_threshold": 100.0,
            "underfit_plateau_window": 3, "underfit_plateau_eps": 0.0,
        },
    }
    set_seed(cfg["seed"])
    device = select_device("cpu")
    logger = get_logger("smoke", cfg["output_dir"])

    # Random "CLIP-like" features and dummy labels.
    N = 32
    f1 = torch.randn(N, cfg["model"]["feat_dim"])
    f2 = torch.randn(N, cfg["model"]["feat_dim"])
    l1 = torch.zeros(N, dtype=torch.long)
    l2 = torch.zeros(N, dtype=torch.long)
    train_ds = PairedFeatureDataset(f1[:24], l1[:24], f2[:24], l2[:24], pair_seed=1)
    val_ds   = PairedFeatureDataset(f1[24:], l1[24:], f2[24:], l2[24:], pair_seed=2)
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["train"]["batch_size"])

    system = LSMASystem(SystemConfig.from_cfg(cfg))
    logger.info(f"System param count: {sum(p.numel() for p in system.parameters()):,}")

    trainer = Trainer(system, train_loader, val_loader, cfg, device, logger)
    trainer.fit()

    # Save & reload to test checkpoint round-trip
    ckpt = trainer._ckpt_path("last.pt")
    if ckpt.exists():
        logger.info(f"Round-trip test: loading {ckpt}")
        trainer2 = Trainer(LSMASystem(SystemConfig.from_cfg(cfg)),
                           train_loader, val_loader, cfg, device, logger)
        trainer2.load_checkpoint(ckpt)
        logger.info("Round-trip OK.")

    print("\nSMOKE TEST PASSED")


# ---------- Real training ----------

def run_training(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.device is not None:
        cfg["device"] = args.device

    set_seed(cfg["seed"])
    device = select_device(cfg["device"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("lsma", out_dir)
    logger.info(f"Loaded config from {args.config}")
    logger.info(f"Output dir: {out_dir.resolve()}")
    logger.info(f"Device: {device}")

    # ---- CLIP features (cached when possible) ----
    # If every required feature cache file already exists on disk we skip the
    # FrozenCLIP load entirely. This (a) avoids the multi-second HuggingFace
    # round-trip and (b) lets training run on machines without HF Hub access
    # provided the caches are present.
    from pathlib import Path as _Path
    dcfg = cfg["data"]
    seed = cfg.get("seed", 42)
    cache_root = _Path(dcfg["feature_cache"])
    required_caches = []
    for split, n_img, n_txt in [
        ("train", dcfg["train_image_size"], dcfg["train_text_size"]),
        ("val",   dcfg["val_image_size"],   dcfg["val_text_size"]),
        ("test",  dcfg["test_image_size"],  dcfg["test_text_size"]),
    ]:
        aug = 1 if split == "train" else 0
        required_caches.append(cache_root / f"cifar10_{split}_n{n_img}_aug{aug}_s{seed}.pt")
        required_caches.append(cache_root / f"agnews_{split}_n{n_txt}_s{seed}.pt")
    all_cached = all(p.exists() for p in required_caches)

    if all_cached:
        logger.info(f"All {len(required_caches)} CLIP feature caches present; "
                    f"skipping CLIP model load (offline-safe).")
        clip = None
        # Honour the configured feat_dim; CLIP-B/32 is 512 by default.
        cfg["model"]["feat_dim"] = cfg["clip"].get("feat_dim", cfg["model"]["feat_dim"])
    else:
        from lsma.clip_features import FrozenCLIP
        missing = [str(p.name) for p in required_caches if not p.exists()]
        logger.info(f"Loading CLIP {cfg['clip']['model_name']} "
                    f"(missing {len(missing)} caches: {missing[:3]}...)")
        clip = FrozenCLIP(model_name=cfg["clip"]["model_name"], device=device)
        logger.info(f"CLIP feat_dim = {clip.feat_dim}")
        if clip.feat_dim != cfg["model"]["feat_dim"]:
            logger.warning(f"Config model.feat_dim ({cfg['model']['feat_dim']}) "
                           f"!= CLIP feat_dim ({clip.feat_dim}); overriding.")
            cfg["model"]["feat_dim"] = clip.feat_dim

    datasets = build_clip_paired_datasets(cfg, clip, logger=logger)
    # We don't need CLIP itself in memory after feature extraction; free it.
    del clip
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Save resolved config snapshot ----
    with open(out_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    # ---- DataLoaders ----
    bs = cfg["train"]["batch_size"]
    nw = cfg.get("num_workers", 0)
    train_loader = DataLoader(datasets["train"], batch_size=bs, shuffle=True,
                              num_workers=nw, drop_last=True)
    val_loader   = DataLoader(datasets["val"],   batch_size=bs, shuffle=False,
                              num_workers=nw)

    # ---- Model & trainer ----
    system = LSMASystem(SystemConfig.from_cfg(cfg))
    n_params = sum(p.numel() for p in system.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {n_params:,}")

    trainer = Trainer(system, train_loader, val_loader, cfg, device, logger)

    # ---- Resume / init ----
    resume_path: Path | None = None
    if args.resume_from is not None:
        resume_path = Path(args.resume_from)
    elif args.resume:
        cand = trainer._ckpt_path("last.pt")
        if cand.exists():
            resume_path = cand
        else:
            logger.info("No last.pt found — starting fresh.")
    if resume_path is not None:
        trainer.load_checkpoint(resume_path)
    elif args.init_from is not None:
        # Weights-only transfer (P4 phase 1 -> phase 2 curriculum etc.).
        trainer.init_from_weights(args.init_from, strict=args.init_strict)

    # ---- Train ----
    trainer.fit()

    # ---- Final summary ----
    summary = {
        "best_val_loss": trainer.best_val_loss,
        "epochs_run": len(trainer.history["train_loss"]),
        "final_diagnosis": {
            "overfit": trainer.diagnosis.overfit,
            "underfit": trainer.diagnosis.underfit,
            "overfit_reason": trainer.diagnosis.overfit_reason,
            "underfit_reason": trainer.diagnosis.underfit_reason,
        },
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    logger.info(f"Summary: {summary}")


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        run_training(args)


if __name__ == "__main__":
    main()
