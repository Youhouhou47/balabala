"""Evaluate a trained LSMA checkpoint over an SNR sweep on the test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from lsma.clip_features import FrozenCLIP
from lsma.data import build_clip_paired_datasets
from lsma.losses import LSMALoss, LossWeights
from lsma.metrics import evaluate_batch, throughput_bits_per_use
from lsma.system import LSMASystem, SystemConfig
from lsma.utils import get_logger, select_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--ckpt", type=str, required=True,
                   help="Checkpoint path (e.g. runs/default/checkpoints/best.pt)")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--bler-threshold", type=float, default=0.5,
                   help="Cosine threshold below which a semantic block is an error")
    p.add_argument("--out", type=str, default=None,
                   help="Override output JSON path")
    return p.parse_args()


@torch.no_grad()
def sweep(system: LSMASystem, loss_fn: LSMALoss, loader: DataLoader,
          device: torch.device, snr_list: list[float], logger,
          bler_threshold: float, num_users: int, D_real: int,
          L_complex: int) -> dict:
    """Run an SNR sweep on the test set, computing BER / BLER / PAPR / Throughput.

    Per-sample tensors are accumulated then averaged over the entire test split,
    so the reported numbers are unweighted means (each sample contributes equally).
    """
    system.eval()
    metric_keys = [
        "loss", "L_semantic", "L_separation",
        "mse_user1", "mse_user2",
        "cos_user1", "cos_user2",
        "ber_user1", "ber_user2", "ber_avg",
        "bler_user1", "bler_user2", "bler_avg",
        "papr_user1_db", "papr_user2_db", "papr_avg_db",
        "post_pi_cos", "scatter_rate",
        "throughput_bps_per_use",
    ]
    results: dict[str, list[float]] = {k: [] for k in metric_keys}
    results["snr_db"] = []
    n_test_samples = len(loader.dataset)
    results["meta"] = {
        "bler_threshold": bler_threshold,
        "num_users": num_users,
        "D_real": D_real,
        "L_complex": L_complex,
        "n_test_samples": n_test_samples,
        "max_throughput_bps_per_use": num_users * D_real / L_complex,
        "ber_definition": "sign-bit BER on latent z (D=%d bits per packet)" % D_real,
        "bler_definition": "cos(f, f_hat) < %.2f" % bler_threshold,
        # Rule-of-three: for K=0 observed errors out of N trials, the 95%-CI
        # upper bound on the true rate is ~3/N. Use this as the plotting floor
        # so a zero-error row doesn't get squashed to an arbitrary epsilon.
        "rate_detection_floor": 3.0 / n_test_samples,
    }

    for snr in snr_list:
        # accumulators (sums of per-sample values)
        sums: dict[str, float] = {}
        n_total = 0
        # also accumulate loss components
        loss_sums: dict[str, float] = {"loss": 0.0, "L_semantic": 0.0,
                                       "L_separation": 0.0, "post_pi_cos": 0.0,
                                       "scatter_rate": 0.0}
        n_batches = 0

        for batch in loader:
            f1, _, f2, _ = [b.to(device) for b in batch]
            B = f1.size(0)
            snr_t = torch.tensor(float(snr), device=device)
            out = system(f1, f2, snr_db=snr_t)

            # ---- loss components (batch-mean values) ----
            _, comps = loss_fn(out, f1, f2)
            loss_sums["loss"]          += comps["loss"]
            loss_sums["L_semantic"]    += comps["L_semantic"]
            loss_sums["L_separation"]  += comps["L_separation"]
            loss_sums["post_pi_cos"]   += comps["post_pi_cos"]
            loss_sums["scatter_rate"]  += float(out["flag_scatter"].float().mean().item())
            n_batches += 1

            # ---- per-sample metrics ----
            per_sample = evaluate_batch(out, f1, f2, bler_threshold=bler_threshold)
            for k, v in per_sample.items():
                sums[k] = sums.get(k, 0.0) + float(v.sum().item())
            n_total += B

        # ---- aggregate ----
        agg = {k: v / max(1, n_total) for k, v in sums.items()}
        for k, v in loss_sums.items():
            agg[k] = v / max(1, n_batches)

        agg["ber_avg"]      = 0.5 * (agg["ber_user1"]      + agg["ber_user2"])
        agg["bler_avg"]     = 0.5 * (agg["bler_user1"]     + agg["bler_user2"])
        agg["papr_avg_db"]  = 0.5 * (agg["papr_user1_db"]  + agg["papr_user2_db"])
        agg["throughput_bps_per_use"] = throughput_bits_per_use(
            num_users, D_real, L_complex, agg["bler_avg"]
        )

        results["snr_db"].append(float(snr))
        for k in metric_keys:
            results[k].append(agg[k])

        logger.info(
            f"SNR={snr:6.1f} dB | "
            f"BER={agg['ber_avg']:.4f} | BLER={agg['bler_avg']:.4f} | "
            f"PAPR={agg['papr_avg_db']:.2f} dB | "
            f"Tput={agg['throughput_bps_per_use']:.3f} bps/use | "
            f"cos1={agg['cos_user1']:.3f} cos2={agg['cos_user2']:.3f} | "
            f"({n_total} samples)"
        )
    return results


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.device is not None:
        cfg["device"] = args.device
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size

    set_seed(cfg["seed"])
    device = select_device(cfg["device"])
    logger = get_logger("eval", cfg["output_dir"])
    logger.info(f"Loading checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location=device)
    # Use checkpoint config for *model architecture* (must match the saved
    # weights), but override evaluation-only fields (SNR sweep, BLER threshold,
    # eval batch size) from the freshly loaded YAML config so re-runs can pick
    # them up without retraining.
    cfg_runtime = ckpt.get("cfg", cfg)
    # Eval-time channel overrides: SNR sweep + receiver-side knobs that don't
    # affect saved weights (SIC iters, turbo, DFT etc.). This lets us test
    # different receiver configs on a single checkpoint.
    if "channel" in cfg:
        for k in ("snr_db_eval",
                 "sic_iters", "equalizer",
                 "turbo_iters", "turbo_beta",
                 "dft_iters", "dft_use_refiner", "dft_grad",
                 "dft_adaptive", "dft_low_snr", "dft_mid_snr",
                 # V12 LDPC eval-time toggles (don't affect saved weights):
                 "ldpc_correct_signs", "ldpc_max_iter",
                 "ldpc_soft_correct"):
            if k in cfg["channel"]:
                cfg_runtime["channel"][k] = cfg["channel"][k]
    if "train" in cfg and "batch_size" in cfg["train"]:
        cfg_runtime["train"]["batch_size"] = cfg["train"]["batch_size"]
    # Allow eval-time data block override (n_test, cache paths, etc.).
    # Architecture-affecting fields stay tied to the checkpoint's cfg.
    if "data" in cfg:
        for k in ("test_image_size", "test_text_size",
                 "val_image_size",  "val_text_size",
                 "feature_cache",   "cifar_root", "agnews_cache"):
            if k in cfg["data"]:
                cfg_runtime["data"][k] = cfg["data"][k]

    # ---- CLIP features (cached when possible) ----
    # Same offline-safe path as train.py: if every required cache file is on
    # disk, skip FrozenCLIP entirely. Eval typically only needs the test
    # split, but build_clip_paired_datasets also resolves train/val.
    dcfg = cfg_runtime["data"]
    seed_eval = cfg_runtime.get("seed", 42)
    cache_root = Path(dcfg["feature_cache"])
    required_caches = []
    for split, n_img, n_txt in [
        ("train", dcfg["train_image_size"], dcfg["train_text_size"]),
        ("val",   dcfg["val_image_size"],   dcfg["val_text_size"]),
        ("test",  dcfg["test_image_size"],  dcfg["test_text_size"]),
    ]:
        aug = 1 if split == "train" else 0
        required_caches.append(cache_root / f"cifar10_{split}_n{n_img}_aug{aug}_s{seed_eval}.pt")
        required_caches.append(cache_root / f"agnews_{split}_n{n_txt}_s{seed_eval}.pt")
    if all(p.exists() for p in required_caches):
        logger.info(f"All {len(required_caches)} CLIP feature caches present; "
                    f"skipping CLIP model load (offline-safe).")
        clip = None
        cfg_runtime["model"]["feat_dim"] = cfg_runtime["clip"].get(
            "feat_dim", cfg_runtime["model"]["feat_dim"])
    else:
        clip = FrozenCLIP(model_name=cfg_runtime["clip"]["model_name"], device=device)
        if clip.feat_dim != cfg_runtime["model"]["feat_dim"]:
            cfg_runtime["model"]["feat_dim"] = clip.feat_dim
    datasets = build_clip_paired_datasets(cfg_runtime, clip, logger=logger)
    del clip
    if device.type == "cuda":
        torch.cuda.empty_cache()

    test_loader = DataLoader(datasets["test"],
                             batch_size=cfg_runtime["train"]["batch_size"],
                             shuffle=False)

    system = LSMASystem(SystemConfig.from_cfg(cfg_runtime)).to(device)
    system.load_state_dict(ckpt["system"])
    loss_fn = LSMALoss(LossWeights.from_cfg(cfg_runtime["loss"])).to(device)

    snr_list = cfg_runtime["channel"]["snr_db_eval"]
    sys_cfg = SystemConfig.from_cfg(cfg_runtime)
    L_complex = sys_cfg.latent_real_dim // 2
    results = sweep(
        system, loss_fn, test_loader, device, snr_list, logger,
        bler_threshold=args.bler_threshold,
        num_users=sys_cfg.num_users,
        D_real=sys_cfg.latent_real_dim,
        L_complex=L_complex,
    )

    out_path = Path(args.out) if args.out is not None else (
        Path(cfg_runtime["output_dir"]) / "eval_snr_sweep.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    logger.info(f"Saved sweep -> {out_path}")


if __name__ == "__main__":
    main()
