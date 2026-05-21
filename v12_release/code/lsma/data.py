"""Dataset construction for LSMA training.

Strategy
--------
1. Download CIFAR-10 (image, torchvision) and AG News (text, HuggingFace `datasets`).
2. Run them once through frozen CLIP to obtain 512-D semantic features. Cache to disk.
3. Build paired datasets where user-1 = image feature, user-2 = text feature, paired
   index-wise after shuffling. This naturally yields heterogeneous semantic content
   between the two simultaneously-transmitting users.

Why pre-compute features:
    CLIP forward is the slow part of the pipeline. Caching once keeps each training
    epoch under a few seconds on CPU.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset
from torchvision import datasets as tvds
from torchvision import transforms as T

from .clip_features import FrozenCLIP


# CIFAR-10 class prompts used to embed labels as text via CLIP if needed.
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# AG News labels
AGNEWS_CLASSES = ["world", "sports", "business", "science"]


def _augmented_pil_transform() -> T.Compose:
    """Light augmentation for CIFAR images BEFORE CLIP. Anti-overfit measure."""
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomCrop(32, padding=4),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    ])


class CIFAR10PIL(Dataset):
    """CIFAR-10 returning PIL images (CLIP processor expects PIL/np)."""

    def __init__(self, root: str, train: bool, augment: bool = False):
        self.base = tvds.CIFAR10(root=root, train=train, download=True)
        self.augment = _augmented_pil_transform() if augment else None

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx]   # img is PIL.Image
        if self.augment is not None:
            img = self.augment(img)
        return img, int(label)


def load_agnews(cache_dir: str, split: str) -> Tuple[list[str], list[int]]:
    """Returns (texts, labels). Tries HuggingFace `datasets` first; falls back to
    a synthetic AG-News-like topical corpus if the Hub is unreachable.

    The fallback corpus is generated from per-class topical templates so the
    LSMA semantic encoder still has meaningful, diverse, label-bearing text.
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("ag_news", split=split, cache_dir=cache_dir)
        texts = [x["text"] for x in ds]
        labels = [int(x["label"]) for x in ds]
        print(f"[AGNews] Loaded {len(texts)} samples for split='{split}' "
              f"from HuggingFace Hub.")
        return texts, labels
    except Exception as e:
        print(f"[AGNews] HF Hub unreachable ({type(e).__name__}: {e}). "
              f"Falling back to synthetic topical corpus.")
        return _synthetic_agnews(split)


_AGNEWS_TEMPLATES = {
    0: [  # World
        "A diplomatic meeting between {} and {} took place in {} yesterday.",
        "Tensions rose at the {} border as {} reported new policy changes.",
        "International relations between {} and {} entered a new phase.",
        "World leaders gathered in {} to discuss the {} crisis.",
        "Officials in {} announced sweeping reforms to the {} system.",
        "An aid convoy reached {} after {} weeks of negotiation.",
    ],
    1: [  # Sports
        "{} defeated {} by {} points in last night's championship.",
        "Star athlete {} signed a {}-year contract with {}.",
        "The {} team clinched the title after a thrilling {} game.",
        "An injury sidelined {} for the upcoming {} series.",
        "{} broke the {}-meter record at the international meet.",
        "Coach of {} announced the lineup for the {} tournament.",
    ],
    2: [  # Business
        "Shares of {} climbed {} percent after strong quarterly earnings.",
        "Investors eyed {} as the central bank hinted at {} adjustments.",
        "The merger between {} and {} is expected to close in {}.",
        "{} announced layoffs affecting {} thousand employees in {}.",
        "Oil prices rallied as {} pledged to cut output by {} barrels.",
        "Startup {} raised {} million in a Series B funding round.",
    ],
    3: [  # Sci/Tech
        "Researchers at {} demonstrated a breakthrough in {} computing.",
        "A new {} model from {} achieved state-of-the-art results on {}.",
        "{} launched a satellite to study {} in low earth orbit.",
        "Engineers at {} unveiled a prototype for {}-generation networks.",
        "A {}-nanometer chip from {} entered mass production this quarter.",
        "Scientists discovered a new species of {} in the {} region.",
    ],
}


def _synthetic_agnews(split: str, seed: int = 0) -> Tuple[list[str], list[int]]:
    """Build a synthetic AG-News-like corpus deterministically.

    Sizes roughly match HF AG News splits: train=120k-ish, test=7.6k-ish.
    For our pipeline we usually subsample to a few thousand anyway.
    """
    import random
    rng = random.Random(seed + hash(split) % 10000)
    placeholders = [
        "Acme", "Globex", "Initech", "Stark", "Nakatomi", "Cyberdyne", "Tyrell",
        "Sirius", "Wonka", "Dunder", "Hooli", "Pied Piper", "Gringotts",
        "Wayne", "Soylent", "Massive", "Tessier", "Aperture", "Black Mesa",
        "the EU", "the US", "China", "Brazil", "India", "Japan", "Germany",
        "France", "Tokyo", "Paris", "Berlin", "Mumbai", "Dubai",
        "five", "ten", "twelve", "twenty", "thirty", "fifty", "hundred",
        "two", "three", "four", "seven", "nine", "fifteen",
        "language", "vision", "robotics", "quantum", "biology", "climate",
        "cancer", "Alzheimer", "battery", "fusion", "neural", "graph",
        "next", "fifth", "sixth", "seventh", "eighth",
    ]
    # Sized so that the 85/15 split inside extract_text_features yields enough
    # train (~6800) and val (~1200) samples to cover typical configs.
    n_per_split = {"train": 8000, "val": 8000, "test": 2000}
    n_total = n_per_split.get(split, 2000)
    texts: list[str] = []
    labels: list[int] = []
    classes = list(_AGNEWS_TEMPLATES.keys())
    for _ in range(n_total):
        c = rng.choice(classes)
        tmpl = rng.choice(_AGNEWS_TEMPLATES[c])
        slots = tmpl.count("{}")
        words = rng.sample(placeholders, k=slots)
        texts.append(tmpl.format(*words))
        labels.append(c)
    return texts, labels


# ---------- CLIP feature extraction with on-disk cache ----------

def _take_subset(n_total: int, n_keep: int | None, seed: int) -> torch.Tensor:
    """Deterministic subset index selection."""
    if n_keep is None or n_keep >= n_total:
        return torch.arange(n_total)
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n_total, generator=g)[:n_keep]


def extract_image_features(cifar_root: str, split: str, n_keep: int | None,
                           clip: FrozenCLIP, cache_dir: str, batch_size: int = 64,
                           augment: bool = False, seed: int = 0,
                           verbose: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run CIFAR images through CLIP, return (features, labels). Cached on disk.

    Args:
        split: "train" | "val" | "test"  (val/test are carved from CIFAR test split)
    """
    cache = Path(cache_dir) / f"cifar10_{split}_n{n_keep}_aug{int(augment)}_s{seed}.pt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        d = torch.load(cache)
        return d["feats"], d["labels"]

    is_train = (split == "train")
    ds = CIFAR10PIL(root=cifar_root, train=is_train, augment=augment)
    # carve test->val/test halves deterministically
    if split == "val":
        idx = _take_subset(len(ds), None, 0)
        idx = idx[: len(idx) // 2]
        idx = idx[: n_keep] if n_keep else idx
    elif split == "test":
        idx = _take_subset(len(ds), None, 0)
        idx = idx[len(idx) // 2 :]
        idx = idx[: n_keep] if n_keep else idx
    else:
        idx = _take_subset(len(ds), n_keep, seed)

    feats_all, labels_all = [], []
    n = len(idx)
    for i in range(0, n, batch_size):
        chunk = idx[i : i + batch_size].tolist()
        imgs, lbls = zip(*[ds[j] for j in chunk])
        feats = clip.encode_images(list(imgs)).cpu()
        feats_all.append(feats)
        labels_all.extend(lbls)
        if verbose and (i // batch_size) % 10 == 0:
            print(f"  [CIFAR-{split}] {i+len(chunk)}/{n}")
    feats_all = torch.cat(feats_all, dim=0).float()
    labels_all = torch.tensor(labels_all, dtype=torch.long)
    torch.save({"feats": feats_all, "labels": labels_all}, cache)
    return feats_all, labels_all


def extract_text_features(agnews_cache: str, split: str, n_keep: int | None,
                          clip: FrozenCLIP, cache_dir: str, batch_size: int = 64,
                          seed: int = 0, verbose: bool = True
                          ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run AG News texts through CLIP. Cached on disk.

    AG News has only train/test splits in HuggingFace; we carve val from train tail.
    """
    cache = Path(cache_dir) / f"agnews_{split}_n{n_keep}_s{seed}.pt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        d = torch.load(cache)
        return d["feats"], d["labels"]

    if split == "train":
        texts, labels = load_agnews(agnews_cache, "train")
        # take front portion for train
        cutoff = int(len(texts) * 0.85)
        texts, labels = texts[:cutoff], labels[:cutoff]
    elif split == "val":
        texts, labels = load_agnews(agnews_cache, "train")
        cutoff = int(len(texts) * 0.85)
        texts, labels = texts[cutoff:], labels[cutoff:]
    elif split == "test":
        texts, labels = load_agnews(agnews_cache, "test")
    else:
        raise ValueError(f"unknown split {split}")

    idx = _take_subset(len(texts), n_keep, seed).tolist()
    texts = [texts[i] for i in idx]
    labels = [labels[i] for i in idx]

    feats_all = []
    n = len(texts)
    for i in range(0, n, batch_size):
        chunk = texts[i : i + batch_size]
        feats = clip.encode_texts(chunk).cpu()
        feats_all.append(feats)
        if verbose and (i // batch_size) % 10 == 0:
            print(f"  [AGNews-{split}] {i+len(chunk)}/{n}")
    feats_all = torch.cat(feats_all, dim=0).float()
    labels_all = torch.tensor(labels, dtype=torch.long)
    torch.save({"feats": feats_all, "labels": labels_all}, cache)
    return feats_all, labels_all


# ---------- Paired dataset ----------

class PairedFeatureDataset(Dataset):
    """Pairs a row from `feats1` with a (shuffled) row from `feats2`.

    Returns:
        f1, l1, f2, l2  — tensors of dtype float32 / long
    """

    def __init__(self, feats1: torch.Tensor, labels1: torch.Tensor,
                 feats2: torch.Tensor, labels2: torch.Tensor,
                 pair_seed: int = 0):
        n = min(len(feats1), len(feats2))
        self.f1 = feats1[:n].float()
        self.l1 = labels1[:n].long()
        g = torch.Generator().manual_seed(pair_seed)
        perm = torch.randperm(n, generator=g)
        self.f2 = feats2[perm].float()
        self.l2 = labels2[perm].long()

    def __len__(self) -> int:
        return len(self.f1)

    def __getitem__(self, i: int):
        return self.f1[i], self.l1[i], self.f2[i], self.l2[i]


def build_clip_paired_datasets(cfg: dict, clip: FrozenCLIP, logger=None
                               ) -> dict[str, PairedFeatureDataset]:
    """Build train/val/test PairedFeatureDataset using cached CLIP features."""
    dcfg = cfg["data"]
    seed = cfg.get("seed", 42)
    out = {}
    for split, n_img, n_txt, augment in [
        ("train", dcfg["train_image_size"], dcfg["train_text_size"], True),
        ("val",   dcfg["val_image_size"],   dcfg["val_text_size"],   False),
        ("test",  dcfg["test_image_size"],  dcfg["test_text_size"],  False),
    ]:
        if logger:
            logger.info(f"Preparing CLIP features for split='{split}' "
                        f"(images={n_img}, texts={n_txt}, augment={augment})")
        f_img, l_img = extract_image_features(
            dcfg["cifar_root"], split, n_img, clip,
            dcfg["feature_cache"], cfg["clip"]["batch_size"], augment=augment,
            seed=seed, verbose=(logger is not None),
        )
        f_txt, l_txt = extract_text_features(
            dcfg["agnews_cache"], split, n_txt, clip,
            dcfg["feature_cache"], cfg["clip"]["batch_size"],
            seed=seed, verbose=(logger is not None),
        )
        out[split] = PairedFeatureDataset(f_img, l_img, f_txt, l_txt,
                                          pair_seed=seed + hash(split) % 10000)
        if logger:
            logger.info(f"  split='{split}': {len(out[split])} pairs")
    return out
