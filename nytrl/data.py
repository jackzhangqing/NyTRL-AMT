"""Pair the continuous observation and detector decisions before drawing windows."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .demo import make_demo_record
from .mask import make_mask
from .model import WINDOW


def read_record(path, mask_source="regenerate", seed=0):
    """Read numeric arrays only. Detection always precedes standardisation."""
    with np.load(path, allow_pickle=False) as bundle:
        x = bundle["record"]
        if x.ndim != 1 or x.dtype.kind not in "fiu" or x.size < WINDOW or not np.isfinite(x).all():
            raise ValueError("Expected a finite one-component record with at least 6000 samples.")
        if mask_source == "regenerate":
            mask = make_mask(x, seed=seed)
        elif mask_source in ("mask", "archived_mask"):
            if mask_source not in bundle:
                raise ValueError(f"Missing {mask_source} in {path}. Use --mask-source regenerate.")
            mask = bundle[mask_source]
        else:
            raise ValueError("Unsupported mask source.")
        if mask.shape != x.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("Expected one binary decision per sample.")
    return x.astype(np.float64, copy=False), mask


def window(x, mask, start):
    """Extract one aligned pair. Constant windows map to zero."""
    if start < 0 or start + WINDOW > len(x) or mask.shape != x.shape:
        raise ValueError("The record and mask must cover the full window.")
    sl = slice(start, start + WINDOW)
    values = x[sl].astype(np.float64, copy=False)
    sd = values.std(ddof=0)
    z = (values - values.mean()) / sd if sd > 0 else np.zeros_like(values)
    return torch.from_numpy(z[None].astype(np.float32)), torch.from_numpy(mask[None, sl].astype(np.float32))


class Windows(Dataset):
    """Uniform record sampling followed by a random, aligned crop with replacement."""

    def __init__(self, folder, split, count, seed=0, mask_source="regenerate", mask_seed=0):
        if split not in ("train", "valid") or count < 1:
            raise ValueError("Choose train or valid and a positive window count.")
        self.seed = seed + int(split == "valid")
        if folder is None:
            if mask_source != "regenerate":
                raise ValueError("Stored masks require --field PATH.")
            x = make_demo_record(self.seed)
            self.records = [(x, make_mask(x, seed=mask_seed))]
        else:
            paths = sorted(Path(folder).glob(split + "_*.npz"))
            if not paths:
                raise FileNotFoundError(f"No {split} records found in {folder}.")
            self.records = [read_record(path, mask_source, mask_seed) for path in paths]
        self.count = count
        self.draw(0)

    def draw(self, epoch):
        rng = np.random.default_rng([self.seed, epoch])
        self.starts = []
        for idx in rng.integers(len(self.records), size=self.count):
            n = self.records[idx][0].size
            self.starts.append((idx, int(rng.integers(n - WINDOW + 1))))

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        idx, start = self.starts[i]
        return window(*self.records[idx], start)
