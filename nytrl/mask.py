"""Detect interference on one continuous AMT component before window extraction."""

import argparse
from pathlib import Path

import numpy as np


SCALES = (800, 1600, 3200, 6400)
_KERNEL = np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2)
_KERNEL /= _KERNEL.sum()


def _record(values):
    """Keep the original amplitude scale used by the standard deviation test."""
    x = np.asarray(values)
    if x.ndim != 1 or x.dtype.kind not in "iuf":
        raise ValueError("Expected a one-dimensional real numeric record.")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("The record contains non-finite samples.")
    return x


def _ssim(x, y):
    """Mean local SSIM with valid Gaussian windows and a fixed data range of 1."""
    def smooth(z):
        return np.convolve(z, _KERNEL, mode="valid")

    mx, my = smooth(x), smooth(y)
    vx = smooth(x * x) - mx * mx
    vy = smooth(y * y) - my * my
    cov = smooth(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    luminance = (2 * mx * my + c1) / (mx * mx + my * my + c1)
    structure = (2 * cov + c2) / (vx + vy + c2)
    return np.mean(luminance * structure)


def block_decisions(record, size, rng):
    """Return one Boolean decision per complete, non-overlapping block.

    The first block starts at sample zero. Draw one independent Gaussian
    surrogate per block, including those below the amplitude threshold.
    """
    x = _record(record)
    if not isinstance(size, (int, np.integer)) or size < len(_KERNEL):
        raise ValueError("Block size must be an integer of at least seven samples.")
    decisions = np.zeros(x.size // size, dtype=bool)
    for i in range(decisions.size):
        block = x[i * size:(i + 1) * size]
        sigma = block.std(ddof=0)
        surrogate = block.mean() + sigma * rng.standard_normal(size)
        decisions[i] = sigma >= 0.2 and _ssim(block, surrogate) <= 0.1
    return decisions


def vote(masks):
    """Fuse four binary masks in increasing block length order into a uint8 mask."""
    rows = np.asarray(masks)
    if rows.ndim != 2 or rows.shape[0] != len(SCALES):
        raise ValueError("Expected four masks of shape (4, T).")
    if rows.dtype.kind not in "biuf" or not np.all((rows == 0) | (rows == 1)):
        raise ValueError("Each mask must contain only zeros and ones.")
    # Integer tenths keep 0.2 + 0.1 exactly on the excluded threshold.
    weights = np.array([4, 3, 2, 1], dtype=np.uint8)
    score = weights @ rows.astype(np.uint8, copy=False)
    return (score > 3).astype(np.uint8)


def make_mask(record, seed=0):
    """Return a binary uint8 mask at the original sample positions.

    A single NumPy generator supplies the four scales in order. An incomplete
    final block contributes zero votes at its own scale only.
    """
    x = _record(record)
    rng = np.random.default_rng(seed)
    masks = np.zeros((len(SCALES), x.size), dtype=bool)
    for row, size in zip(masks, SCALES):
        decisions = block_decisions(x, size, rng)
        row[:decisions.size * size] = np.repeat(decisions, size)
    return vote(masks)


def main():
    """Use a generated demo trace or a user-provided numeric record."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("source", type=Path, nargs="?", help="Input .npy or .npz file")
    inputs.add_argument("--demo", action="store_true", help="Generate a test trace in memory")
    parser.add_argument("--seed", type=int, default=0, help="Non-negative random seed")
    parser.add_argument("--output", type=Path, help="Optional new .npy file")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative.")
    if args.output is not None and args.output.suffix.lower() != ".npy":
        parser.error("--output must have a .npy extension.")
    try:
        if args.demo:
            from .demo import make_demo_record
            record = make_demo_record(seed=0)
        else:
            data = np.load(args.source, allow_pickle=False)
            if isinstance(data, np.lib.npyio.NpzFile):
                with data as archive:
                    if "record" not in archive:
                        parser.error("The input archive must contain a record field.")
                    record = archive["record"]
            else:
                record = data
        mask = make_mask(record, args.seed)
        if args.output is not None:
            with args.output.open("xb") as stream:
                np.save(stream, mask, allow_pickle=False)
    except FileExistsError:
        parser.error("Refusing to overwrite an existing file.")
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
