"""Procedural input for checking the pipeline without reading any data files."""
import numpy as np


def make_demo_record(seed=0):
    """Generate a toy signal, independent of the study records and test cases."""
    rng = np.random.default_rng(seed)
    record = rng.normal(0.0, 0.03, 19200)
    t = np.arange(3200)
    for start, period in ((1600, 20), (8000, 32), (14400, 40)):
        phase = rng.uniform(0, 2 * np.pi)
        record[start:start + t.size] += np.sin(2 * np.pi * t / period + phase)
    return record
