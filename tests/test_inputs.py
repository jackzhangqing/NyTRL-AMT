"""Validate data origin conventions, alignment and example construction."""
import hashlib
from pathlib import Path
import unittest

import numpy as np
import torch

from nytrl.data import FIELD, Windows, read_record, window
from nytrl.mask import make_mask
from nytrl.synthetic import examples
from nytrl.train import DEMO, MANUSCRIPT


class Inputs(unittest.TestCase):
    def test_checksums_and_numeric_archives(self):
        manifest = (FIELD.parent / "SHA256SUMS").read_text().splitlines()
        seen = set()
        for line in manifest:
            checksum, filename = line.split()
            path = FIELD.parent / filename
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), checksum)
            with np.load(path, allow_pickle=False) as z:
                for k in z.files:
                    self.assertIn(z[k].dtype.kind, "fui")
                    self.assertTrue(np.isfinite(z[k]).all())
            seen.add(path)
        self.assertEqual(seen, set(FIELD.parent.glob("*/*.npz")))

    def test_field_bundles(self):
        for p in FIELD.glob("*.npz"):
            x, m = read_record(p, "mask")
            _, original = read_record(p, "archived_mask")
            self.assertEqual(x.shape, (38400,))
            self.assertEqual(original.shape, x.shape)
            np.testing.assert_array_equal(m, make_mask(x, seed=0))
            z, cropped = window(x, m, 417)
            np.testing.assert_array_equal(cropped.numpy()[0], m[417:6417])
            self.assertAlmostEqual(z.mean().item(), 0, places=5)
            self.assertAlmostEqual(z.std(unbiased=False).item(), 1, places=5)
        x = np.zeros(6000)
        self.assertTrue(torch.equal(window(x, x, 0)[0], torch.zeros(1, 6000)))

    def test_input_construction(self):
        folder = FIELD.parent / "synthetic"
        with np.load(folder / "composite.npz", allow_pickle=False) as z:
            bg = z["background"]
            self.assertEqual(bg.shape, (3200,))
            np.testing.assert_array_equal(z["observation"], bg + z["interference"])
        for case, arrays in examples(bg):
            with np.load(folder / (case + ".npz"), allow_pickle=False) as z:
                for key, values in arrays.items():
                    np.testing.assert_allclose(z[key], values, rtol=1e-8, atol=1e-9)
                np.testing.assert_array_equal(z["observation"], bg + z["interference"])

    def test_demonstration(self):
        self.assertEqual((MANUSCRIPT.epochs, MANUSCRIPT.batch_size,
                          MANUSCRIPT.train_windows, MANUSCRIPT.valid_windows),
                         (100, 1024, 40960, 10240))
        for split, n, seed in [("train", DEMO.train_windows, 0), ("valid", DEMO.valid_windows, 1)]:
            draws = Windows(FIELD, split, n, seed)
            self.assertEqual(draws.starts, Windows(FIELD, split, n, seed).starts)
            self.assertTrue(any(bool(mask.any()) for _, mask in draws))
