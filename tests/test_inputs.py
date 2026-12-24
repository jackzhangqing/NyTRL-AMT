"""Validate data origin conventions, alignment and example construction."""
import hashlib
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from nytrl.data import Windows, read_record, window
from nytrl.demo import make_demo_record
from nytrl.mask import make_mask
from nytrl.synthetic import examples
from nytrl.train import DEMO, MANUSCRIPT, fit

DATA = Path(__file__).resolve().parents[1] / "data"


class Inputs(unittest.TestCase):
    def test_checksums_and_numeric_archives(self):
        manifest = (DATA / "SHA256SUMS").read_text().splitlines()
        expected = {"synthetic/" + name + ".npz"
                    for name in ("composite", "impulse", "square", "triangular")}
        expected.update({"field/train_a_Ex.npz", "field/train_b_Hy.npz"})
        self.assertCountEqual([line.split()[1] for line in manifest], expected)
        self.assertEqual(set(DATA.rglob("*.npz")), {DATA / name for name in expected})
        for line in manifest:
            checksum, filename = line.split()
            path = DATA / filename
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), checksum)
            with np.load(path, allow_pickle=False) as z:
                for k in z.files:
                    self.assertIn(z[k].dtype.kind, "fui")
                    self.assertTrue(np.isfinite(z[k]).all())

    def test_short_training_examples(self):
        for name, differences in [("train_a_Ex.npz", 1600), ("train_b_Hy.npz", 0)]:
            path = DATA / "field" / name
            with np.load(path, allow_pickle=False) as bundle:
                self.assertEqual(set(bundle.files), {"record", "mask", "archived_mask"})
                self.assertTrue(all(bundle[key].shape == (6400,) for key in bundle.files))
            x, stored = read_record(path, "mask")
            _, archived = read_record(path, "archived_mask")
            np.testing.assert_array_equal(stored, make_mask(x, seed=0))
            self.assertEqual(np.count_nonzero(archived != stored), differences)

    def test_user_record_and_aligned_window(self):
        x = make_demo_record(7)
        m = make_mask(x, seed=9)
        with BytesIO() as archive:
            np.savez(archive, record=x, mask=m)
            for source in ("mask", "regenerate"):
                archive.seek(0)
                record, mask = read_record(archive, source, seed=9)
                np.testing.assert_array_equal(record, x)
                np.testing.assert_array_equal(mask, m)
        z, cropped = window(x, m, 417)
        np.testing.assert_array_equal(cropped.numpy()[0], m[417:6417])
        self.assertAlmostEqual(z.mean().item(), 0, places=5)
        self.assertAlmostEqual(z.std(unbiased=False).item(), 1, places=5)
        x = np.zeros(6000)
        self.assertTrue(torch.equal(window(x, x, 0)[0], torch.zeros(1, 6000)))

    def test_input_construction(self):
        folder = DATA / "synthetic"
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
        self.assertEqual((DEMO.train_windows, DEMO.valid_windows), (24, 6))
        with patch("numpy.load", side_effect=AssertionError("Demo read a file")):
            for split, n, seed in [("train", 24, 0), ("valid", 6, 1)]:
                draws = Windows(None, split, n)
                x, m = draws.records[0]
                self.assertEqual(x.shape, (19200,))
                np.testing.assert_array_equal(x, make_demo_record(seed))
                np.testing.assert_array_equal(m, make_mask(x))
                self.assertEqual(draws.starts, Windows(None, split, n).starts)
                self.assertTrue(all(mask.any() and not mask.all() for _, mask in draws))
        self.assertFalse(np.array_equal(make_demo_record(0), make_demo_record(1)))

    def test_manuscript_schedule_requires_user_inputs(self):
        with self.assertRaisesRegex(ValueError, "--field"):
            fit(schedule=MANUSCRIPT)
