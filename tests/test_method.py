"""Numerical checks on generated inputs, independent of the released data."""
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from nytrl.loss import masked_loss, ms_ssim
from nytrl.mask import SCALES, block_decisions, make_mask, vote
from nytrl.model import NyTRL

torch.set_num_threads(2)


def numpy_similarity(x, y, rescale):
    """Evaluate one trace using centred local deviations and explicit windows."""
    w = np.exp(-np.arange(-3, 4) ** 2 / (2 * 1.5 ** 2))
    w /= w.sum()
    q = 1.0
    for level, power in enumerate((0.0448, 0.2856, 0.3001, 0.2363, 0.1333)):
        a, b = (np.lib.stride_tricks.sliding_window_view(t, 7) for t in (x, y))
        u, v = a @ w, b @ w
        da, db = a - u[:, None], b - v[:, None]
        local = (2 * ((da * db) @ w) + 0.03 ** 2) / (
            (da ** 2 + db ** 2) @ w + 0.03 ** 2)
        if level == 4:
            local *= (2 * u * v + 0.01 ** 2) / (u ** 2 + v ** 2 + 0.01 ** 2)
        score = local.mean()
        if rescale:
            score = (1 + score) / 2
        q *= np.clip(score, 0, 1) ** power
        x, y = (t[:2 * (len(t) // 2)].reshape(-1, 2).mean(1) for t in (x, y))
    return q


class ArchitectureTests(unittest.TestCase):
    def test_convolutions_and_skip_lengths(self):
        net = NyTRL().eval()
        seen = []

        def capture(layer, inputs, output):
            seen.append((layer.in_channels, layer.out_channels, output.size(-1),
                         layer.kernel_size[0]))

        for layer in net.modules():
            if isinstance(layer, nn.Conv1d):
                layer.register_forward_hook(capture)
        with torch.no_grad():
            self.assertEqual(net(torch.zeros(2, 1, 6000)).shape, (2, 1, 6000))
        expected = []
        for width in (6000, 3000, 1500, 750):
            expected.extend([(1 if width == 6000 else 48, 48, width, 3), (48, 48, width, 3)])
        expected.append((48, 48, 375, 3))
        for width, channels, out in ((750, 96, 96), (1500, 144, 96),
                                     (3000, 96, 64), (6000, 64, 32)):
            expected.extend([(channels, channels, width, 3), (channels, out, width, 3)])
        self.assertEqual(seen, expected + [(32, 1, 6000, 1)])
        for kind in (nn.BatchNorm1d, nn.ReLU):
            self.assertEqual(sum(isinstance(m, kind) for m in net.modules()), len(expected))
        for shape in ((1, 1, 5999), (1, 2, 6000), (1, 6000)):
            with self.assertRaises(ValueError):
                net(torch.zeros(shape))


class MaskTests(unittest.TestCase):
    def test_all_vote_combinations(self):
        self.assertEqual(SCALES, (800, 1600, 3200, 6400))
        rows = list(product((0, 1), repeat=4))
        # With no shortest vote, 1600 and at least one longer scale must agree.
        expected = [a or (b and (c or d)) for a, b, c, d in rows]
        np.testing.assert_array_equal(vote(np.array(rows).T), expected)

    def test_inclusive_block_thresholds(self):
        rng = np.random.default_rng(3)
        signal = np.tile([-1.0, 1.0], 4)
        with patch('nytrl.mask._ssim', return_value=0.1):
            self.assertTrue(block_decisions(0.2 * signal, 8, rng)[0])
            self.assertFalse(block_decisions(0.199 * signal, 8, rng)[0])
        with patch('nytrl.mask._ssim', return_value=0.101):
            self.assertFalse(block_decisions(0.2 * signal, 8, rng)[0])

    def test_partial_tail_does_not_erase_shorter_complete_blocks(self):
        signal = np.tile([-1.0, 1.0], 3609)
        with patch('nytrl.mask._ssim', return_value=0.0):
            result = make_mask(signal, seed=2)
        np.testing.assert_array_equal(result, np.r_[np.ones(7200), np.zeros(18)])


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(14)
        self.x = torch.from_numpy(rng.normal(size=(2, 1, 257)))
        self.y = 0.7 * self.x + torch.from_numpy(rng.normal(0.2, 0.3, self.x.shape))
        self.mask = torch.zeros_like(self.x)
        self.mask[0, :, 25:90] = 1
        self.mask[1, :, 62:191] = 1

    def test_identity_and_empty_mask(self):
        self.assertAlmostEqual(masked_loss(self.x, self.x, self.mask).item(), 0, places=12)
        empty = torch.zeros_like(self.mask)
        self.assertAlmostEqual(masked_loss(self.y, self.x, empty).item(), 0, places=12)

    def test_mse_uses_full_window(self):
        value = masked_loss(self.x + 2, self.x, self.mask, lambda1=3, lambda2=0)
        self.assertAlmostEqual(value.item(), 3 * 4 * (65 + 129) / (2 * 257), places=12)

    def test_zero_gradient_outside_mask(self):
        estimate = self.y.requires_grad_()
        masked_loss(estimate, self.x, self.mask).backward()
        self.assertTrue(torch.isfinite(estimate.grad).all())
        self.assertTrue((estimate.grad[self.mask == 0] == 0).all())
        self.assertTrue((estimate.grad[self.mask == 1] != 0).any())

    def test_multiscale_similarity_against_numpy(self):
        a, b = self.x * self.mask, self.y * self.mask
        for rescale in (False, True):
            with self.subTest(rescale=rescale):
                reference = [numpy_similarity(x[0], y[0], rescale)
                             for x, y in zip(a.numpy(), b.numpy())]
                q = ms_ssim(a, b, rescale=True) if rescale else ms_ssim(a, b)
                np.testing.assert_allclose(q.numpy(), reference, rtol=1e-11, atol=1e-12)
                loss = masked_loss(self.y, self.x, self.mask, 0, 2, rescale=rescale)
                self.assertAlmostEqual(loss.item(), 2 * (1 - np.mean(reference)), places=11)
