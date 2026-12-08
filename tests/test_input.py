"""Unit tests for the input definition and the training helpers: HU encoding, mask
dilation, augmentation, batch construction and the learning-rate schedule.

Run from the repo root:  env/.venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

import numpy as np
import torch
from scipy import ndimage

from lungcancer.cnn.s4_train import epoch_batches, lr_at
from lungcancer.model import augment
from lungcancer.nlst import GRID, HU_HI, HU_LO, INPUTS, MASK_DILATE_VOX, dilation_element, encode_hu


class Encoding(unittest.TestCase):
    def test_window_end_points_and_mask(self):
        hu = np.array([-3000.0, HU_LO, -1000.0, HU_HI, 3000.0])
        out = encode_hu(hu, np.ones(5, bool))
        self.assertEqual(out.tolist(), [1, 1, 60, 255, 255])   # air (-1000 HU) -> 60, as S8 assumes
        self.assertTrue((encode_hu(hu, np.zeros(5, bool)) == 0).all())  # 0 = outside the lung mask only


class Dilation(unittest.TestCase):
    def test_2p5mm_element_is_the_original_two_cross_iterations(self):
        x = np.random.default_rng(0).random((30, 30, 30)) > 0.98
        old = ndimage.binary_dilation(x, iterations=MASK_DILATE_VOX)
        new = ndimage.binary_dilation(x, structure=dilation_element(INPUTS["2p5mm"]["spacing"]))
        self.assertTrue(np.array_equal(old, new))

    def test_sybil_element_is_5mm_l1(self):
        el = dilation_element(INPUTS["sybil"]["spacing"])
        self.assertEqual(el.shape, (7, 7, 5))
        self.assertTrue(el[3, 3, 0] and el[3, 3, 4] and el[0, 3, 2])  # 5 mm along z; 3 x 1.41 = 4.2 mm in-plane
        self.assertFalse(el[0, 2, 2])                                  # 4.2 + 1.4 = 5.6 mm > 5 mm


class Augment(unittest.TestCase):
    def test_identity_without_transform(self):
        x = torch.rand(2, 1, 16, 12, 10)
        y = augment(x, max_rot_deg=0.0, max_scale=0.0, max_shift_vox=0.0)
        self.assertTrue(torch.allclose(x, y, atol=1e-5))

    def test_scalar_and_per_axis_shift_agree(self):
        """S4 passes 15 mm / spacing per axis; on the 2.5 mm grid that must equal the old scalar 6."""
        x = torch.rand(3, 1, 16, 12, 10)
        torch.manual_seed(0)
        a = augment(x, max_shift_vox=6.0)
        torch.manual_seed(0)
        b = augment(x, max_shift_vox=tuple(15.0 / s for s in INPUTS["2p5mm"]["spacing"]))
        self.assertTrue(torch.equal(a, b))

    def test_grid_constant(self):
        self.assertEqual(INPUTS["2p5mm"]["grid"], GRID)


class Batches(unittest.TestCase):
    def test_plain_shuffle_uses_each_patient_at_most_once(self):
        event = np.r_[np.ones(10), np.zeros(90)]
        b = epoch_batches(np.random.default_rng(0), event, 32, 0)
        self.assertEqual(len(b), 3)
        flat = np.concatenate(b)
        self.assertEqual(len(flat), len(set(flat)))

    def test_events_per_batch(self):
        event = np.r_[np.ones(10), np.zeros(90)]
        for b in epoch_batches(np.random.default_rng(0), event, 32, 4):
            self.assertEqual(int(event[b].sum()), 4)
            self.assertEqual(len(b), 32)


class Schedule(unittest.TestCase):
    def test_warmup_then_cosine(self):
        total, warm, peak = 100, 10, 1e-3
        self.assertAlmostEqual(lr_at(0, total, warm, peak, "cosine"), peak / 10)
        self.assertAlmostEqual(lr_at(9, total, warm, peak, "cosine"), peak)
        self.assertAlmostEqual(lr_at(10, total, warm, peak, "cosine"), peak)
        self.assertAlmostEqual(lr_at(total, total, warm, peak, "cosine", floor=1e-4), 1e-4)
        self.assertEqual(lr_at(50, total, warm, peak, "constant"), peak)


if __name__ == "__main__":
    unittest.main()
