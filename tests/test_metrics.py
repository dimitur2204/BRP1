"""Unit tests for every score the results rest on: Harrell's C (both implementations),
the Cox loss, and the S5 paired delta-C. Each is checked against a slow, independent
reference written out from the definition.

Run from the repo root:  env/.venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
import pandas as pd
import torch

from lungcancer.model import cox_loss, harrell_c, harrell_c_fast


def c_reference(eta, time, event) -> float:
    """Harrell's C from its definition, pair by pair (sksurv's pair rules): a pair (i, j)
    is comparable if i has an event and t_i < t_j, or t_i == t_j with j censored. It is
    concordant if eta_i > eta_j; eta ties count 1/2."""
    num = den = 0.0
    for i, j in itertools.permutations(range(len(eta)), 2):
        if not event[i]:
            continue
        if time[i] < time[j] or (time[i] == time[j] and not event[j]):
            den += 1
            num += 1.0 if eta[i] > eta[j] else 0.5 if eta[i] == eta[j] else 0.0
    return num / den if den else float("nan")


def cox_reference(eta, time, event) -> float:
    """Negative Breslow partial log-likelihood per event, written as a loop."""
    total, n_events = 0.0, 0
    for i in range(len(eta)):
        if event[i]:
            risk = [math.exp(eta[j]) for j in range(len(eta)) if time[j] >= time[i]]
            total += eta[i] - math.log(sum(risk))
            n_events += 1
    return -total / n_events


def random_survival(rng, n: int, ties: bool):
    time = rng.integers(1, 15, n).astype(float) if ties else rng.random(n) * 3000
    event = rng.random(n) < 0.35
    eta = np.round(rng.normal(size=n), 1) if ties else rng.normal(size=n)
    return eta, time, event


class HarrellC(unittest.TestCase):
    def test_matches_definition(self):
        rng = np.random.default_rng(0)
        for trial in range(200):
            eta, time, event = random_survival(rng, int(rng.integers(5, 40)), ties=trial % 2 == 0)
            if not event.any():
                continue
            ref = c_reference(eta, time, event)
            for got in (harrell_c(eta, time, event), harrell_c_fast(eta, time, event)):
                if math.isnan(ref):  # no comparable pair (e.g. the only events are at the last time)
                    self.assertTrue(math.isnan(got))
                else:
                    self.assertAlmostEqual(got, ref, places=12)

    def test_perfect_and_reversed_ranking(self):
        time = np.arange(1.0, 21.0)
        event = np.ones(20, bool)
        self.assertEqual(harrell_c(-time, time, event), 1.0)   # earlier cancer = higher risk
        self.assertEqual(harrell_c(time, time, event), 0.0)
        self.assertEqual(harrell_c(np.zeros(20), time, event), 0.5)

    def test_no_events_is_nan(self):
        eta, time = np.arange(5.0), np.arange(5.0)
        self.assertTrue(math.isnan(harrell_c(eta, time, np.zeros(5))))
        self.assertTrue(math.isnan(harrell_c_fast(eta, time, np.zeros(5))))

    def test_invariant_to_monotone_transform(self):
        rng = np.random.default_rng(1)
        eta, time, event = random_survival(rng, 300, ties=False)
        self.assertAlmostEqual(harrell_c(eta, time, event), harrell_c(np.exp(eta) * 3 + 1, time, event), places=12)


class CoxLoss(unittest.TestCase):
    def test_matches_breslow_definition(self):
        rng = np.random.default_rng(2)
        for trial in range(100):
            eta, time, event = random_survival(rng, int(rng.integers(3, 50)), ties=trial % 2 == 0)
            if not event.any():
                continue
            got = float(cox_loss(torch.tensor(eta), torch.tensor(time), torch.tensor(event, dtype=torch.float32)))
            self.assertAlmostEqual(got, cox_reference(eta, time, event), places=5)

    def test_no_events_gives_zero_with_gradient(self):
        eta = torch.randn(6, requires_grad=True)
        loss = cox_loss(eta, torch.arange(6.0), torch.zeros(6))
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(torch.all(eta.grad == 0))

    def test_constant_score_baseline(self):
        """eta = 0 gives mean log(risk-set size) per event: the val_loss_null that S4 logs."""
        time = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
        event = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0])
        expected = (math.log(2) + math.log(4) + math.log(5)) / 3
        self.assertAlmostEqual(float(cox_loss(torch.zeros(5), time, event)), expected, places=6)


class PairedDeltaC(unittest.TestCase):
    def test_paired_delta(self):
        from lungcancer.evaluation.s5_evaluate import paired_delta
        rng = np.random.default_rng(3)
        eta, time, event = random_survival(rng, 400, ties=False)
        df = pd.DataFrame({"eta": eta, "eta_other": eta + rng.normal(size=400), "time": time, "event": event})
        res = paired_delta(df, 200, np.random.default_rng(0))
        expected = harrell_c(df.eta, time, event) - harrell_c(df.eta_other, time, event)
        self.assertAlmostEqual(res["delta_c"], expected, places=12)
        self.assertLessEqual(res["d_lo"], res["delta_c"])
        self.assertGreaterEqual(res["d_hi"], res["delta_c"])
        same = paired_delta(df.assign(eta_other=df.eta), 50, np.random.default_rng(0))
        self.assertEqual((same["delta_c"], same["d_lo"], same["d_hi"], same["p_boot"]), (0.0, 0.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
