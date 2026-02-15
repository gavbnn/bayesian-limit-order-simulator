"""Tests for the Bayesian fill probability model."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np
from models.bayesian_fill import BayesianFillModel, BetaPosterior, FillObservation


class TestBetaPosterior(unittest.TestCase):
    """Test the Beta distribution posterior."""

    def test_uniform_prior(self) -> None:
        """Beta(1,1) is uniform on [0,1]."""
        p = BetaPosterior(1.0, 1.0)
        self.assertAlmostEqual(p.mean, 0.5)

    def test_update_increases_mean(self) -> None:
        """Adding successes should increase the mean."""
        p = BetaPosterior(1.0, 1.0)
        p.alpha += 10
        self.assertGreater(p.mean, 0.5)

    def test_credible_interval(self) -> None:
        """CI should bracket the mean."""
        p = BetaPosterior(10.0, 10.0)
        lo, hi = p.credible_interval(0.95)
        self.assertLess(lo, p.mean)
        self.assertGreater(hi, p.mean)

    def test_effective_samples(self) -> None:
        """Effective samples = α + β - 2."""
        p = BetaPosterior(5.0, 3.0)
        self.assertAlmostEqual(p.effective_samples, 6.0)


class TestBayesianFillModel(unittest.TestCase):
    """Test the full Bayesian fill model."""

    def setUp(self) -> None:
        self.model = BayesianFillModel(
            prior_alpha=1.0, prior_beta=1.0,
            decay_factor=0.995, num_bins=5,
        )

    def test_prior_prediction(self) -> None:
        """With no data, prediction should be ~0.5 (uniform prior)."""
        p = self.model.predict_fill_probability(0, 0.01, 0.0, 0.0)
        self.assertAlmostEqual(p, 0.5, places=1)

    def test_learning_high_fill_rate(self) -> None:
        """After many fills, predicted probability should increase."""
        for i in range(50):
            self.model.update(FillObservation(
                filled=True, queue_position=5, spread=0.01,
                order_flow_imbalance=0.0, time_in_queue=10.0,
                timestamp=float(i),
            ))

        p = self.model.predict_fill_probability(5, 0.01, 0.0, 10.0)
        self.assertGreater(p, 0.7)

    def test_learning_low_fill_rate(self) -> None:
        """After many no-fills, predicted probability should decrease."""
        for i in range(50):
            self.model.update(FillObservation(
                filled=False, queue_position=50, spread=0.05,
                order_flow_imbalance=-0.5, time_in_queue=30.0,
                timestamp=float(i),
            ))

        p = self.model.predict_fill_probability(50, 0.05, -0.5, 30.0)
        self.assertLess(p, 0.3)

    def test_decay_factor(self) -> None:
        """Old observations should be discounted by the decay factor."""
        model = BayesianFillModel(prior_alpha=1.0, prior_beta=1.0,
                                  decay_factor=0.9, num_bins=5)

        # Add 20 fills
        for i in range(20):
            model.update(FillObservation(
                filled=True, queue_position=0, spread=0.01,
                order_flow_imbalance=0.0, time_in_queue=1.0,
                timestamp=float(i),
            ))

        p_before = model.global_posterior.mean

        # Then add 20 no-fills
        for i in range(20, 40):
            model.update(FillObservation(
                filled=False, queue_position=0, spread=0.01,
                order_flow_imbalance=0.0, time_in_queue=1.0,
                timestamp=float(i),
            ))

        p_after = model.global_posterior.mean

        # With decay, the old fills should fade and mean should drop
        self.assertLess(p_after, p_before)

    def test_predict_with_uncertainty(self) -> None:
        """Should return mean, std, and credible interval."""
        mean, std, (lo, hi) = self.model.predict_with_uncertainty(5, 0.01, 0.0, 5.0)
        self.assertGreater(std, 0)
        self.assertLess(lo, mean)
        self.assertGreater(hi, mean)

    def test_reset(self) -> None:
        """Reset should clear all learned data."""
        self.model.update(FillObservation(
            filled=True, queue_position=0, spread=0.01,
            order_flow_imbalance=0.0, time_in_queue=1.0, timestamp=0.0,
        ))
        self.model.reset()
        self.assertEqual(len(self.model.observation_history), 0)
        self.assertEqual(len(self.model.posteriors), 0)


if __name__ == "__main__":
    unittest.main()
