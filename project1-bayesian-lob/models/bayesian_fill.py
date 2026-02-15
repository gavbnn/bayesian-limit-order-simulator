"""
Bayesian fill probability model using Beta-Binomial conjugate updating.

Core idea: we model the fill probability p for a limit order as a Beta-distributed
random variable, and update our belief each time we observe a fill or no-fill outcome.

    Prior:     p ~ Beta(α₀, β₀)
    Likelihood: X | p ~ Bernoulli(p)   (X=1 if filled, X=0 if not)
    Posterior:  p | X ~ Beta(α₀ + X, β₀ + (1-X))

To handle non-stationarity (fill rates change with market conditions), we apply
exponential forgetting:

    α_t = γ * α_{t-1} + X_t
    β_t = γ * β_{t-1} + (1 - X_t)

where γ ∈ (0,1) is the decay factor. This discounts old observations exponentially,
giving more weight to recent data.

Feature conditioning: we maintain separate Beta posteriors for discretized
buckets of (queue_position, spread, order_flow_imbalance, time_in_queue),
allowing the model to learn fill probabilities conditional on market state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import beta as beta_dist


@dataclass
class BetaPosterior:
    """A single Beta distribution posterior for fill probability."""
    alpha: float = 1.0
    beta: float = 1.0

    @property
    def mean(self) -> float:
        """E[p] = α / (α + β)"""
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        """Var[p] = αβ / ((α+β)²(α+β+1))"""
        ab = self.alpha + self.beta
        return (self.alpha * self.beta) / (ab * ab * (ab + 1))

    @property
    def std(self) -> float:
        return np.sqrt(self.variance)

    @property
    def effective_samples(self) -> float:
        """Effective sample size = α + β - 2 (subtracting prior)."""
        return self.alpha + self.beta - 2.0

    def pdf(self, x: np.ndarray) -> np.ndarray:
        """Evaluate posterior PDF at points x."""
        return beta_dist.pdf(x, self.alpha, self.beta)

    def credible_interval(self, level: float = 0.95) -> Tuple[float, float]:
        """Compute symmetric credible interval."""
        tail = (1.0 - level) / 2.0
        lo = beta_dist.ppf(tail, self.alpha, self.beta)
        hi = beta_dist.ppf(1.0 - tail, self.alpha, self.beta)
        return (float(lo), float(hi))


@dataclass
class FillObservation:
    """A single observation of fill/no-fill with associated features."""
    filled: bool
    queue_position: int
    spread: float
    order_flow_imbalance: float
    time_in_queue: float
    timestamp: float


class BayesianFillModel:
    """
    Bayesian fill probability estimator with feature conditioning.

    Maintains a grid of Beta posteriors indexed by discretized feature buckets:
        (queue_position_bin, spread_bin, imbalance_bin, time_bin)

    Each bucket has its own independent Beta posterior that gets updated
    only with observations falling into that bucket.

    The decay factor γ implements exponential forgetting: before each update,
    existing counts are scaled by γ, gradually discounting old data.
    """

    def __init__(self, prior_alpha: float = 1.0, prior_beta: float = 1.0,
                 decay_factor: float = 0.995, num_bins: int = 5) -> None:
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.decay = decay_factor
        self.num_bins = num_bins

        # Bin edges for feature discretization
        self.queue_bins = np.array([0, 5, 20, 50, 100, np.inf])
        self.spread_bins = np.array([0.0, 0.01, 0.02, 0.05, 0.10, np.inf])
        self.imbalance_bins = np.linspace(-1.0, 1.0, num_bins + 1)
        self.time_bins = np.array([0, 5, 15, 30, 60, np.inf])

        # Posterior grid: tuple of bin indices → BetaPosterior
        self.posteriors: Dict[Tuple[int, ...], BetaPosterior] = {}

        # Global (unconditional) posterior for fallback
        self.global_posterior = BetaPosterior(prior_alpha, prior_beta)

        # History for analysis
        self.observation_history: List[FillObservation] = []
        self.posterior_history: List[Tuple[float, float, float]] = []  # (time, mean, std)

    def _discretize(self, queue_pos: int, spread: float,
                    imbalance: float, time_in_queue: float) -> Tuple[int, ...]:
        """Map continuous features to bin indices."""
        q_bin = int(np.searchsorted(self.queue_bins, queue_pos, side='right') - 1)
        s_bin = int(np.searchsorted(self.spread_bins, spread, side='right') - 1)
        i_bin = int(np.clip(np.searchsorted(self.imbalance_bins, imbalance, side='right') - 1,
                            0, self.num_bins - 1))
        t_bin = int(np.searchsorted(self.time_bins, time_in_queue, side='right') - 1)
        return (q_bin, s_bin, i_bin, t_bin)

    def _get_posterior(self, key: Tuple[int, ...]) -> BetaPosterior:
        """Get or create posterior for a feature bucket."""
        if key not in self.posteriors:
            self.posteriors[key] = BetaPosterior(self.prior_alpha, self.prior_beta)
        return self.posteriors[key]

    def update(self, observation: FillObservation) -> None:
        """
        Update the model with a new fill/no-fill observation.

        Steps:
            1. Apply exponential decay to existing posterior (forgetting)
            2. Add new observation to the appropriate bucket
            3. Update global posterior as well
        """
        self.observation_history.append(observation)

        key = self._discretize(observation.queue_position, observation.spread,
                               observation.order_flow_imbalance,
                               observation.time_in_queue)

        posterior = self._get_posterior(key)

        # Exponential forgetting: scale existing counts toward prior
        posterior.alpha = self.decay * posterior.alpha
        posterior.beta = self.decay * posterior.beta

        # Bayesian update
        if observation.filled:
            posterior.alpha += 1.0
        else:
            posterior.beta += 1.0

        # Also update global posterior
        self.global_posterior.alpha = self.decay * self.global_posterior.alpha
        self.global_posterior.beta = self.decay * self.global_posterior.beta
        if observation.filled:
            self.global_posterior.alpha += 1.0
        else:
            self.global_posterior.beta += 1.0

        # Record history
        self.posterior_history.append((
            observation.timestamp,
            self.global_posterior.mean,
            self.global_posterior.std,
        ))

    def predict_fill_probability(self, queue_position: int, spread: float,
                                 order_flow_imbalance: float,
                                 time_in_queue: float) -> float:
        """
        Predict fill probability given current market features.

        Uses the bucket-specific posterior if it has enough data,
        otherwise falls back to the global posterior.
        """
        key = self._discretize(queue_position, spread,
                               order_flow_imbalance, time_in_queue)

        if key in self.posteriors:
            posterior = self.posteriors[key]
            # Use bucket posterior if it has meaningful data
            if posterior.effective_samples >= 5.0:
                return posterior.mean

        # Fallback: weighted average of bucket and global
        if key in self.posteriors:
            bucket = self.posteriors[key]
            weight = min(1.0, bucket.effective_samples / 20.0)
            return weight * bucket.mean + (1 - weight) * self.global_posterior.mean

        return self.global_posterior.mean

    def predict_with_uncertainty(self, queue_position: int, spread: float,
                                 order_flow_imbalance: float,
                                 time_in_queue: float) -> Tuple[float, float, Tuple[float, float]]:
        """
        Predict fill probability with uncertainty estimates.

        Returns:
            (mean, std, (ci_low, ci_high)) — point estimate, standard deviation,
            and 95% credible interval.
        """
        key = self._discretize(queue_position, spread,
                               order_flow_imbalance, time_in_queue)

        posterior = self._get_posterior(key)
        if posterior.effective_samples < 5.0:
            posterior = self.global_posterior

        return posterior.mean, posterior.std, posterior.credible_interval(0.95)

    def get_posterior_for_features(self, queue_position: int, spread: float,
                                   order_flow_imbalance: float,
                                   time_in_queue: float) -> BetaPosterior:
        """Get the raw posterior for given features."""
        key = self._discretize(queue_position, spread,
                               order_flow_imbalance, time_in_queue)
        return self._get_posterior(key)

    def reset(self) -> None:
        """Reset all posteriors to prior."""
        self.posteriors.clear()
        self.global_posterior = BetaPosterior(self.prior_alpha, self.prior_beta)
        self.observation_history.clear()
        self.posterior_history.clear()
