# Adaptive Limit Order Simulator with Bayesian Fill Probability

A from-scratch simulation of limit order book microstructure, combining Bayesian online learning with optimal order placement to maximize expected value per trade.

## Overview

This project simulates a realistic limit order book environment and builds an adaptive trading strategy that:

1. **Generates synthetic order flow** using inhomogeneous Poisson processes with mean-reverting intensities
2. **Tracks queue position** via birth-death process modeling
3. **Learns fill probabilities online** using Beta-Binomial conjugate Bayesian updating with exponential forgetting
4. **Optimizes order placement** by maximizing expected value across candidate price levels
5. **Backtests the full strategy** with detailed PnL attribution

## Mathematical Foundation

### Order Flow Model

Order arrivals follow inhomogeneous Poisson processes with Ornstein-Uhlenbeck intensities:

$$d\lambda(t) = \kappa(\bar{\lambda} - \lambda(t))dt + \sigma \, dW(t)$$

Three independent streams (market orders, limit orders, cancellations) with separate buy/sell intensities capture asymmetric order flow dynamics.

### Queue Position Model

An order's queue position evolves as a birth-death process:

$$Q(t+dt) = Q(t) - \text{departures}(dt)$$

where departures (fills + cancellations of orders ahead) follow $\text{Poisson}(\lambda_{\text{death}} \cdot dt)$. The time-to-fill follows a Gamma distribution: $T_{\text{fill}} \sim \text{Gamma}(Q_0, \lambda_{\text{death}})$.

### Bayesian Fill Probability

Fill probability is modeled as a Beta-distributed random variable with conjugate updating:

$$\text{Prior: } p \sim \text{Beta}(\alpha_0, \beta_0)$$
$$\text{Posterior: } p \mid X \sim \text{Beta}(\alpha_0 + X, \beta_0 + (1 - X))$$

**Exponential forgetting** handles non-stationarity:

$$\alpha_t = \gamma \cdot \alpha_{t-1} + X_t, \quad \beta_t = \gamma \cdot \beta_{t-1} + (1 - X_t)$$

where $\gamma \in (0,1)$ discounts old observations. Feature conditioning uses discretized buckets of (queue position, spread, order flow imbalance, time-in-queue).

### Placement Optimization

The optimizer maximizes expected value over candidate price levels:

$$\text{EV}(\text{price}) = P(\text{fill}) \times E[\text{profit} \mid \text{fill}] - (1 - P(\text{fill})) \times \text{opportunity\_cost}$$

This captures the fundamental **aggressiveness trade-off**: prices closer to mid have higher fill probability but lower profit per fill.

## Architecture

```
OrderFlowGenerator (Poisson) ──→ LimitOrderBook
                                      │
                                      ├──→ QueuePositionTracker
                                      │
                                      ├──→ BayesianFillModel (online learning)
                                      │          │
                                      │          ▼
                                      ├──→ PlacementOptimizer (EV-maximizing)
                                      │
                                      └──→ BacktestEngine (PnL attribution)
                                                 │
                                                 ▼
                                            Visualizer (analysis plots)
```

## Project Structure

```
project1-bayesian-lob/
├── README.md
├── requirements.txt
├── config.py              # Centralized configuration
├── main.py                # Full demo pipeline
├── simulator/
│   ├── order_book.py      # Two-sided LOB with price-time priority
│   ├── order_flow.py      # Poisson order flow with OU intensities
│   └── queue_tracker.py   # Birth-death queue position model
├── models/
│   └── bayesian_fill.py   # Beta-Binomial online Bayesian estimator
├── optimizer/
│   └── placement.py       # EV-maximizing placement search
├── backtest/
│   └── engine.py          # Full backtest with PnL attribution
├── analysis/
│   └── visualize.py       # Publication-quality analysis plots
└── tests/
    ├── test_order_book.py
    └── test_bayesian_fill.py
```

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full demo
python main.py

# Run tests
python -m pytest tests/ -v
```

The demo runs a 10-minute simulated trading session and outputs:
- Backtest summary statistics
- Bayesian model state
- Analysis plots in `figures/`

## Generated Plots

| Plot | Description |
|------|-------------|
| `pnl_curve.png` | Cumulative PnL over time |
| `fill_probability.png` | Bayesian fill probability with uncertainty bands |
| `pnl_attribution.png` | PnL decomposition (spread capture, adverse selection, opportunity cost) |
| `mid_price_fills.png` | Mid-price path with buy/sell fill markers |
| `posterior_evolution.png` | Beta posterior PDF at multiple time snapshots |
| `ev_surface.png` | Expected value across price levels for buy/sell sides |
| `queue_distribution.png` | Distribution of time-to-fill |

## Modeling Assumptions

1. **Poisson arrivals**: Order flow follows independent Poisson processes. In reality, order arrivals exhibit clustering (Hawkes processes) and serial correlation.
2. **Symmetric initial book**: The book starts with equal depth on both sides. Real books are typically asymmetric.
3. **No permanent price impact**: Market orders move the mid-price only through mechanical depletion of depth, not via information effects.
4. **Independent cancellations**: Cancellation targets are chosen uniformly at random. In practice, cancellations cluster at certain price levels.
5. **Single-asset, single-exchange**: No cross-asset correlations or venue fragmentation.
6. **Geometric order sizes**: Sizes follow a geometric distribution. Empirical size distributions are typically more heavy-tailed.

## Failure Modes

- **Thin book conditions**: When depth is exhausted on one side, the optimizer may place orders that immediately cross the spread, leading to adverse selection.
- **Intensity process divergence**: With high volatility and low mean-reversion, the OU intensity can spike, causing unrealistic event bursts. The reflecting barrier at $\lambda_{\min}$ mitigates downside but not upside.
- **Bayesian cold start**: With few observations, the model falls back to a uniform prior, which may misguide initial placements.
- **Feature bucket sparsity**: With many feature bins, some buckets may have very few observations, leading to noisy estimates. The model handles this via global posterior fallback.

## Risk Considerations

- **Adverse selection**: In a real market, limit orders are adversely selected — they tend to get filled when the market moves against you. This simulator captures this through mid-price movements post-fill.
- **Latency**: The simulation uses instantaneous placement. Real strategies face latency risk where the book changes between decision and execution.
- **Model risk**: The Beta-Binomial model is a simplification. Fill probability depends on complex, non-stationary dynamics that a parametric model cannot fully capture.
- **Overfitting**: The decay factor must be tuned carefully — too fast forgetting loses statistical power, too slow fails to adapt to regime changes.

## Dependencies

- Python 3.9+
- NumPy ≥ 1.24
- SciPy ≥ 1.10
- Matplotlib ≥ 3.7
