"""
Adaptive Limit Order Simulator with Bayesian Fill Probability
=============================================================

Full demo: simulates a limit order book, runs online Bayesian fill
probability estimation, optimizes order placement for maximum EV,
and generates analysis plots.

Usage:
    python main.py
"""
from __future__ import annotations

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DEFAULT_CONFIG, SimulationConfig
from backtest.engine import BacktestEngine
from analysis.visualize import Visualizer


def main() -> None:
    """Run the full simulation pipeline."""
    print("=" * 60)
    print("  Adaptive Limit Order Simulator")
    print("  with Bayesian Fill Probability")
    print("=" * 60)
    print()

    # --- Configuration ---
    config = SimulationConfig(
        seed=42,
        simulation_duration=600.0,   # 10-minute simulation
        rebalance_interval=5.0,
        initial_mid_price=100.0,
        tick_size=0.01,
        num_levels=20,
        initial_depth=20,
        market_order_intensity=2.0,
        limit_order_intensity=2.0,
        cancel_intensity=1.0,
        intensity_mean_reversion=0.1,
        intensity_volatility=0.3,
        order_size_mean=10,
        prior_alpha=1.0,
        prior_beta=1.0,
        decay_factor=0.995,
        opportunity_cost_per_second=0.0005,
        max_wait_time=30.0,
        num_price_levels_to_search=10,
        figure_dir="figures",
    )

    print("[1/4] Running backtest engine...")
    engine = BacktestEngine(config)
    result = engine.run()

    # --- Print summary ---
    print()
    viz = Visualizer(figdir=config.figure_dir, dpi=config.dpi)
    summary = viz.print_summary(result)
    print(summary)

    # --- Generate plots ---
    print()
    print("[2/4] Generating analysis plots...")
    paths = viz.plot_all(
        result,
        fill_model=engine.fill_model,
        optimizer=engine.optimizer,
        book=engine.book,
    )
    for p in paths:
        print(f"  [OK] Saved: {p}")

    print()
    print("[3/4] Bayesian model state:")
    gp = engine.fill_model.global_posterior
    print(f"  Global posterior: Beta(a={gp.alpha:.2f}, b={gp.beta:.2f})")
    print(f"  E[P(fill)] = {gp.mean:.4f}")
    ci = gp.credible_interval(0.95)
    print(f"  95% CI: [{ci[0]:.4f}, {ci[1]:.4f}]")
    print(f"  Feature buckets learned: {len(engine.fill_model.posteriors)}")
    print(f"  Total observations: {len(engine.fill_model.observation_history)}")

    print()
    print("[4/4] Done! Check the 'figures/' directory for plots.")
    print()


if __name__ == "__main__":
    main()
