"""
Visualization suite for backtest analysis.

Generates publication-quality plots for:
    1. Fill probability evolution (Bayesian posterior over time)
    2. Cumulative PnL curve with attribution
    3. Queue position distribution
    4. EV surface across price levels
    5. Bayesian posterior PDF evolution
    6. Mid-price path with fill markers
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

from backtest.engine import BacktestResult
from models.bayesian_fill import BayesianFillModel
from optimizer.placement import PlacementOptimizer
from simulator.order_book import LimitOrderBook, Side


class Visualizer:
    """Generate all analysis plots from a backtest result."""

    def __init__(self, figdir: str = "figures", dpi: int = 150) -> None:
        self.figdir = figdir
        self.dpi = dpi
        os.makedirs(figdir, exist_ok=True)
        plt.style.use('seaborn-v0_8-whitegrid')

    def plot_all(self, result: BacktestResult,
                 fill_model: Optional[BayesianFillModel] = None,
                 optimizer: Optional[PlacementOptimizer] = None,
                 book: Optional[LimitOrderBook] = None) -> List[str]:
        """Generate all plots. Returns list of saved file paths."""
        paths = []
        paths.append(self.plot_pnl_curve(result))
        paths.append(self.plot_fill_probability_evolution(result))
        paths.append(self.plot_pnl_attribution(result))
        paths.append(self.plot_mid_price_with_fills(result))

        if fill_model:
            paths.append(self.plot_posterior_evolution(fill_model))

        if optimizer and book:
            paths.append(self.plot_ev_surface(optimizer, book, result.duration))

        paths.append(self.plot_queue_position_distribution(result))
        return paths

    def plot_pnl_curve(self, result: BacktestResult) -> str:
        """Plot cumulative PnL over time."""
        fig, ax = plt.subplots(figsize=(12, 5))
        times = [t for t, _ in result.pnl_curve]
        pnl = [p for _, p in result.pnl_curve]

        ax.plot(times, pnl, color='#2196F3', linewidth=1.5, label='Cumulative PnL')
        ax.fill_between(times, 0, pnl, alpha=0.15, color='#2196F3')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

        # Mark fills
        for fill in result.fills:
            color = '#4CAF50' if fill.net_pnl > 0 else '#F44336'
            ax.axvline(x=fill.fill_time, color=color, alpha=0.15, linewidth=0.5)

        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Cumulative PnL')
        ax.set_title('Cumulative PnL — Adaptive Limit Order Strategy')
        ax.legend()
        path = os.path.join(self.figdir, 'pnl_curve.png')
        fig.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_fill_probability_evolution(self, result: BacktestResult) -> str:
        """Plot Bayesian fill probability estimate over time with uncertainty."""
        fig, ax = plt.subplots(figsize=(12, 5))

        if not result.fill_prob_history:
            ax.text(0.5, 0.5, 'No fill probability data', ha='center',
                    va='center', transform=ax.transAxes)
        else:
            times = [t for t, _, _ in result.fill_prob_history]
            means = [m for _, m, _ in result.fill_prob_history]
            stds = [s for _, _, s in result.fill_prob_history]

            means = np.array(means)
            stds = np.array(stds)

            ax.plot(times, means, color='#9C27B0', linewidth=1.5,
                    label='P(fill) posterior mean')
            ax.fill_between(times, means - 2 * stds, means + 2 * stds,
                            alpha=0.2, color='#9C27B0', label='±2σ credible band')

        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Fill Probability')
        ax.set_title('Bayesian Fill Probability — Online Learning')
        ax.set_ylim(0, 1)
        ax.legend()
        path = os.path.join(self.figdir, 'fill_probability.png')
        fig.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_pnl_attribution(self, result: BacktestResult) -> str:
        """Bar chart breaking down PnL into components."""
        fig, ax = plt.subplots(figsize=(8, 5))

        components = ['Spread Capture', 'Adverse Selection', 'Opportunity Cost', 'Net PnL']
        values = [
            result.total_spread_capture,
            -result.total_adverse_selection,
            -result.total_opportunity_cost,
            result.total_pnl,
        ]
        colors = ['#4CAF50', '#F44336', '#FF9800', '#2196F3']

        bars = ax.bar(components, values, color=colors, edgecolor='white', linewidth=1.5)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{val:.4f}', ha='center', va='bottom' if val >= 0 else 'top',
                    fontsize=10, fontweight='bold')

        ax.set_ylabel('PnL')
        ax.set_title('PnL Attribution — Strategy Decomposition')
        path = os.path.join(self.figdir, 'pnl_attribution.png')
        fig.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_mid_price_with_fills(self, result: BacktestResult) -> str:
        """Plot mid-price path with fill markers."""
        fig, ax = plt.subplots(figsize=(12, 5))

        if result.mid_price_path:
            times = [t for t, _ in result.mid_price_path]
            mids = [m for _, m in result.mid_price_path]
            ax.plot(times, mids, color='#607D8B', linewidth=0.8, alpha=0.8,
                    label='Mid Price')

        # Plot fills
        buy_fills = [f for f in result.fills if f.side == Side.BID]
        sell_fills = [f for f in result.fills if f.side == Side.ASK]

        if buy_fills:
            ax.scatter([f.fill_time for f in buy_fills],
                       [f.price for f in buy_fills],
                       marker='^', color='#4CAF50', s=40, zorder=5,
                       label=f'Buy fills ({len(buy_fills)})')
        if sell_fills:
            ax.scatter([f.fill_time for f in sell_fills],
                       [f.price for f in sell_fills],
                       marker='v', color='#F44336', s=40, zorder=5,
                       label=f'Sell fills ({len(sell_fills)})')

        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Price')
        ax.set_title('Mid-Price Path with Order Fills')
        ax.legend()
        path = os.path.join(self.figdir, 'mid_price_fills.png')
        fig.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_posterior_evolution(self, fill_model: BayesianFillModel) -> str:
        """Plot how the Beta posterior PDF evolves over time."""
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.linspace(0.001, 0.999, 200)

        history = fill_model.observation_history
        if not history:
            ax.text(0.5, 0.5, 'No observations', ha='center',
                    va='center', transform=ax.transAxes)
        else:
            # Show posterior at several time snapshots
            n = len(history)
            snapshots = [0, n // 4, n // 2, 3 * n // 4, n - 1]
            snapshots = sorted(set(max(0, min(s, n - 1)) for s in snapshots))

            # Replay the model to get posteriors at each snapshot
            alpha, beta_val = fill_model.prior_alpha, fill_model.prior_beta
            decay = fill_model.decay
            snapshot_idx = 0

            for i, obs in enumerate(history):
                alpha = decay * alpha + (1.0 if obs.filled else 0.0)
                beta_val = decay * beta_val + (0.0 if obs.filled else 1.0)

                if snapshot_idx < len(snapshots) and i == snapshots[snapshot_idx]:
                    pdf = beta_dist.pdf(x, alpha, beta_val)
                    t_label = f't={obs.timestamp:.0f}s (n={i + 1})'
                    ax.plot(x, pdf, linewidth=2, label=t_label, alpha=0.8)
                    snapshot_idx += 1

            ax.set_xlabel('Fill Probability p')
            ax.set_ylabel('Posterior Density')
            ax.set_title('Bayesian Posterior Evolution — Beta(α, β)')
            ax.legend()

        path = os.path.join(self.figdir, 'posterior_evolution.png')
        fig.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_ev_surface(self, optimizer: PlacementOptimizer,
                        book: LimitOrderBook, timestamp: float) -> str:
        """Plot EV surface across price levels for both sides."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for ax, side, title in zip(axes, [Side.BID, Side.ASK], ['Buy Side', 'Sell Side']):
            decision = optimizer.optimize(book, side, timestamp)
            if decision.all_candidates:
                prices = [c.price for c in decision.all_candidates]
                evs = [c.expected_value for c in decision.all_candidates]
                p_fills = [c.fill_probability for c in decision.all_candidates]

                color_map = plt.cm.RdYlGn  # type: ignore
                colors = [color_map(p) for p in p_fills]

                bars = ax.bar(range(len(prices)), evs, color=colors,
                              edgecolor='white', linewidth=0.8)

                ax.set_xticks(range(len(prices)))
                ax.set_xticklabels([f'{p:.2f}' for p in prices], rotation=45,
                                   fontsize=8)

                # Mark the best
                if decision.best_candidate:
                    best_idx = next(i for i, c in enumerate(decision.all_candidates)
                                    if c.price == decision.best_candidate.price)
                    bars[best_idx].set_edgecolor('#000000')
                    bars[best_idx].set_linewidth(2.5)

            ax.set_xlabel('Price Level')
            ax.set_ylabel('Expected Value')
            ax.set_title(f'EV Surface — {title}')
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

        fig.suptitle('Expected Value by Price Level (color = P(fill))',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(self.figdir, 'ev_surface.png')
        fig.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_queue_position_distribution(self, result: BacktestResult) -> str:
        """Plot distribution of queue positions at fill time."""
        fig, ax = plt.subplots(figsize=(8, 5))

        if result.fills:
            # Use time-in-queue as proxy
            wait_times = [f.fill_time - f.place_time for f in result.fills]

            if wait_times:
                ax.hist(wait_times, bins=20, color='#9C27B0', alpha=0.7,
                        edgecolor='white', linewidth=1.2)
                ax.axvline(np.mean(wait_times), color='#F44336', linestyle='--',
                           linewidth=2, label=f'Mean: {np.mean(wait_times):.1f}s')
                ax.axvline(np.median(wait_times), color='#FF9800', linestyle='--',
                           linewidth=2, label=f'Median: {np.median(wait_times):.1f}s')
                ax.legend()
        else:
            ax.text(0.5, 0.5, 'No fills recorded', ha='center',
                    va='center', transform=ax.transAxes)

        ax.set_xlabel('Time in Queue (seconds)')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of Time-to-Fill')
        path = os.path.join(self.figdir, 'queue_distribution.png')
        fig.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def print_summary(self, result: BacktestResult) -> str:
        """Return a formatted text summary of backtest results."""
        n_fills = len(result.fills)
        lines = [
            "=" * 60,
            "  BACKTEST RESULTS SUMMARY",
            "=" * 60,
            f"  Duration:              {result.duration:.0f}s",
            f"  Rebalance events:      {result.num_rebalances}",
            f"  Total fills:           {n_fills}",
            f"  Unfilled orders:       {result.unfilled_count}",
            f"  Fill rate:             {n_fills / max(1, n_fills + result.unfilled_count):.1%}",
            "",
            "  --- PnL Attribution ---",
            f"  Spread capture:        {result.total_spread_capture:+.6f}",
            f"  Adverse selection:     {-result.total_adverse_selection:+.6f}",
            f"  Opportunity cost:      {-result.total_opportunity_cost:+.6f}",
            f"  Net PnL:              {result.total_pnl:+.6f}",
            "",
        ]

        if n_fills > 0:
            pnls = [f.net_pnl for f in result.fills]
            lines.extend([
                "  --- Per-Fill Stats ---",
                f"  Mean PnL/fill:         {np.mean(pnls):+.6f}",
                f"  Std PnL/fill:          {np.std(pnls):.6f}",
                f"  Win rate:              {sum(1 for p in pnls if p > 0) / n_fills:.1%}",
                f"  Best fill:             {max(pnls):+.6f}",
                f"  Worst fill:            {min(pnls):+.6f}",
            ])

        lines.append("=" * 60)
        return "\n".join(lines)
