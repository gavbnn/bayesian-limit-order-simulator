"""
Order flow generator using Poisson arrival processes.

Models three independent streams of order arrivals:
    1. Market orders (aggressive) — consume liquidity
    2. Limit orders (passive) — provide liquidity
    3. Cancellations — remove resting liquidity

Each stream has a time-varying intensity modeled as an Ornstein-Uhlenbeck
(mean-reverting) process:

    dλ(t) = κ(λ̄ - λ(t))dt + σ dW(t)

where κ is mean-reversion speed, λ̄ is long-run intensity, σ is volatility.

Events are generated via thinning (Lewis-Shedler algorithm) for the
inhomogeneous Poisson process.

Buy and sell arrivals are modeled separately with correlated but independent
intensity processes to capture asymmetric order flow.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from .order_book import LimitOrderBook, Side


class EventType(Enum):
    MARKET_ORDER = "market_order"
    LIMIT_ORDER = "limit_order"
    CANCELLATION = "cancellation"


@dataclass
class OrderEvent:
    """A single order flow event."""
    timestamp: float
    event_type: EventType
    side: Side
    price: float    # relevant for limit orders; 0 for market/cancel
    size: int
    target_order_id: Optional[int] = None  # for cancellations


class IntensityProcess:
    """
    Ornstein-Uhlenbeck intensity process for inhomogeneous Poisson arrivals.

    The intensity λ(t) follows:
        dλ = κ(λ̄ - λ)dt + σ dW

    Discretized via Euler-Maruyama with a reflecting barrier at λ_min > 0
    to keep intensity positive.
    """

    def __init__(self, base_intensity: float, mean_reversion: float,
                 volatility: float, rng: np.random.Generator,
                 min_intensity: float = 0.05) -> None:
        self.base = base_intensity
        self.kappa = mean_reversion
        self.sigma = volatility
        self.rng = rng
        self.min_intensity = min_intensity
        self.current = base_intensity

    def step(self, dt: float) -> float:
        """Advance intensity by dt seconds, return new value."""
        dW = self.rng.normal(0, np.sqrt(dt))
        self.current += self.kappa * (self.base - self.current) * dt + self.sigma * dW
        self.current = max(self.current, self.min_intensity)
        return self.current

    def reset(self) -> None:
        self.current = self.base


class OrderFlowGenerator:
    """
    Generates a stream of order events using inhomogeneous Poisson processes.

    Maintains separate intensity processes for:
        - Buy market orders / Sell market orders
        - Buy limit orders / Sell limit orders
        - Buy cancellations / Sell cancellations

    Uses the thinning algorithm: propose events at the max possible rate,
    accept with probability λ(t)/λ_max.
    """

    def __init__(self, market_intensity: float = 1.0,
                 limit_intensity: float = 3.0,
                 cancel_intensity: float = 1.5,
                 mean_reversion: float = 0.1,
                 volatility: float = 0.3,
                 order_size_mean: int = 10,
                 seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.order_size_mean = order_size_mean

        # Separate intensity processes for buy/sell of each type
        self.market_buy = IntensityProcess(market_intensity, mean_reversion,
                                           volatility, self.rng)
        self.market_sell = IntensityProcess(market_intensity, mean_reversion,
                                            volatility, self.rng)
        self.limit_buy = IntensityProcess(limit_intensity, mean_reversion,
                                          volatility, self.rng)
        self.limit_sell = IntensityProcess(limit_intensity, mean_reversion,
                                           volatility, self.rng)
        self.cancel_buy = IntensityProcess(cancel_intensity, mean_reversion,
                                           volatility, self.rng)
        self.cancel_sell = IntensityProcess(cancel_intensity, mean_reversion,
                                            volatility, self.rng)
        self._all_processes = [
            self.market_buy, self.market_sell,
            self.limit_buy, self.limit_sell,
            self.cancel_buy, self.cancel_sell,
        ]

    def _random_size(self) -> int:
        """Draw order size from geometric distribution (min 1)."""
        return max(1, int(self.rng.geometric(1.0 / self.order_size_mean)))

    def _random_limit_price(self, book: LimitOrderBook, side: Side) -> float:
        """
        Generate a limit order price near the current best bid/ask.

        Places orders within a few ticks of the top of book, with exponentially
        decaying probability further from the spread.
        """
        mid = book.mid_price
        if mid is None:
            mid = 100.0
        # Distance from mid follows exponential(mean=3 ticks)
        offset_ticks = max(1, int(self.rng.exponential(3.0)))
        if side == Side.BID:
            return book._round_price(mid - offset_ticks * book.tick_size)
        else:
            return book._round_price(mid + offset_ticks * book.tick_size)

    def _pick_cancel_target(self, book: LimitOrderBook, side: Side) -> Optional[int]:
        """Pick a random resting order to cancel from the given side."""
        levels = book.bids if side == Side.BID else book.asks
        candidates: List[int] = []
        for level in levels.values():
            for order in level.orders:
                if not order.filled and not order.cancelled:
                    candidates.append(order.order_id)
        if not candidates:
            return None
        return int(self.rng.choice(candidates))

    def generate_events(self, book: LimitOrderBook, t_start: float,
                        t_end: float, dt: float = 0.01) -> List[OrderEvent]:
        """
        Generate order flow events in [t_start, t_end] using thinning.

        Args:
            book: current order book state (used for price generation)
            t_start: start time
            t_end: end time
            dt: time step for intensity updates and event generation

        Returns:
            Chronologically sorted list of OrderEvent objects
        """
        events: List[OrderEvent] = []
        t = t_start

        while t < t_end:
            # Update all intensity processes
            for proc in self._all_processes:
                proc.step(dt)

            # Compute total intensity for thinning upper bound
            intensities = [p.current for p in self._all_processes]
            total_intensity = sum(intensities)

            # Probability of at least one event in this dt interval
            # For small dt: P(event) ≈ λ_total * dt
            p_event = min(1.0, total_intensity * dt)

            if self.rng.random() < p_event:
                # Accept: choose which stream generated the event
                probs = np.array(intensities) / total_intensity
                stream_idx = self.rng.choice(len(intensities), p=probs)

                # Map stream index to (EventType, Side)
                stream_map = [
                    (EventType.MARKET_ORDER, Side.BID),
                    (EventType.MARKET_ORDER, Side.ASK),
                    (EventType.LIMIT_ORDER, Side.BID),
                    (EventType.LIMIT_ORDER, Side.ASK),
                    (EventType.CANCELLATION, Side.BID),
                    (EventType.CANCELLATION, Side.ASK),
                ]
                event_type, side = stream_map[stream_idx]
                size = self._random_size()

                if event_type == EventType.LIMIT_ORDER:
                    price = self._random_limit_price(book, side)
                    events.append(OrderEvent(t, event_type, side, price, size))
                elif event_type == EventType.MARKET_ORDER:
                    events.append(OrderEvent(t, event_type, side, 0.0, size))
                elif event_type == EventType.CANCELLATION:
                    target = self._pick_cancel_target(book, side)
                    if target is not None:
                        events.append(OrderEvent(t, event_type, side, 0.0, 0, target))

            t += dt

        events.sort(key=lambda e: e.timestamp)
        return events

    def reset(self) -> None:
        """Reset all intensity processes to base values."""
        for proc in self._all_processes:
            proc.reset()
