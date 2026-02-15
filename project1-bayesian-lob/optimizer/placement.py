"""
EV-maximizing limit order placement optimizer.

Given Bayesian fill probability estimates at each candidate price level,
computes the expected value of placing a limit order at each level and
selects the one with maximum EV.

Expected value decomposition:

    EV(price) = P(fill|price) × E[profit|fill, price]
              - (1 - P(fill|price)) × opportunity_cost

where:
    E[profit|fill, price] = mid_price - price   (for a buy limit order)
                          = price - mid_price   (for a sell limit order)

    opportunity_cost = cost_per_second × expected_wait_time × P(no fill)

The optimizer searches over discrete price levels and returns the
EV-maximizing placement.

Trade-off: aggressive placement (near mid) → high P(fill), low profit per fill
           passive placement (far from mid) → low P(fill), high profit per fill
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from models.bayesian_fill import BayesianFillModel
from simulator.order_book import LimitOrderBook, Side


@dataclass
class PlacementCandidate:
    """A candidate price level with its EV decomposition."""
    price: float
    side: Side
    fill_probability: float
    expected_profit_if_fill: float
    opportunity_cost: float
    expected_value: float
    queue_position: int
    spread: float


@dataclass
class PlacementDecision:
    """The optimizer's recommended placement."""
    best_candidate: Optional[PlacementCandidate]
    all_candidates: List[PlacementCandidate]
    mid_price: float
    timestamp: float


class PlacementOptimizer:
    """
    Searches over price levels to find the EV-maximizing limit order placement.

    For each candidate level:
        1. Estimate queue position (from current book depth)
        2. Query Bayesian model for P(fill)
        3. Compute E[profit|fill] = distance from mid
        4. Compute opportunity cost
        5. EV = P(fill) * profit - (1-P(fill)) * opp_cost
    """

    def __init__(self, fill_model: BayesianFillModel,
                 opportunity_cost_per_second: float = 0.001,
                 max_wait_time: float = 60.0,
                 num_levels: int = 10) -> None:
        self.fill_model = fill_model
        self.opp_cost_rate = opportunity_cost_per_second
        self.max_wait = max_wait_time
        self.num_levels = num_levels

    def optimize(self, book: LimitOrderBook, side: Side,
                 timestamp: float, size: int = 1) -> PlacementDecision:
        """
        Find the optimal price level for a limit order.

        Args:
            book: current order book state
            side: Side.BID (buy) or Side.ASK (sell)
            timestamp: current simulation time
            size: order size

        Returns:
            PlacementDecision with the best candidate and all evaluated levels
        """
        mid = book.mid_price
        if mid is None:
            return PlacementDecision(None, [], 100.0, timestamp)

        spread = book.spread or book.tick_size
        imbalance = book.order_flow_imbalance()
        candidates: List[PlacementCandidate] = []

        for offset in range(1, self.num_levels + 1):
            if side == Side.BID:
                price = book._round_price(mid - offset * book.tick_size)
                profit_if_fill = mid - price  # capturing spread
            else:
                price = book._round_price(mid + offset * book.tick_size)
                profit_if_fill = price - mid

            # Estimate queue position from current book depth
            levels = book.bids if side == Side.BID else book.asks
            if price in levels:
                queue_pos = levels[price].total_quantity
            else:
                queue_pos = 0

            # Query Bayesian model for fill probability
            p_fill = self.fill_model.predict_fill_probability(
                queue_position=queue_pos,
                spread=spread,
                order_flow_imbalance=imbalance,
                time_in_queue=0.0,  # new order, no time yet
            )

            # Opportunity cost: cost of waiting and not getting filled
            # Higher for aggressive traders, lower for patient ones
            opp_cost = self.opp_cost_rate * self.max_wait * (1.0 - p_fill)

            # Expected value
            ev = p_fill * profit_if_fill - (1.0 - p_fill) * opp_cost

            candidates.append(PlacementCandidate(
                price=price,
                side=side,
                fill_probability=p_fill,
                expected_profit_if_fill=profit_if_fill,
                opportunity_cost=opp_cost,
                expected_value=ev,
                queue_position=queue_pos,
                spread=spread,
            ))

        # Select maximum EV candidate
        if candidates:
            best = max(candidates, key=lambda c: c.expected_value)
        else:
            best = None

        return PlacementDecision(
            best_candidate=best,
            all_candidates=candidates,
            mid_price=mid,
            timestamp=timestamp,
        )

    def compute_ev_surface(self, book: LimitOrderBook, side: Side,
                           timestamp: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute EV across all candidate price levels for visualization.

        Returns:
            (prices, evs) — arrays of prices and corresponding expected values
        """
        decision = self.optimize(book, side, timestamp)
        prices = np.array([c.price for c in decision.all_candidates])
        evs = np.array([c.expected_value for c in decision.all_candidates])
        return prices, evs
