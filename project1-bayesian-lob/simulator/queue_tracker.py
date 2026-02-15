"""
Queue position tracker using a birth-death process model.

When a limit order is placed at a price level, its queue position evolves as:
    - Births: new limit orders arrive *ahead* in the queue (position worsens)
    - Deaths: orders ahead get filled or cancelled (position improves)

The queue position Q(t) follows a continuous-time birth-death chain:
    Q(t+dt) = Q(t) + arrivals(dt) - departures(dt)

where:
    arrivals ~ Poisson(λ_birth * dt)    [new orders joining ahead]
    departures ~ Poisson(λ_death * dt)  [fills + cancels ahead]

The fill probability is intimately linked to queue position:
    P(fill in dt | Q=q) ≈ (market_order_rate * dt) * I(q == 0)

i.e., the order fills only when it reaches the front of the queue.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class QueueState:
    """Snapshot of an order's queue position at a point in time."""
    order_id: int
    price: float
    initial_position: int
    current_position: int
    time_in_queue: float
    arrivals_ahead: int = 0   # cumulative births ahead
    departures_ahead: int = 0 # cumulative deaths ahead


class QueuePositionTracker:
    """
    Tracks queue position evolution for monitored orders.

    Models the queue as a birth-death process. The tracker is updated
    each simulation step with observed arrivals and departures at each
    price level, and it maintains the evolving position for each tracked order.

    Key insight: we don't need to simulate every order — we only track
    the queue position of *our* orders (the ones we placed via the optimizer).
    """

    def __init__(self, arrival_rate: float = 2.0,
                 departure_rate: float = 1.5,
                 seed: int = 42) -> None:
        """
        Args:
            arrival_rate: λ_birth — rate of new orders joining queue ahead
            departure_rate: λ_death — rate of orders leaving queue ahead
        """
        self.arrival_rate = arrival_rate
        self.departure_rate = departure_rate
        self.rng = np.random.default_rng(seed)
        self.tracked: Dict[int, QueueState] = {}  # order_id → QueueState

    def start_tracking(self, order_id: int, price: float,
                       initial_position: int, timestamp: float) -> None:
        """Begin tracking queue position for an order."""
        self.tracked[order_id] = QueueState(
            order_id=order_id,
            price=price,
            initial_position=initial_position,
            current_position=initial_position,
            time_in_queue=0.0,
        )

    def stop_tracking(self, order_id: int) -> Optional[QueueState]:
        """Stop tracking an order and return its final state."""
        return self.tracked.pop(order_id, None)

    def update(self, dt: float, level_events: Optional[Dict[float, Tuple[int, int]]] = None) -> None:
        """
        Advance all tracked positions by dt seconds.

        Args:
            dt: time step
            level_events: optional dict of {price: (arrivals, departures)} from
                         actual LOB observations. If None, uses stochastic model.
        """
        for oid, state in list(self.tracked.items()):
            state.time_in_queue += dt

            if level_events and state.price in level_events:
                arrivals, departures = level_events[state.price]
            else:
                # Stochastic birth-death simulation
                arrivals = self.rng.poisson(self.arrival_rate * dt)
                departures = self.rng.poisson(self.departure_rate * dt)

            state.arrivals_ahead += arrivals
            state.departures_ahead += departures

            # Net change: position increases with arrivals ahead, decreases with departures
            # But arrivals go *behind* us (FIFO), so they don't change our position!
            # Only departures (fills/cancels of orders AHEAD) improve our position.
            state.current_position = max(0, state.current_position - departures)

    def update_from_lob(self, order_id: int, new_position: int) -> None:
        """Directly update position from LOB observation (ground truth)."""
        if order_id in self.tracked:
            self.tracked[order_id].current_position = new_position

    def get_position(self, order_id: int) -> Optional[int]:
        """Get current queue position for a tracked order."""
        state = self.tracked.get(order_id)
        return state.current_position if state else None

    def get_state(self, order_id: int) -> Optional[QueueState]:
        """Get full queue state for a tracked order."""
        return self.tracked.get(order_id)

    def get_all_states(self) -> List[QueueState]:
        """Get all currently tracked queue states."""
        return list(self.tracked.values())

    def estimated_fill_time(self, order_id: int) -> Optional[float]:
        """
        Estimate expected time to fill based on current queue position
        and departure rate.

        Under the birth-death model with only departures mattering:
            E[T_fill | Q=q] = q / λ_death

        This is a rough approximation assuming constant rates.
        """
        state = self.tracked.get(order_id)
        if state is None:
            return None
        if state.current_position == 0:
            return 0.0
        if self.departure_rate <= 0:
            return float('inf')
        return state.current_position / self.departure_rate

    def theoretical_fill_probability(self, queue_position: int,
                                     horizon: float) -> float:
        """
        Compute P(fill within horizon | starting position q).

        Under a pure death process (ignoring births for tractability):
            Time to drain q positions ~ Gamma(q, λ_death)
            P(fill) = P(Gamma(q, λ_death) ≤ horizon)

        This uses the CDF of the Gamma distribution.
        """
        from scipy.stats import gamma as gamma_dist

        if queue_position == 0:
            return 1.0
        if self.departure_rate <= 0:
            return 0.0

        # Gamma(shape=q, rate=λ) → scale = 1/λ
        return float(gamma_dist.cdf(horizon, a=queue_position,
                                     scale=1.0 / self.departure_rate))
