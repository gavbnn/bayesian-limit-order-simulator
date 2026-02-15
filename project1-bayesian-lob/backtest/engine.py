"""
Backtest engine for the adaptive limit order strategy.

Runs a full simulation loop:
    1. Initialize order book with synthetic depth
    2. Generate order flow events
    3. At each rebalance interval, use the optimizer to place/replace orders
    4. Process fills, track PnL with attribution

PnL attribution breaks down returns into:
    - Spread capture: profit from buying below mid / selling above mid
    - Adverse selection: loss from mid-price moving against us after fill
    - Opportunity cost: implicit cost of orders that never filled
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import SimulationConfig
from models.bayesian_fill import BayesianFillModel, FillObservation
from optimizer.placement import PlacementOptimizer, PlacementDecision
from simulator.order_book import LimitOrderBook, Order, Side
from simulator.order_flow import OrderFlowGenerator, EventType
from simulator.queue_tracker import QueuePositionTracker


@dataclass
class FillRecord:
    """Record of a filled order with PnL attribution."""
    order_id: int
    side: Side
    price: float
    size: int
    place_time: float
    fill_time: float
    mid_at_place: float
    mid_at_fill: float
    spread_capture: float      # |mid - price| at placement
    adverse_selection: float   # mid movement against us
    net_pnl: float


@dataclass
class BacktestResult:
    """Complete result of a backtest run."""
    fills: List[FillRecord]
    unfilled_count: int
    total_pnl: float
    total_spread_capture: float
    total_adverse_selection: float
    total_opportunity_cost: float
    pnl_curve: List[Tuple[float, float]]       # (timestamp, cumulative_pnl)
    mid_price_path: List[Tuple[float, float]]   # (timestamp, mid)
    fill_prob_history: List[Tuple[float, float, float]]  # (time, mean, std)
    placement_decisions: List[PlacementDecision]
    duration: float
    num_rebalances: int


class BacktestEngine:
    """
    Full backtest loop for the adaptive limit order strategy.

    Orchestrates all components:
        - LimitOrderBook: maintains market microstructure
        - OrderFlowGenerator: produces synthetic order flow
        - QueuePositionTracker: monitors our queue positions
        - BayesianFillModel: learns fill probabilities online
        - PlacementOptimizer: decides where to place orders
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        # Initialize components
        self.book = LimitOrderBook(tick_size=config.tick_size)
        self.flow_gen = OrderFlowGenerator(
            market_intensity=config.market_order_intensity,
            limit_intensity=config.limit_order_intensity,
            cancel_intensity=config.cancel_intensity,
            mean_reversion=config.intensity_mean_reversion,
            volatility=config.intensity_volatility,
            order_size_mean=config.order_size_mean,
            seed=config.seed,
        )
        self.queue_tracker = QueuePositionTracker(
            arrival_rate=config.queue_arrival_rate,
            departure_rate=config.queue_departure_rate,
            seed=config.seed,
        )
        self.fill_model = BayesianFillModel(
            prior_alpha=config.prior_alpha,
            prior_beta=config.prior_beta,
            decay_factor=config.decay_factor,
            num_bins=config.num_feature_bins,
        )
        self.optimizer = PlacementOptimizer(
            fill_model=self.fill_model,
            opportunity_cost_per_second=config.opportunity_cost_per_second,
            max_wait_time=config.max_wait_time,
            num_levels=config.num_price_levels_to_search,
        )

    def run(self) -> BacktestResult:
        """
        Execute the full backtest.

        Returns:
            BacktestResult with all metrics and history
        """
        cfg = self.config

        # Initialize book
        self.book.initialize_book(
            mid_price=cfg.initial_mid_price,
            num_levels=cfg.num_levels,
            depth_per_level=cfg.initial_depth,
            timestamp=0.0,
        )

        # State tracking
        fills: List[FillRecord] = []
        my_orders: Dict[int, Tuple[Order, float]] = {}  # order_id → (Order, mid_at_place)
        pnl_curve: List[Tuple[float, float]] = [(0.0, 0.0)]
        mid_path: List[Tuple[float, float]] = []
        decisions: List[PlacementDecision] = []
        cumulative_pnl = 0.0
        unfilled_count = 0
        total_opp_cost = 0.0
        num_rebalances = 0

        t = 0.0
        rebalance_dt = cfg.rebalance_interval
        sim_dt = 0.1  # order flow generation step

        while t < cfg.simulation_duration:
            # Generate order flow for next interval
            t_end = min(t + rebalance_dt, cfg.simulation_duration)
            events = self.flow_gen.generate_events(self.book, t, t_end, dt=sim_dt)

            # Process events
            for event in events:
                if event.event_type == EventType.MARKET_ORDER:
                    self.book.execute_market_order(event.side, event.size,
                                                    event.timestamp)
                elif event.event_type == EventType.LIMIT_ORDER:
                    self.book.add_limit_order(event.side, event.price,
                                              event.size, event.timestamp)
                elif event.event_type == EventType.CANCELLATION:
                    if event.target_order_id is not None:
                        self.book.cancel_order(event.target_order_id,
                                               event.timestamp)

            # Check if any of our orders were filled or cancelled
            for oid, (order, mid_at_place) in list(my_orders.items()):
                if order.cancelled:
                    # Our order was cancelled by random cancellation flow
                    unfilled_count += 1
                    spread = self.book.spread or cfg.tick_size
                    imbalance = self.book.order_flow_imbalance()
                    queue_state = self.queue_tracker.get_state(oid)
                    tiq = queue_state.time_in_queue if queue_state else 0.0
                    qp = queue_state.current_position if queue_state else 50
                    self.fill_model.update(FillObservation(
                        filled=False, queue_position=qp, spread=spread,
                        order_flow_imbalance=imbalance, time_in_queue=tiq,
                        timestamp=t_end,
                    ))
                    self.queue_tracker.stop_tracking(oid)
                    del my_orders[oid]
                    continue
                if order.filled:
                    mid_now = self.book.mid_price or cfg.initial_mid_price
                    if order.side == Side.BID:
                        spread_cap = mid_at_place - order.price
                        adverse = mid_at_place - mid_now  # mid dropped → adverse
                    else:
                        spread_cap = order.price - mid_at_place
                        adverse = mid_now - mid_at_place  # mid rose → adverse

                    net = spread_cap - max(0, adverse)
                    fill_rec = FillRecord(
                        order_id=oid, side=order.side, price=order.price,
                        size=order.size, place_time=order.timestamp,
                        fill_time=order.fill_time or t_end,
                        mid_at_place=mid_at_place, mid_at_fill=mid_now,
                        spread_capture=spread_cap,
                        adverse_selection=max(0, adverse),
                        net_pnl=net,
                    )
                    fills.append(fill_rec)
                    cumulative_pnl += net

                    # Update Bayesian model with fill observation
                    spread = self.book.spread or cfg.tick_size
                    imbalance = self.book.order_flow_imbalance()
                    queue_state = self.queue_tracker.get_state(oid)
                    tiq = queue_state.time_in_queue if queue_state else 0.0
                    qp = queue_state.current_position if queue_state else 0

                    self.fill_model.update(FillObservation(
                        filled=True, queue_position=qp, spread=spread,
                        order_flow_imbalance=imbalance, time_in_queue=tiq,
                        timestamp=t_end,
                    ))
                    self.queue_tracker.stop_tracking(oid)
                    del my_orders[oid]

            # Cancel and record unfilled orders that are too old
            stale_ids = []
            for oid, (order, mid_at_place) in my_orders.items():
                if not order.filled and not order.cancelled:
                    age = t_end - order.timestamp
                    if age > cfg.max_wait_time:
                        stale_ids.append(oid)

            for oid in stale_ids:
                order, mid_at_place = my_orders[oid]
                self.book.cancel_order(oid, t_end)
                unfilled_count += 1
                opp = cfg.opportunity_cost_per_second * (t_end - order.timestamp)
                total_opp_cost += opp
                cumulative_pnl -= opp

                # Update Bayesian model with no-fill observation
                spread = self.book.spread or cfg.tick_size
                imbalance = self.book.order_flow_imbalance()
                queue_state = self.queue_tracker.get_state(oid)
                tiq = queue_state.time_in_queue if queue_state else cfg.max_wait_time
                qp = queue_state.current_position if queue_state else 50

                self.fill_model.update(FillObservation(
                    filled=False, queue_position=qp, spread=spread,
                    order_flow_imbalance=imbalance, time_in_queue=tiq,
                    timestamp=t_end,
                ))
                self.queue_tracker.stop_tracking(oid)
                del my_orders[oid]

            # Rebalance: place new orders if we have capacity
            mid = self.book.mid_price
            if mid is not None and len(my_orders) < 2:
                # Place one buy and one sell
                for side in [Side.BID, Side.ASK]:
                    has_side = any(o.side == side for o, _ in my_orders.values())
                    if not has_side:
                        decision = self.optimizer.optimize(self.book, side, t_end)
                        decisions.append(decision)
                        if decision.best_candidate is not None:
                            cand = decision.best_candidate
                            order = self.book.add_limit_order(
                                cand.side, cand.price, 1, t_end)
                            if not order.filled:
                                my_orders[order.order_id] = (order, mid)
                                self.queue_tracker.start_tracking(
                                    order.order_id, cand.price,
                                    cand.queue_position, t_end)
                            else:
                                # Immediately filled (crossed spread)
                                spread_cap = abs(mid - cand.price)
                                fills.append(FillRecord(
                                    order_id=order.order_id, side=side,
                                    price=cand.price, size=1,
                                    place_time=t_end, fill_time=t_end,
                                    mid_at_place=mid, mid_at_fill=mid,
                                    spread_capture=spread_cap,
                                    adverse_selection=0.0, net_pnl=spread_cap,
                                ))
                                cumulative_pnl += spread_cap

                num_rebalances += 1

            # Record path
            mid_now = self.book.mid_price or cfg.initial_mid_price
            mid_path.append((t_end, mid_now))
            pnl_curve.append((t_end, cumulative_pnl))

            # Update queue tracker
            self.queue_tracker.update(rebalance_dt)

            t = t_end

        # Final cleanup
        for oid, (order, _) in my_orders.items():
            if not order.filled and not order.cancelled:
                self.book.cancel_order(oid, t)
                unfilled_count += 1

        total_spread = sum(f.spread_capture for f in fills)
        total_adverse = sum(f.adverse_selection for f in fills)

        return BacktestResult(
            fills=fills,
            unfilled_count=unfilled_count,
            total_pnl=cumulative_pnl,
            total_spread_capture=total_spread,
            total_adverse_selection=total_adverse,
            total_opportunity_cost=total_opp_cost,
            pnl_curve=pnl_curve,
            mid_price_path=mid_path,
            fill_prob_history=self.fill_model.posterior_history,
            placement_decisions=decisions,
            duration=cfg.simulation_duration,
            num_rebalances=num_rebalances,
        )
