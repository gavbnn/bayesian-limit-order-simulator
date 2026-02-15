"""
Limit Order Book (LOB) implementation from first principles.

Models a two-sided order book with price-time priority. Each price level
maintains a FIFO queue of resting limit orders. Supports add, cancel, and
execute (market order matching) operations.

Key data structures:
    - Order: individual limit order with unique ID, side, price, size, timestamp
    - PriceLevel: FIFO queue of orders at a single price
    - LimitOrderBook: full two-sided book with best-bid/best-ask tracking
"""
from __future__ import annotations

import itertools
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class Side(Enum):
    BID = "bid"
    ASK = "ask"


@dataclass
class Order:
    """A single limit order."""
    order_id: int
    side: Side
    price: float
    size: int
    timestamp: float
    queue_position: int = 0   # position in queue at this price level (0-indexed)
    filled: bool = False
    cancelled: bool = False
    fill_time: Optional[float] = None
    cancel_time: Optional[float] = None


@dataclass
class Trade:
    """Record of an executed trade."""
    aggressor_id: int
    passive_id: int
    price: float
    size: int
    timestamp: float
    aggressor_side: Side


class PriceLevel:
    """
    FIFO queue of orders at a single price.

    Orders are matched in time priority (first in, first out).
    Tracks total resting quantity for fast depth queries.
    """

    def __init__(self, price: float) -> None:
        self.price = price
        self.orders: deque[Order] = deque()
        self.total_quantity: int = 0

    def add_order(self, order: Order) -> None:
        order.queue_position = self.total_quantity
        self.orders.append(order)
        self.total_quantity += order.size

    def cancel_order(self, order_id: int) -> Optional[Order]:
        """Cancel an order by ID. Returns the cancelled order or None."""
        for i, order in enumerate(self.orders):
            if order.order_id == order_id and not order.filled and not order.cancelled:
                order.cancelled = True
                self.total_quantity -= order.size
                # Update queue positions for orders behind
                for j in range(i + 1, len(self.orders)):
                    if not self.orders[j].filled and not self.orders[j].cancelled:
                        self.orders[j].queue_position -= order.size
                return order
        return None

    def match(self, incoming_size: int, timestamp: float) -> Tuple[List[Trade], int, int]:
        """
        Match an incoming market order against this price level.

        Returns:
            trades: list of Trade objects generated
            filled_qty: total quantity filled at this level
            remaining: leftover incoming size after matching
        """
        trades: List[Trade] = []
        remaining = incoming_size
        filled_qty = 0

        while remaining > 0 and self.orders:
            front = self.orders[0]
            if front.filled or front.cancelled:
                self.orders.popleft()
                continue

            fill_size = min(remaining, front.size)
            trade = Trade(
                aggressor_id=-1,  # set by caller
                passive_id=front.order_id,
                price=self.price,
                size=fill_size,
                timestamp=timestamp,
                aggressor_side=Side.ASK if front.side == Side.BID else Side.BID,
            )
            trades.append(trade)

            remaining -= fill_size
            filled_qty += fill_size
            front.size -= fill_size
            self.total_quantity -= fill_size

            if front.size == 0:
                front.filled = True
                front.fill_time = timestamp
                self.orders.popleft()

            # Update queue positions for remaining orders
            for o in self.orders:
                if not o.filled and not o.cancelled:
                    o.queue_position = max(0, o.queue_position - fill_size)

        return trades, filled_qty, remaining

    def is_empty(self) -> bool:
        # Clean out filled/cancelled orders from front
        while self.orders and (self.orders[0].filled or self.orders[0].cancelled):
            self.orders.popleft()
        return len(self.orders) == 0

    def __len__(self) -> int:
        return self.total_quantity


class LimitOrderBook:
    """
    Full two-sided limit order book.

    Maintains sorted bid (descending) and ask (ascending) price levels.
    Supports:
        - add_limit_order: place a resting limit order
        - cancel_order: remove a resting order by ID
        - execute_market_order: match against the book
        - Snapshot queries: best bid/ask, mid price, spread, depth
    """

    _id_counter = itertools.count(1)

    def __init__(self, tick_size: float = 0.01) -> None:
        self.tick_size = tick_size
        self.bids: Dict[float, PriceLevel] = {}  # price → PriceLevel
        self.asks: Dict[float, PriceLevel] = {}
        self.orders: Dict[int, Order] = {}        # order_id → Order
        self.trade_log: List[Trade] = []

    @staticmethod
    def _next_id() -> int:
        return next(LimitOrderBook._id_counter)

    def _round_price(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 10)

    # ---- Queries ----

    @property
    def best_bid(self) -> Optional[float]:
        self._clean_bids()
        return max(self.bids.keys()) if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        self._clean_asks()
        return min(self.asks.keys()) if self.asks else None

    @property
    def mid_price(self) -> Optional[float]:
        bb, ba = self.best_bid, self.best_ask
        if bb is not None and ba is not None:
            return (bb + ba) / 2.0
        return None

    @property
    def spread(self) -> Optional[float]:
        bb, ba = self.best_bid, self.best_ask
        if bb is not None and ba is not None:
            return ba - bb
        return None

    def bid_depth(self, levels: int = 5) -> List[Tuple[float, int]]:
        """Return (price, qty) for top N bid levels, sorted descending."""
        self._clean_bids()
        prices = sorted(self.bids.keys(), reverse=True)[:levels]
        return [(p, self.bids[p].total_quantity) for p in prices]

    def ask_depth(self, levels: int = 5) -> List[Tuple[float, int]]:
        """Return (price, qty) for top N ask levels, sorted ascending."""
        self._clean_asks()
        prices = sorted(self.asks.keys())[:levels]
        return [(p, self.asks[p].total_quantity) for p in prices]

    def get_order(self, order_id: int) -> Optional[Order]:
        return self.orders.get(order_id)

    def order_flow_imbalance(self, levels: int = 5) -> float:
        """
        Order flow imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume).

        Ranges from -1 (all ask pressure) to +1 (all bid pressure).
        A positive imbalance suggests buying pressure → price may rise.
        """
        bid_vol = sum(q for _, q in self.bid_depth(levels))
        ask_vol = sum(q for _, q in self.ask_depth(levels))
        total = bid_vol + ask_vol
        if total == 0:
            return 0.0
        return (bid_vol - ask_vol) / total

    # ---- Mutations ----

    def add_limit_order(self, side: Side, price: float, size: int,
                        timestamp: float) -> Order:
        """Place a limit order. Returns the Order object (may be partially filled
        immediately if it crosses the spread)."""
        price = self._round_price(price)
        order_id = self._next_id()
        order = Order(order_id=order_id, side=side, price=price,
                      size=size, timestamp=timestamp)

        # Check for immediate crossing
        remaining = size
        if side == Side.BID and self.best_ask is not None and price >= self.best_ask:
            trades, filled, remaining = self._match_against_asks(remaining, price, timestamp)
            for t in trades:
                t.aggressor_id = order_id
            self.trade_log.extend(trades)
            order.size = remaining
            if remaining == 0:
                order.filled = True
                order.fill_time = timestamp
                self.orders[order_id] = order
                return order
        elif side == Side.ASK and self.best_bid is not None and price <= self.best_bid:
            trades, filled, remaining = self._match_against_bids(remaining, price, timestamp)
            for t in trades:
                t.aggressor_id = order_id
            self.trade_log.extend(trades)
            order.size = remaining
            if remaining == 0:
                order.filled = True
                order.fill_time = timestamp
                self.orders[order_id] = order
                return order

        # Rest the remaining quantity
        book = self.bids if side == Side.BID else self.asks
        if price not in book:
            book[price] = PriceLevel(price)
        book[price].add_order(order)
        self.orders[order_id] = order
        return order

    def cancel_order(self, order_id: int, timestamp: float) -> bool:
        """Cancel a resting order. Returns True if successful."""
        order = self.orders.get(order_id)
        if order is None or order.filled or order.cancelled:
            return False
        book = self.bids if order.side == Side.BID else self.asks
        level = book.get(order.price)
        if level is None:
            return False
        result = level.cancel_order(order_id)
        if result is not None:
            result.cancel_time = timestamp
            if level.is_empty():
                del book[order.price]
            return True
        return False

    def execute_market_order(self, side: Side, size: int,
                             timestamp: float) -> List[Trade]:
        """
        Execute a market order.

        Args:
            side: Side.BID means buying (lifts asks), Side.ASK means selling (hits bids)
        """
        trades: List[Trade] = []
        order_id = self._next_id()

        if side == Side.BID:
            t, _, _ = self._match_against_asks(size, float('inf'), timestamp)
        else:
            t, _, _ = self._match_against_bids(size, 0.0, timestamp)

        for trade in t:
            trade.aggressor_id = order_id
            trade.aggressor_side = side
        trades.extend(t)
        self.trade_log.extend(trades)
        return trades

    # ---- Internal matching ----

    def _match_against_asks(self, size: int, max_price: float,
                            timestamp: float) -> Tuple[List[Trade], int, int]:
        """Match incoming buy against ask side up to max_price."""
        trades: List[Trade] = []
        remaining = size
        filled_total = 0
        ask_prices = sorted(self.asks.keys())

        for price in ask_prices:
            if price > max_price or remaining <= 0:
                break
            level = self.asks[price]
            t, filled, remaining = level.match(remaining, timestamp)
            trades.extend(t)
            filled_total += filled
            if level.is_empty():
                del self.asks[price]

        return trades, filled_total, remaining

    def _match_against_bids(self, size: int, min_price: float,
                            timestamp: float) -> Tuple[List[Trade], int, int]:
        """Match incoming sell against bid side down to min_price."""
        trades: List[Trade] = []
        remaining = size
        filled_total = 0
        bid_prices = sorted(self.bids.keys(), reverse=True)

        for price in bid_prices:
            if price < min_price or remaining <= 0:
                break
            level = self.bids[price]
            t, filled, remaining = level.match(remaining, timestamp)
            trades.extend(t)
            filled_total += filled
            if level.is_empty():
                del self.bids[price]

        return trades, filled_total, remaining

    # ---- Cleanup helpers ----

    def _clean_bids(self) -> None:
        empty = [p for p, lvl in self.bids.items() if lvl.is_empty()]
        for p in empty:
            del self.bids[p]

    def _clean_asks(self) -> None:
        empty = [p for p, lvl in self.asks.items() if lvl.is_empty()]
        for p in empty:
            del self.asks[p]

    def initialize_book(self, mid_price: float, num_levels: int = 20,
                        depth_per_level: int = 50, timestamp: float = 0.0) -> None:
        """Seed the book with symmetric depth around mid_price."""
        for i in range(1, num_levels + 1):
            bid_price = mid_price - i * self.tick_size
            ask_price = mid_price + i * self.tick_size
            self.add_limit_order(Side.BID, bid_price, depth_per_level, timestamp)
            self.add_limit_order(Side.ASK, ask_price, depth_per_level, timestamp)
