"""Tests for the limit order book implementation."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from simulator.order_book import LimitOrderBook, Side, Order


class TestLimitOrderBook(unittest.TestCase):
    """Test suite for LimitOrderBook."""

    def setUp(self) -> None:
        self.book = LimitOrderBook(tick_size=0.01)

    def test_add_limit_orders(self) -> None:
        """Test adding limit orders creates proper book structure."""
        self.book.add_limit_order(Side.BID, 99.99, 10, 0.0)
        self.book.add_limit_order(Side.BID, 99.98, 20, 0.1)
        self.book.add_limit_order(Side.ASK, 100.01, 15, 0.2)

        self.assertEqual(self.book.best_bid, 99.99)
        self.assertEqual(self.book.best_ask, 100.01)
        self.assertAlmostEqual(self.book.mid_price, 100.0)
        self.assertAlmostEqual(self.book.spread, 0.02)

    def test_market_order_fills(self) -> None:
        """Test market order matches against resting orders."""
        self.book.add_limit_order(Side.ASK, 100.01, 10, 0.0)
        self.book.add_limit_order(Side.ASK, 100.02, 20, 0.1)

        # Buy market order should lift asks
        trades = self.book.execute_market_order(Side.BID, 15, 1.0)
        self.assertEqual(len(trades), 2)
        self.assertEqual(trades[0].size, 10)  # fill 10 at 100.01
        self.assertEqual(trades[1].size, 5)   # fill 5 at 100.02

    def test_cancel_order(self) -> None:
        """Test cancelling a resting order."""
        order = self.book.add_limit_order(Side.BID, 99.99, 10, 0.0)
        self.assertTrue(self.book.cancel_order(order.order_id, 1.0))
        self.assertIsNone(self.book.best_bid)

    def test_queue_position(self) -> None:
        """Test that queue position is tracked correctly."""
        o1 = self.book.add_limit_order(Side.BID, 99.99, 10, 0.0)
        o2 = self.book.add_limit_order(Side.BID, 99.99, 5, 0.1)

        self.assertEqual(o1.queue_position, 0)
        self.assertEqual(o2.queue_position, 10)

    def test_crossing_limit_order(self) -> None:
        """Test that a limit order crossing the spread is filled immediately."""
        self.book.add_limit_order(Side.ASK, 100.00, 10, 0.0)
        # Bid at or above best ask should cross
        order = self.book.add_limit_order(Side.BID, 100.00, 5, 1.0)
        self.assertTrue(order.filled)

    def test_order_flow_imbalance(self) -> None:
        """Test OFI calculation."""
        self.book.add_limit_order(Side.BID, 99.99, 100, 0.0)
        self.book.add_limit_order(Side.ASK, 100.01, 50, 0.0)

        imb = self.book.order_flow_imbalance(levels=5)
        # bid=100, ask=50 → (100-50)/(100+50) = 1/3
        self.assertAlmostEqual(imb, 1 / 3, places=4)

    def test_initialize_book(self) -> None:
        """Test book initialization with symmetric depth."""
        self.book.initialize_book(100.0, num_levels=5, depth_per_level=10)
        self.assertIsNotNone(self.book.best_bid)
        self.assertIsNotNone(self.book.best_ask)
        self.assertAlmostEqual(self.book.mid_price, 100.0, places=1)

    def test_empty_book(self) -> None:
        """Test queries on empty book."""
        self.assertIsNone(self.book.best_bid)
        self.assertIsNone(self.book.best_ask)
        self.assertIsNone(self.book.mid_price)
        self.assertIsNone(self.book.spread)

    def test_depth_query(self) -> None:
        """Test bid/ask depth queries."""
        for i in range(1, 4):
            self.book.add_limit_order(Side.BID, 100.0 - i * 0.01, 10 * i, 0.0)

        depth = self.book.bid_depth(levels=3)
        self.assertEqual(len(depth), 3)
        self.assertEqual(depth[0][0], 99.99)  # best bid
        self.assertEqual(depth[0][1], 10)


if __name__ == "__main__":
    unittest.main()
