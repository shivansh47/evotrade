"""
src/evotrade/execution/paper_broker.py
Paper trading execution module.

Simulates order execution without real money. Tracks cash, positions,
pending orders, and trade history. Supports commission and slippage
modeling for realistic paper trading.

Designed to be drop-in compatible with the existing TensorTrade OMS
structure so the trained PPO agent can trade in real time with zero
capital risk.
"""

import logging
import uuid
from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Optional, Tuple
import pandas as pd

logger = logging.getLogger(__name__)


class PaperOrder:
    """Represents a paper trading order."""

    def __init__(
        self,
        symbol: str,
        side: str,  # "BUY" or "SELL"
        quantity: float,
        price: float,
        order_type: str = "MARKET",
    ):
        self.id = str(uuid.uuid4())[:8]
        self.symbol = symbol
        self.side = side
        self.quantity = quantity
        self.price = price
        self.order_type = order_type
        self.status = "PENDING"  # PENDING, FILLED, CANCELLED, REJECTED
        self.filled_quantity = 0.0
        self.filled_price = 0.0
        self.commission = 0.0
        self.created_at = datetime.now()
        self.filled_at: Optional[datetime] = None

    def __repr__(self):
        return f"<PaperOrder {self.id} {self.side} {self.quantity} {self.symbol} @ {self.price} status={self.status}>"


class PaperBroker:
    """
    Paper trading broker that simulates order execution.

    Maintains:
    - Cash balance (INR)
    - Positions per stock (quantity held)
    - Order history
    - Trade history
    - Portfolio value over time

    Commission and slippage are configurable for realistic simulation.
    """

    def __init__(
        self,
        initial_cash: float = 10000.0,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
        symbols: Optional[List[str]] = None,
    ):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.symbols = symbols or []

        # Positions: {symbol: quantity}
        self.positions: Dict[str, float] = {s: 0.0 for s in self.symbols}

        # Order and trade history
        self.orders: List[PaperOrder] = []
        self.trades: List[dict] = []

        # Portfolio value history for metrics
        self.portfolio_history: List[dict] = []

        logger.info(
            f"PaperBroker initialized: cash={initial_cash}, "
            f"commission={commission_pct*100}%, slippage={slippage_pct*100}%"
        )

    def get_position(self, symbol: str) -> float:
        """Return current quantity held for a symbol."""
        return self.positions.get(symbol, 0.0)

    def get_cash(self) -> float:
        """Return current cash balance."""
        return self.cash

    def get_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Compute total portfolio value (cash + positions at current prices)."""
        value = self.cash
        for symbol, qty in self.positions.items():
            price = current_prices.get(symbol, 0.0)
            value += qty * price
        return value

    def can_afford(self, symbol: str, quantity: float, price: float) -> bool:
        """Check if cash is sufficient for a buy order."""
        cost = quantity * price * (1 + self.commission_pct)
        return self.cash >= cost

    def has_position(self, symbol: str, quantity: float) -> bool:
        """Check if sufficient position exists for a sell order."""
        return self.positions.get(symbol, 0.0) >= quantity

    def submit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
    ) -> PaperOrder:
        """
        Submit and immediately execute a paper order (MARKET execution).

        Applies slippage and commission. Updates cash and positions.
        Returns the PaperOrder object.
        """
        order = PaperOrder(symbol, side, quantity, price)

        # Apply slippage: buy slightly higher, sell slightly lower
        if side == "BUY":
            exec_price = price * (1 + self.slippage_pct)
        else:
            exec_price = price * (1 - self.slippage_pct)

        # Calculate commission
        trade_value = quantity * exec_price
        commission = trade_value * self.commission_pct

        if side == "BUY":
            total_cost = trade_value + commission
            if self.cash < total_cost:
                order.status = "REJECTED"
                order.commission = 0.0
                logger.warning(
                    f"REJECTED BUY {symbol} qty={quantity}: insufficient cash "
                    f"(need {total_cost:.2f}, have {self.cash:.2f})"
                )
                self.orders.append(order)
                return order

            self.cash -= total_cost
            self.positions[symbol] = self.positions.get(symbol, 0.0) + quantity

        elif side == "SELL":
            if self.positions.get(symbol, 0.0) < quantity:
                order.status = "REJECTED"
                order.commission = 0.0
                logger.warning(
                    f"REJECTED SELL {symbol} qty={quantity}: insufficient position "
                    f"(need {quantity}, have {self.positions.get(symbol, 0.0)})"
                )
                self.orders.append(order)
                return order

            net_proceeds = trade_value - commission
            self.cash += net_proceeds
            self.positions[symbol] = self.positions.get(symbol, 0.0) - quantity

        else:
            order.status = "REJECTED"
            self.orders.append(order)
            return order

        # Fill the order
        order.status = "FILLED"
        order.filled_quantity = quantity
        order.filled_price = exec_price
        order.commission = commission
        order.filled_at = datetime.now()

        # Record trade
        self.trades.append(
            {
                "order_id": order.id,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "price": exec_price,
                "commission": commission,
                "timestamp": order.filled_at,
            }
        )

        self.orders.append(order)
        logger.info(
            f"FILLED {side} {symbol} qty={quantity} @ {exec_price:.2f} "
            f"commission={commission:.2f} cash={self.cash:.2f}"
        )

        return order

    def record_portfolio_snapshot(self, current_prices: Dict[str, float]):
        """Record current portfolio value for metrics tracking."""
        self.portfolio_history.append(
            {
                "timestamp": datetime.now(),
                "cash": self.cash,
                "portfolio_value": self.get_portfolio_value(current_prices),
                "positions": dict(self.positions),
            }
        )

    def get_trades_df(self) -> pd.DataFrame:
        """Return all trades as a DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame(self.trades)

    def get_orders_df(self) -> pd.DataFrame:
        """Return all orders as a DataFrame."""
        if not self.orders:
            return pd.DataFrame()
        rows = []
        for o in self.orders:
            rows.append(
                {
                    "order_id": o.id,
                    "symbol": o.symbol,
                    "side": o.side,
                    "quantity": o.quantity,
                    "price": o.price,
                    "status": o.status,
                    "filled_quantity": o.filled_quantity,
                    "filled_price": o.filled_price,
                    "commission": o.commission,
                    "created_at": o.created_at,
                    "filled_at": o.filled_at,
                }
            )
        return pd.DataFrame(rows)

    def reset(self):
        """Reset broker to initial state."""
        self.cash = self.initial_cash
        self.positions = {s: 0.0 for s in self.symbols}
        self.orders = []
        self.trades = []
        self.portfolio_history = []
        logger.info("PaperBroker reset to initial state")
