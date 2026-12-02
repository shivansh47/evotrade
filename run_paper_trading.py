"""
run_paper_trading.py
Paper trading script for multi-stock PPO agent using yfinance real-time data.

Runs during NSE market hours (9:15 AM - 3:30 PM IST).
Flow:
  1. Load trained PPO model
  2. Fetch latest market data (yfinance)
  3. Build observation (window of features, same format as training)
  4. Get action from model (continuous target weights)
  5. Execute paper orders via PaperBroker
  6. Log trades and portfolio value
  7. Wait for next bar

USE THIS FOR PAPER TRADING ONLY — NO REAL MONEY AT RISK.
"""

import sys
import os
import time
import signal
import logging
from typing import List, Dict
import numpy as np
import pandas as pd
import yaml
from datetime import datetime, time as dtime

_REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from stable_baselines3 import PPO
from src.evotrade.feed.realtime import fetch_latest_data, NSE_TICKERS
from src.evotrade.execution.paper_broker import PaperBroker
from src.evotrade.env.make_env import make_env
from src.evotrade.env.rewards import EvoTradeReward
from src.evotrade.agents.train_ppo import TensorTradeGymWrapper, build_feed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("paper_trading.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

LOG_PATH = "paper_trading_history.md"

# NSE market hours (IST)
MARKET_OPEN = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)

# Load config
CONFIG_PATH = "configs/env.yaml"


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def init_paper_log():
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write("# Paper Trading Log\n\n")
            f.write("Live paper trading results (yfinance data, zero real money).\n\n")
            f.write(
                "| DateTime | Symbol | Action | Qty | Price | Commission | Portfolio Value | Cash |\n"
            )
            f.write(
                "|----------|--------|--------|-----|-------|------------|-----------------|------|\n"
            )


def append_paper_log(entry):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(
            "| {datetime} | {symbol} | {action} | {qty:.4f} | {price:.2f} | "
            "{comm:.2f} | {portval:.2f} | {cash:.2f} |\n".format(**entry)
        )


def build_observation(
    df: pd.DataFrame,
    symbols: List[str],
    window_size: int,
    feature_cols: List[str],
    broker=None,
) -> np.ndarray:
    """
    Build observation matrix matching training format.

    For each symbol, takes the last `window_size` rows of features,
    flattens, and concatenates across symbols. Also includes balance
    sensor streams (cash + per-symbol position values) to match training
    observation space of 1140.

    Returns
    -------
    np.ndarray
        Flattened observation vector: shape (1140,)
    """
    obs_parts = []
    n_features = len(feature_cols)

    # Feature streams per symbol
    for symbol in symbols:
        sym_df = df[df["symbol"] == symbol].sort_values("date").tail(window_size)
        if len(sym_df) < window_size:
            # Pad with zeros if insufficient history
            pad = window_size - len(sym_df)
            zeros = np.zeros((pad, n_features))
            sym_data = sym_df[feature_cols].values
            sym_matrix = np.vstack([zeros, sym_data])
        else:
            sym_matrix = sym_df[feature_cols].values[-window_size:]

        obs_parts.append(sym_matrix.flatten())

    # Balance sensor streams
    cash_balance = broker.get_cash() if broker else 0.0
    balance_data = []
    for symbol in symbols:
        qty = broker.get_position(symbol) if broker else 0.0
        sym_df = df[df["symbol"] == symbol].sort_values("date").tail(1)
        if not sym_df.empty:
            price = float(sym_df["close"].iloc[0])
            balance_data.append(qty * price)
        else:
            balance_data.append(0.0)

    # Cash balance stream: window_size repetitions
    cash_stream = np.full(window_size, cash_balance, dtype=np.float32)
    obs_parts.append(cash_stream)

    # Symbol balance streams
    for sym_balance in balance_data:
        sym_stream = np.full(window_size, sym_balance, dtype=np.float32)
        obs_parts.append(sym_stream)

    return np.concatenate(obs_parts).astype(np.float32)


def get_target_weights_from_action(action: np.ndarray, symbols: List[str]) -> dict:
    """
    Convert PPO continuous action (Box space [-1, 1]) to target weights.

    Negative actions -> 0 weight (no shorting).
    Positive actions -> proportional weight.
    Residual stays in cash.
    """
    clipped = np.clip(action, 0.0, 1.0)
    total = float(clipped.sum())
    if total <= 0:
        return {s: 0.0 for s in symbols}
    return {s: float(clipped[i] / total) for i, s in enumerate(symbols)}


def execute_rebalancing(
    broker: PaperBroker,
    model_env,
    current_prices: Dict[str, float],
    target_weights: dict,
    symbols: List[str],
    min_trade_pct: float = 0.01,
):
    """
    Rebalance paper portfolio to match target weights.

    Calculates buy/sell orders needed and submits them to PaperBroker.
    """
    portfolio_value = broker.get_portfolio_value(current_prices)

    for symbol in symbols:
        wallet_qty = broker.get_position(symbol)
        current_price = current_prices.get(symbol, 0.0)
        current_value = wallet_qty * current_price
        current_weight = current_value / portfolio_value if portfolio_value > 0 else 0.0

        target_w = target_weights.get(symbol, 0.0)
        diff_w = target_w - current_weight

        if abs(diff_w) < min_trade_pct:
            continue  # Skip micro-trades

        if diff_w > 0:
            # BUY: need more of this stock
            target_value = portfolio_value * target_w
            current_value = wallet_qty * current_price
            buy_value = min(target_value - current_value, broker.get_cash())
            if buy_value <= 0:
                continue
            buy_qty = buy_value / current_price
            broker.submit_order(symbol, "BUY", buy_qty, current_price)

        elif diff_w < 0:
            # SELL: reduce position
            sell_value = min(abs(diff_w) * portfolio_value, current_value)
            if sell_value <= 0:
                continue
            sell_qty = sell_value / current_price
            broker.submit_order(symbol, "SELL", sell_qty, current_price)


def is_market_open(now: datetime) -> bool:
    """Check if current time is within NSE market hours (IST)."""
    t = now.time()
    return MARKET_OPEN <= t <= MARKET_CLOSE


def wait_for_next_bar(last_bar_time: datetime, interval_minutes: int = 1):
    """Sleep until the next bar interval."""
    now = datetime.now()
    # Simple: sleep 60 seconds between checks
    time.sleep(60)


def run_paper_trading(
    symbols: List[str] = None,
    model_path: str = None,
    window_size: int = 60,
    total_cash: float = 10000.0,
    run_forever: bool = True,
):
    """
    Main paper trading loop.

    Parameters
    ----------
    symbols : List[str]
        NSE symbols to trade (default: RELIANCE, TCS, HDFCBANK).
    model_path : str
        Path to saved PPO model (.zip).
    window_size : int
        Lookback window for observations (must match training).
    total_cash : float
        Starting paper cash (INR).
    run_forever : bool
        If True, runs continuously during market hours.
        If False, runs once and exits.
    """
    if symbols is None:
        symbols = ["RELIANCE", "TCS", "HDFCBANK"]

    cfg = load_config()
    init_paper_log()

    logger.info("=" * 60)
    logger.info("PAPER TRADING STARTED (Zero Real Money)")
    logger.info(f"Symbols: {symbols}")
    logger.info(f"Initial Cash: INR{total_cash:,.2f}")
    logger.info(f"Model: {model_path}")
    logger.info("=" * 60)

    # Load trained PPO model
    if model_path is None or not (os.path.exists(model_path) or os.path.exists(model_path + ".zip")):
        logger.error(f"Model not found: {model_path} (or {model_path}.zip)")
        logger.error("Train a model first with train_ppo.py or run_walkforward.py")
        return

    model = PPO.load(model_path)
    logger.info("PPO model loaded successfully")

    # Initialize paper broker
    broker = PaperBroker(
        initial_cash=total_cash,
        commission_pct=cfg.get("commission_pct", 0.001),
        slippage_pct=0.0005,
        symbols=symbols,
    )

    # Feature columns (must match training)
    feature_cols = ["open", "high", "low", "close", "volume"]

    # Signal handler for graceful shutdown
    running = [True]

    def signal_handler(sig, frame):
        logger.info("\nShutdown signal received. Closing paper trading...")
        running[0] = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    iteration = 0
    current_prices = {}  # Initialize to avoid UnboundLocalError

    while running[0]:
        iteration += 1
        now = datetime.now()

        # Check market hours (skip check for --once mode)
        if not is_market_open(now) and run_forever:
            logger.info("Market closed. Waiting for next session...")
            time.sleep(300)  # Check every 5 min
            continue

        try:
            # 1. Fetch latest data
            df = fetch_latest_data(symbols, period="60d", interval="1d")

            # Get latest prices for each symbol
            current_prices = {}
            for symbol in symbols:
                row = df[df["symbol"] == symbol].sort_values("date").tail(1)
                if not row.empty:
                    current_prices[symbol] = float(row["close"].iloc[0])

            if not current_prices:
                logger.warning("No price data available. Retrying...")
                time.sleep(60)
                continue

            # 2. Build observation
            obs = build_observation(df, symbols, window_size, feature_cols, broker)

            # 3. Get action from PPO
            action, _ = model.predict(obs, deterministic=True)
            action = np.array(action).flatten()

            # 4. Convert to target weights
            target_weights = get_target_weights_from_action(action, symbols)

            logger.info(
                f"Iteration {iteration}: Action={np.round(action, 3)} "
                f"Target Weights={ {k: round(v, 3) for k, v in target_weights.items()} }"
            )

            # 5. Execute rebalancing
            execute_rebalancing(
                broker,
                None,  # model_env not needed for paper broker
                current_prices,
                target_weights,
                symbols,
                min_trade_pct=cfg.get("min_trade_pct", 0.01),
            )

            # 6. Record portfolio snapshot
            portfolio_value = broker.get_portfolio_value(current_prices)
            broker.record_portfolio_snapshot(current_prices)

            # 7. Log any new trades
            new_trades = broker.get_orders_df()
            if not new_trades.empty:
                latest = new_trades.iloc[-1]
                append_paper_log(
                    {
                        "datetime": latest["created_at"],
                        "symbol": latest["symbol"],
                        "action": latest["side"],
                        "qty": latest["filled_quantity"],
                        "price": latest["filled_price"],
                        "comm": latest["commission"],
                        "portval": portfolio_value,
                        "cash": broker.get_cash(),
                    }
                )

            logger.info(
                f"Portfolio: INR{portfolio_value:,.2f} | Cash: INR{broker.get_cash():,.2f} | "
                f"Positions: { {s: round(q, 2) for s, q in broker.positions.items() if q > 0} }"
            )

        except Exception as e:
            logger.error(f"Error in trading loop: {e}", exc_info=True)
            time.sleep(60)

        if not run_forever:
            break

        # Wait before next check
        wait_for_next_bar(now)

    # Final summary
    final_value = broker.get_portfolio_value(current_prices)
    total_pnl = final_value - total_cash
    total_return = (total_pnl / total_cash) * 100

    logger.info("=" * 60)
    logger.info("PAPER TRADING SESSION ENDED")
    logger.info(f"Final Portfolio Value: INR{final_value:,.2f}")
    logger.info(f"Total P&L: INR{total_pnl:,.2f} ({total_return:.2f}%)")
    logger.info(f"Total Trades: {len(broker.trades)}")
    logger.info("=" * 60)

    # Save final state
    broker.get_orders_df().to_csv("paper_orders.csv", index=False)
    broker.get_trades_df().to_csv("paper_trades.csv", index=False)

    return final_value, total_pnl


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Paper Trading for PPO Agent")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["RELIANCE", "TCS", "HDFCBANK"],
        help="NSE symbols to trade",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ppo_RELIANCE_TCS_HDFCBANK_model",
        help="Path to saved PPO model",
    )
    parser.add_argument(
        "--cash",
        type=float,
        default=10000.0,
        help="Initial paper cash (INR)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run once and exit (don't loop)",
    )

    args = parser.parse_args()

    run_paper_trading(
        symbols=args.symbols,
        model_path=args.model,
        total_cash=args.cash,
        run_forever=not args.once,
    )
