"""
run_month_test.py
Test PPO agent on a specific 1-month period with INR10k paper capital.

Simulates how the agent would have traded in real time during that month,
using historical data. Great for checking performance before live deployment.

Usage:
    .venv/Scripts/python run_month_test.py --symbols RELIANCE TCS HDFCBANK --start 2023-01-01 --end 2023-01-31 --model ppo_RELIANCE_TCS_HDFCBANK_model --cash 10000
"""

import sys
import os
import argparse
import logging
import numpy as np
import pandas as pd
import yaml
from datetime import datetime, timedelta

_REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from stable_baselines3 import PPO
from src.evotrade.env.make_env import make_env
from src.evotrade.env.rewards import EvoTradeReward
from src.evotrade.agents.train_ppo import TensorTradeGymWrapper, build_feed
from src.evotrade.execution.paper_broker import PaperBroker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_config():
    with open("configs/env.yaml", "r") as f:
        return yaml.safe_load(f)


def build_observation(df, symbols, window_size, feature_cols, current_date, broker=None):
    """
    Build observation for a specific date using the lookback window.

    Matches the training observation space: features per symbol + balance sensors.
    Total shape: (n_symbols * window_size * n_features + n_symbols * window_size + window_size,) = 1140
    """
    obs_parts = []
    n_features = len(feature_cols)

    # Feature streams per symbol
    for symbol in symbols:
        sym_df = df[(df["symbol"] == symbol) & (df["date"] <= current_date)].sort_values("date").tail(window_size)
        if len(sym_df) < window_size:
            pad = window_size - len(sym_df)
            zeros = np.zeros((pad, n_features))
            sym_matrix = np.vstack([zeros, sym_df[feature_cols].values])
        else:
            sym_matrix = sym_df[feature_cols].values[-window_size:]

        obs_parts.append(sym_matrix.flatten())

    # Balance sensor streams (cash + each symbol balance)
    # These are repeated for each timestep in the window (current balance at each step)
    cash_balance = broker.get_cash() if broker else 0.0
    balance_data = []
    for symbol in symbols:
        qty = broker.get_position(symbol) if broker else 0.0
        sym_df = df[(df["symbol"] == symbol) & (df["date"] <= current_date)].sort_values("date").tail(1)
        if not sym_df.empty:
            price = float(sym_df["close"].iloc[0])
            balance_data.append(qty * price)
        else:
            balance_data.append(0.0)

    # Cash balance stream: window_size repetitions of current cash
    cash_stream = np.full(window_size, cash_balance, dtype=np.float32)
    obs_parts.append(cash_stream)

    # Symbol balance streams: window_size repetitions of each symbol's position value
    for sym_balance in balance_data:
        sym_stream = np.full(window_size, sym_balance, dtype=np.float32)
        obs_parts.append(sym_stream)

    return np.concatenate(obs_parts).astype(np.float32)


def get_target_weights_from_action(action, symbols):
    """Convert Box action [-1,1] to target weights summing to <= 1."""
    clipped = np.clip(action, 0.0, 1.0)
    total = float(clipped.sum())
    if total <= 0:
        return {s: 0.0 for s in symbols}
    return {s: float(clipped[i] / total) for i, s in enumerate(symbols)}


def execute_rebalancing(broker, current_prices, target_weights, symbols, min_trade_pct=0.01):
    """Rebalance paper portfolio to target weights."""
    portfolio_value = broker.get_portfolio_value(current_prices)

    for symbol in symbols:
        wallet_qty = broker.get_position(symbol)
        current_price = current_prices.get(symbol, 0.0)
        current_value = wallet_qty * current_price
        current_weight = current_value / portfolio_value if portfolio_value > 0 else 0.0

        target_w = target_weights.get(symbol, 0.0)
        diff_w = target_w - current_weight

        if abs(diff_w) < min_trade_pct:
            continue

        if diff_w > 0:
            target_value = portfolio_value * target_w
            buy_value = min(target_value - current_value, broker.get_cash())
            if buy_value <= 0:
                continue
            buy_qty = buy_value / current_price
            broker.submit_order(symbol, "BUY", buy_qty, current_price)

        elif diff_w < 0:
            sell_value = min(abs(diff_w) * portfolio_value, current_value)
            if sell_value <= 0:
                continue
            sell_qty = sell_value / current_price
            broker.submit_order(symbol, "SELL", sell_qty, current_price)


def run_month_test(
    symbols,
    start_date,
    end_date,
    model_path,
    initial_cash=10000.0,
    window_size=60,
    config_path="configs/env.yaml",
):
    """
    Run PPO agent on a specific month with paper capital.
    """
    cfg = load_config()
    symbols_str = ",".join(symbols)

    print("=" * 60)
    print("1-MONTH PPO TEST (Paper Trading)")
    print("=" * 60)
    print(f"Symbols: {symbols_str}")
    print(f"Period: {start_date} -> {end_date}")
    print(f"Initial Cash: INR{initial_cash:,.2f}")
    print(f"Model: {model_path}")
    print("=" * 60)

    # Load data
    processed_path = cfg.get("processed_data_path", "data/processed/processed_nse.parquet")
    df = pd.read_parquet(processed_path)
    df = df[(df["symbol"].isin(symbols)) &
            (df["date"] >= pd.to_datetime(start_date).tz_localize("UTC")) &
            (df["date"] <= pd.to_datetime(end_date).tz_localize("UTC"))]
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    if df.empty:
        logger.error("No data found for the given date range.")
        return

    # Get all trading days
    trading_days = sorted(df["date"].unique())
    print(f"Trading days in period: {len(trading_days)}")

    # Load PPO model
    if not (os.path.exists(model_path) or os.path.exists(model_path + ".zip")):
        logger.error(f"Model not found: {model_path} (or {model_path}.zip)")
        logger.error("Train first with train_ppo.py or run_walkforward.py")
        return
    model = PPO.load(model_path)
    logger.info("PPO model loaded")

    # Initialize paper broker
    broker = PaperBroker(
        initial_cash=initial_cash,
        commission_pct=cfg.get("commission_pct", 0.001),
        slippage_pct=0.0005,
        symbols=symbols,
    )

    feature_cols = ["open", "high", "low", "close", "volume"]
    min_trade_pct = cfg.get("min_trade_pct", 0.01)

    # Track daily portfolio value
    daily_values = []
    daily_dates = []

    print("\nStarting simulation...\n")

    for i, current_date in enumerate(trading_days):
        # Get prices for this date
        current_prices = {}
        for symbol in symbols:
            row = df[(df["symbol"] == symbol) & (df["date"] == current_date)]
            if not row.empty:
                current_prices[symbol] = float(row["close"].iloc[0])

        if not current_prices:
            continue

        # Build observation (lookback can include data before start_date for context)
        obs_df = df[df["date"] <= current_date]
        obs = build_observation(obs_df, symbols, window_size, feature_cols, current_date, broker)

        # Get action from PPO
        action, _ = model.predict(obs, deterministic=True)
        action = np.array(action).flatten()
        target_weights = get_target_weights_from_action(action, symbols)

        # Execute rebalancing
        execute_rebalancing(
            broker, current_prices, target_weights, symbols, min_trade_pct
        )

        # Record portfolio value
        portfolio_value = broker.get_portfolio_value(current_prices)
        broker.record_portfolio_snapshot(current_prices)
        daily_values.append(portfolio_value)
        daily_dates.append(current_date)

        # Log trades
        orders_df = broker.get_orders_df()
        if not orders_df.empty:
            latest = orders_df.iloc[-1]
            if latest["created_at"].date() == current_date.date():
                logger.info(
                    f"{current_date.date()} | {latest['side']} {latest['symbol']} "
                    f"qty={latest['filled_quantity']:.2f} @ {latest['filled_price']:.2f} | "
                    f"Portfolio: INR{portfolio_value:,.2f}"
                )

        if (i + 1) % 5 == 0:
            logger.info(f"Day {i+1}/{len(trading_days)}: Portfolio INR{portfolio_value:,.2f}")

    # Final results
    final_value = daily_values[-1] if daily_values else initial_cash
    total_pnl = final_value - initial_cash
    total_return = (total_pnl / initial_cash) * 100

    # Compute Sharpe
    returns = np.diff(daily_values) / daily_values[:-1]
    sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(252)) if len(returns) > 0 and np.std(returns) > 0 else 0.0

    # Max DD
    peak = np.maximum.accumulate(daily_values)
    drawdown = (peak - np.array(daily_values)) / peak
    max_dd = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

    # Trade count
    total_trades = len(broker.trades)

    print("\n" + "=" * 60)
    print("1-MONTH TEST RESULTS")
    print("=" * 60)
    print(f"Period:         {start_date} -> {end_date}")
    print(f"Trading days:   {len(trading_days)}")
    print(f"Initial Cash:   INR{initial_cash:,.2f}")
    print(f"Final Worth:    INR{final_value:,.2f}")
    print(f"Total P&L:      INR{total_pnl:,.2f}")
    print(f"Total Return:   {total_return:.2f}%")
    print(f"Sharpe Ratio:   {sharpe:.2f}")
    print(f"Max Drawdown:   {max_dd:.2%}")
    print(f"Total Trades:   {total_trades}")
    print("=" * 60)

    # Save results
    results_df = pd.DataFrame({
        "date": daily_dates,
        "portfolio_value": daily_values,
    })
    results_df.to_csv("month_test_results.csv", index=False)
    broker.get_orders_df().to_csv("month_test_orders.csv", index=False)
    broker.get_trades_df().to_csv("month_test_trades.csv", index=False)

    print("\nSaved: month_test_results.csv, month_test_orders.csv, month_test_trades.csv")

    return {
        "final_value": final_value,
        "pnl": total_pnl,
        "return_pct": total_return,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "trades": total_trades,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test PPO agent on a specific month")
    parser.add_argument("--symbols", nargs="+", default=["RELIANCE", "TCS", "HDFCBANK"])
    parser.add_argument("--start", type=str, required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--model", type=str, default="ppo_RELIANCE_TCS_HDFCBANK_model")
    parser.add_argument("--cash", type=float, default=10000.0)
    parser.add_argument("--window", type=int, default=60)

    args = parser.parse_args()

    run_month_test(
        symbols=args.symbols,
        start_date=args.start,
        end_date=args.end,
        model_path=args.model,
        initial_cash=args.cash,
        window_size=args.window,
    )
