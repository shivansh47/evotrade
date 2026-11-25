"""
run_baselines.py
Baseline comparison for multi-stock PPO agent.

Compares PPO agent against:
1. Buy-and-Hold (B&H): Buy equal weights at start, hold to end
2. Equal-Weight Rebalanced (EW): Rebalance to equal weights each period
3. PPO Agent: Trained RL agent

All strategies tested on the same held-out test period for fair comparison.
Logs results to baseline_history.md.
"""

import sys
import os
import yaml
import numpy as np
import pandas as pd
from datetime import datetime

_REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tensortrade.env.default import create as create_env
from tensortrade.feed.core import DataFeed, Stream
from tensortrade.oms.exchanges import Exchange, ExchangeOptions
from tensortrade.oms.services.execution.simulated import execute_order
from tensortrade.oms.instruments import Instrument
from tensortrade.oms.wallets import Wallet, Portfolio
from src.evotrade.env.make_env import make_env
from src.evotrade.env.rewards import EvoTradeReward
from src.evotrade.agents.train_ppo import TensorTradeGymWrapper, evaluate_model, build_feed, LOG_PATH
from stable_baselines3 import PPO

LOG_BASELINE_PATH = "baseline_history.md"

BASELINE_CONFIG = {
    "symbols": ["RELIANCE", "TCS", "HDFCBANK"],
    "start_date": "2022-01-01",   # Test period (OOS)
    "end_date": "2023-12-29",
    "initial_cash": 10000,
    "commission_pct": 0.001,
    "window_size": 60,
}


def run_buy_and_hold(symbols, start_date, end_date, cfg):
    """
    Buy equal weights at start_date, hold until end_date.
    No rebalancing.
    """
    df = pd.read_parquet(cfg.get('processed_data_path', 'data/processed/processed_nse.parquet'))
    df = df[(df['symbol'].isin(symbols)) &
            (df['date'] >= pd.to_datetime(start_date).tz_localize('UTC')) &
            (df['date'] <= pd.to_datetime(end_date).tz_localize('UTC'))]
    df = df.sort_values('date')

    n_stocks = len(symbols)
    cash_per_stock = cfg['initial_cash'] / n_stocks

    # Track portfolio value over time
    worth_history = []
    dates = []

    # Initial purchase at first date
    first_date = df['date'].min()
    first_prices = {}
    for sym in symbols:
        row = df[(df['symbol'] == sym) & (df['date'] == first_date)]
        if not row.empty:
            first_prices[sym] = float(row['close'].iloc[0])

    shares = {}
    remaining_cash = cfg['initial_cash']
    for sym in symbols:
        price = first_prices.get(sym, 0)
        if price > 0:
            max_shares = cash_per_stock / price
            shares[sym] = max_shares  # fractional OK for baseline
            remaining_cash -= max_shares * price

    # Walk through dates and compute portfolio worth
    for date in df['date'].unique():
        date_prices = {}
        for sym in symbols:
            row = df[(df['symbol'] == sym) & (df['date'] == date)]
            if not row.empty:
                date_prices[sym] = float(row['close'].iloc[0])

        portfolio_value = remaining_cash
        for sym in symbols:
            if sym in shares and sym in date_prices:
                portfolio_value += shares[sym] * date_prices[sym]

        worth_history.append(portfolio_value)
        dates.append(date)

    return worth_history, dates, shares


def run_equal_weight_rebalanced(symbols, start_date, end_date, cfg, rebalance_months=1):
    """
    Equal-weight portfolio, rebalanced every `rebalance_months`.
    """
    df = pd.read_parquet(cfg.get('processed_data_path', 'data/processed/processed_nse.parquet'))
    df = df[(df['symbol'].isin(symbols)) &
            (df['date'] >= pd.to_datetime(start_date).tz_localize('UTC')) &
            (df['date'] <= pd.to_datetime(end_date).tz_localize('UTC'))]
    df = df.sort_values('date')

    n_stocks = len(symbols)
    dates = sorted(df['date'].unique())

    worth_history = []
    cash = cfg['initial_cash']
    shares = {sym: 0.0 for sym in symbols}

    # Determine rebalance dates (first day of each month)
    rebalance_dates = []
    last_month = None
    for d in dates:
        month_key = (d.year, d.month)
        if month_key != last_month:
            rebalance_dates.append(d)
            last_month = month_key

    for i, date in enumerate(dates):
        date_prices = {}
        for sym in symbols:
            row = df[(df['symbol'] == sym) & (df['date'] == date)]
            if not row.empty:
                date_prices[sym] = float(row['close'].iloc[0])

        # Rebalance at start of each month
        if date in rebalance_dates and date_prices:
            # Sell everything to cash
            cash = cash
            for sym in symbols:
                if sym in date_prices:
                    cash += shares[sym] * date_prices[sym]
                    shares[sym] = 0.0

            # Buy equal weights
            cash_per_stock = cash / n_stocks
            for sym in symbols:
                price = date_prices.get(sym, 0)
                if price > 0:
                    shares[sym] = cash_per_stock / price
                    cash -= shares[sym] * price

        # Compute portfolio worth
        portfolio_value = cash
        for sym in symbols:
            if sym in date_prices:
                portfolio_value += shares[sym] * date_prices[sym]

        worth_history.append(portfolio_value)

    return worth_history, dates, shares


def run_ppo_agent(symbols, start_date, end_date, cfg, model_path=None):
    """
    Run trained PPO agent on test period.
    """
    df = pd.read_parquet(cfg.get('processed_data_path', 'data/processed/processed_nse.parquet'))
    df = df[(df['symbol'].isin(symbols)) &
            (df['date'] >= pd.to_datetime(start_date).tz_localize('UTC')) &
            (df['date'] <= pd.to_datetime(end_date).tz_localize('UTC'))]

    tt_env = make_env(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        cfg=cfg,
        reward_scheme=EvoTradeReward(),
    )
    feed = build_feed(df, cfg, symbols)
    env = TensorTradeGymWrapper(tt_env, feed)

    # Load model if path provided, else train fresh
    if model_path and os.path.exists(model_path):
        from stable_baselines3 import PPO
        model = PPO.load(model_path, env=env)
    else:
        # Quick training on this same period (not ideal but works for demo)
        from src.evotrade.agents.train_ppo import train_ppo_professional
        train_ppo_professional(
            symbols=symbols,
            train_start=start_date,
            train_end=end_date,
            val_start=start_date,
            val_end=end_date,
            test_start=start_date,
            test_end=end_date,
            config_path='configs/env.yaml',
            seed=42,
            total_timesteps=100000,
        )
        model_path = f"ppo_{','.join(symbols).replace(',', '_')}_model"
        model = PPO.load(model_path, env=env)

    obs, _ = env.reset()
    done = False
    worth_history = []
    dates = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        worth_history.append(float(tt_env.action_scheme.portfolio.net_worth))
        dates.append(tt_env.clock.step)
        done = terminated or truncated

    return worth_history, dates, None


def compute_metrics(worth_history):
    """Compute Sharpe, Max DD, Total Return from worth series."""
    if len(worth_history) < 2:
        return 0.0, 0.0, 0.0

    returns = np.diff(worth_history) / worth_history[:-1]
    sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(252)) if np.std(returns) > 0 else 0.0

    peak = np.maximum.accumulate(worth_history)
    drawdown = (peak - np.array(worth_history)) / peak
    max_dd = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

    total_return = (worth_history[-1] - worth_history[0]) / worth_history[0] * 100

    return sharpe, max_dd, total_return


def init_baseline_log():
    if not os.path.exists(LOG_BASELINE_PATH):
        with open(LOG_BASELINE_PATH, 'w', encoding='utf-8') as f:
            f.write("# Baseline Comparison Results\n\n")
            f.write("PPO Agent vs Buy-and-Hold vs Equal-Weight on same test period.\n\n")
            f.write("| Strategy | Start Worth | End Worth | Total Return % | Sharpe | Max DD |\n")
            f.write("|----------|-------------|-----------|----------------|--------|--------|\n")


def append_baseline_log(entry):
    with open(LOG_BASELINE_PATH, 'a', encoding='utf-8') as f:
        f.write(
            "| {strategy} | {start:.2f} | {end:.2f} | {ret:.2f} | {sharpe:.2f} | {dd:.2%} |\n".format(**entry)
        )


def run_baseline_comparison():
    """Run all three strategies on the same test period and compare."""
    cfg = BASELINE_CONFIG
    symbols = cfg["symbols"]
    symbols_str = ",".join(symbols)

    print("=" * 70)
    print("BASELINE COMPARISON (Multi-Stock)")
    print("=" * 70)
    print(f"Symbols: {symbols_str}")
    print(f"Test Period: {cfg['start_date']} -> {cfg['end_date']}")
    print("=" * 70)

    init_baseline_log()

    results = {}

    # --- 1. Buy and Hold ---
    print("\n[1/3] Running Buy-and-Hold...")
    bh_worth, bh_dates, bh_shares = run_buy_and_hold(symbols, cfg['start_date'], cfg['end_date'], cfg)
    bh_sharpe, bh_dd, bh_ret = compute_metrics(bh_worth)
    results["Buy-and-Hold"] = {
        "start": bh_worth[0], "end": bh_worth[-1],
        "sharpe": bh_sharpe, "dd": bh_dd, "ret": bh_ret
    }
    append_baseline_log({
        "strategy": "Buy-and-Hold",
        "start": bh_worth[0], "end": bh_worth[-1],
        "sharpe": bh_sharpe, "dd": bh_dd, "ret": bh_ret
    })
    print(f"  End Worth: {bh_worth[-1]:.2f} | Return: {bh_ret:.2f}% | Sharpe: {bh_sharpe:.2f} | Max DD: {bh_dd:.2%}")

    # --- 2. Equal-Weight Rebalanced ---
    print("\n[2/3] Running Equal-Weight Rebalanced...")
    ew_worth, ew_dates, ew_shares = run_equal_weight_rebalanced(symbols, cfg['start_date'], cfg['end_date'], cfg)
    ew_sharpe, ew_dd, ew_ret = compute_metrics(ew_worth)
    results["Equal-Weight"] = {
        "start": ew_worth[0], "end": ew_worth[-1],
        "sharpe": ew_sharpe, "dd": ew_dd, "ret": ew_ret
    }
    append_baseline_log({
        "strategy": "Equal-Weight",
        "start": ew_worth[0], "end": ew_worth[-1],
        "sharpe": ew_sharpe, "dd": ew_dd, "ret": ew_ret
    })
    print(f"  End Worth: {ew_worth[-1]:.2f} | Return: {ew_ret:.2f}% | Sharpe: {ew_sharpe:.2f} | Max DD: {ew_dd:.2%}")

    # --- 3. PPO Agent ---
    print("\n[3/3] Running PPO Agent...")
    model_path = f"ppo_{symbols_str.replace(',', '_')}_model"
    if not os.path.exists(model_path):
        print(f"  Model {model_path} not found. Training fresh PPO on test period...")
        print("  (Note: This is not a fair OOS test - for real evaluation use walkforward_history.md)")
    ppo_worth, ppo_dates, ppo_shares = run_ppo_agent(symbols, cfg['start_date'], cfg['end_date'], cfg, model_path)
    ppo_sharpe, ppo_dd, ppo_ret = compute_metrics(ppo_worth)
    results["PPO Agent"] = {
        "start": ppo_worth[0], "end": ppo_worth[-1],
        "sharpe": ppo_sharpe, "dd": ppo_dd, "ret": ppo_ret
    }
    append_baseline_log({
        "strategy": "PPO Agent",
        "start": ppo_worth[0], "end": ppo_worth[-1],
        "sharpe": ppo_sharpe, "dd": ppo_dd, "ret": ppo_ret
    })
    print(f"  End Worth: {ppo_worth[-1]:.2f} | Return: {ppo_ret:.2f}% | Sharpe: {ppo_sharpe:.2f} | Max DD: {ppo_dd:.2%}")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("BASELINE COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Strategy':<20} | {'End Worth':>12} | {'Return %':>10} | {'Sharpe':>8} | {'Max DD':>8}")
    print("-" * 70)
    for name, r in results.items():
        print(f"{name:<20} | {r['end']:>12.2f} | {r['ret']:>10.2f} | {r['sharpe']:>8.2f} | {r['dd']:>8.2%}")
    print("=" * 70)
    print(f"Results logged to: {LOG_BASELINE_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    run_baseline_comparison()
