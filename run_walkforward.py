"""
run_walkforward.py
Walk-forward retraining for multi-stock PPO agent.

Rolls through time windows:
- Train on window 1 -> Test on window 2
- Train on window 2 -> Test on window 3
- etc.

Stitches all test results into one out-of-sample equity curve.
Logs everything to walkforward_history.md and training_history.md.
"""

import sys
import os
import yaml
import pandas as pd
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta

_REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.evotrade.agents.train_ppo import train_ppo_professional, _init_log_file, _append_log, LOG_PATH

LOG_WF_PATH = "walkforward_history.md"

# Walk-forward configuration
WALKFORWARD_CONFIG = {
    "symbols": ["RELIANCE", "TCS", "HDFCBANK"],
    "start_date": "2015-01-01",
    "end_date": "2023-12-29",
    "train_years": 3,
    "test_months": 6,
    "step_months": 6,
    "total_timesteps": 100000,
    "seed": None,
}


def generate_walkforward_windows(cfg):
    """Generate list of fold dicts with train/test date ranges."""
    windows = []
    start = pd.to_datetime(cfg["start_date"])
    end = pd.to_datetime(cfg["end_date"])

    train_years = cfg["train_years"]
    test_months = cfg["test_months"]
    step_months = cfg["step_months"]

    current_start = start
    fold = 1

    while True:
        train_end = current_start + relativedelta(years=train_years) - relativedelta(days=1)
        test_start = train_end + relativedelta(days=1)
        test_end = test_start + relativedelta(months=test_months) - relativedelta(days=1)

        if test_start > end:
            break

        if test_end > end:
            test_end = end

        windows.append({
            "fold": fold,
            "train_start": current_start.strftime("%Y-%m-%d"),
            "train_end": train_end.strftime("%Y-%m-%d"),
            "test_start": test_start.strftime("%Y-%m-%d"),
            "test_end": test_end.strftime("%Y-%m-%d"),
        })

        fold += 1
        current_start = current_start + relativedelta(months=step_months)

        if current_start >= end:
            break

    return windows


def init_wf_log():
    """Create walkforward log file with headers."""
    if not os.path.exists(LOG_WF_PATH):
        with open(LOG_WF_PATH, 'w', encoding='utf-8') as f:
            f.write("# Walk-Forward Training History\n\n")
            f.write("Out-of-sample results from walk-forward retraining.\n\n")
            f.write("| Fold | Date | Symbols | Train Period | Test Period | Final Worth | Total P&L | Sharpe | Max DD | Seed | Notes |\n")
            f.write("|------|------|---------|--------------|-------------|-------------|-----------|--------|--------|------|-------|\n")


def append_wf_log(entry):
    """Append a walkforward result row to the log."""
    with open(LOG_WF_PATH, 'a', encoding='utf-8') as f:
        f.write(
            "| {fold} | {date} | {symbols} | {train} | {test} | {worth:.2f} | {pnl:.2f} | "
            "{sharpe:.2f} | {dd:.2%} | {seed} | {notes} |\n".format(**entry)
        )


def run_walkforward():
    """Execute walk-forward retraining across all folds."""
    cfg = WALKFORWARD_CONFIG
    symbols = cfg["symbols"]
    symbols_str = ",".join(symbols)

    print("=" * 70)
    print("WALK-FORWARD RETRAINING (Multi-Stock PPO)")
    print("=" * 70)
    print(f"Symbols: {symbols_str}")
    print(f"Total Range: {cfg['start_date']} -> {cfg['end_date']}")
    print(f"Train: {cfg['train_years']} years | Test: {cfg['test_months']} months | Step: {cfg['step_months']} months")
    print(f"Timesteps per fold: {cfg['total_timesteps']}")
    print("=" * 70)

    windows = generate_walkforward_windows(cfg)
    print(f"\nTotal folds: {len(windows)}\n")

    init_wf_log()
    _init_log_file()  # Also ensure training_history.md exists

    # Track stitched out-of-sample results
    fold_results = []

    for window in windows:
        fold = window["fold"]
        train_start = window["train_start"]
        train_end = window["train_end"]
        test_start = window["test_start"]
        test_end = window["test_end"]

        print(f"\n{'='*70}")
        print(f"FOLD {fold}/{len(windows)}")
        print(f"Train: {train_start} -> {train_end}")
        print(f"Test:  {test_start} -> {test_end}")
        print(f"{'='*70}")

        try:
            # Train on train window, evaluate on held-out test window
            # Use train_end as val_end too (val is just a sanity checkpoint)
            test_metrics = train_ppo_professional(
                symbols=symbols,
                train_start=train_start,
                train_end=train_end,
                val_start=train_start,
                val_end=train_end,
                test_start=test_start,
                test_end=test_end,
                config_path='configs/env.yaml',
                seed=cfg["seed"],
                total_timesteps=cfg["total_timesteps"],
            )

            # Store result for stitching
            fold_result = {
                "fold": fold,
                "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "symbols": symbols_str,
                "train": f"{train_start} -> {train_end}",
                "test": f"{test_start} -> {test_end}",
                "worth": test_metrics["final_worth"],
                "pnl": test_metrics["pnl"],
                "sharpe": test_metrics["sharpe"],
                "dd": test_metrics["max_dd"],
                "seed": cfg["seed"] if cfg["seed"] is not None else "random",
                "notes": "",
            }
            fold_results.append(fold_result)

            # Append to walkforward log
            append_wf_log(fold_result)

            print(f"\n[FOLD {fold}] TEST -> Worth: {test_metrics['final_worth']:.2f} | "
                  f"P&L: {test_metrics['pnl']:.2f} | Sharpe: {test_metrics['sharpe']:.2f} | "
                  f"Max DD: {test_metrics['max_dd']:.2%}")

        except Exception as e:
            print(f"\n[FOLD {fold}] FAILED: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Summary
    print("\n" + "=" * 70)
    print("WALK-FORWARD SUMMARY")
    print("=" * 70)

    if fold_results:
        total_pnl = sum(r["pnl"] for r in fold_results)
        avg_sharpe = np.mean([r["sharpe"] for r in fold_results])
        avg_dd = np.mean([r["dd"] for r in fold_results])
        positive_folds = sum(1 for r in fold_results if r["pnl"] > 0)

        print(f"Total folds completed: {len(fold_results)}/{len(windows)}")
        print(f"Folds with positive P&L: {positive_folds}/{len(fold_results)}")
        print(f"Cumulative test P&L: {total_pnl:.2f} INR")
        print(f"Average test Sharpe: {avg_sharpe:.2f}")
        print(f"Average test Max DD: {avg_dd:.2%}")

        # Stitched OOS curve
        print("\nStitched Out-of-Sample Equity Curve:")
        running_worth = cfg.get("initial_cash", 10000)
        for r in fold_results:
            running_worth += r["pnl"]
            print(f"  Fold {r['fold']} ({r['test']}): Worth = {running_worth:.2f} INR")

    print("\n" + "=" * 70)
    print(f"Results logged to: {LOG_WF_PATH} and {LOG_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    run_walkforward()
