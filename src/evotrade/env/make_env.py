import os
import pandas as pd
import yaml
from typing import Tuple, Optional

from tensortrade.env.default import create as create_env
from tensortrade.feed.core import DataFeed, Stream
from tensortrade.oms.exchanges import Exchange, ExchangeOptions
from tensortrade.oms.services.execution.simulated import execute_order
from tensortrade.oms.instruments import Instrument
from tensortrade.oms.wallets import Wallet, Portfolio
from tensortrade.env.default.actions import BSH

def make_env(symbol: str,
             start_date: str,
             end_date: str,
             cfg: dict,
             reward_scheme=None) -> any:
    """
    Factory function to create a fresh TensorTrade environment for a specific
    symbol and date range. This prevents data leakage in walk-forward analysis.
    """

    # --- 1. Data Slicing ---
    # Load pre-processed data
    processed_path = cfg.get('processed_data_path', 'data/processed/processed_nse.parquet')
    df = pd.read_parquet(processed_path)

    # Filter by symbol and dates
    df = df[(df['symbol'] == symbol) &
            (df['date'] >= pd.to_datetime(start_date).tz_localize('UTC')) &
            (df['date'] <= pd.to_datetime(end_date).tz_localize('UTC'))]

    if df.empty:
        raise ValueError(f"No data found for {symbol} between {start_date} and {end_date}")

    # Create streams: Price stream is the primary reference for the exchange
    price_stream = Stream.source(df['close'].tolist(), dtype="float").rename(f"INR/{symbol}")

    # All other columns (indicators) become feature streams
    # We exclude 'date' and 'symbol' from features
    feature_cols = [c for c in df.columns if c not in ['date', 'symbol']]
    streams = [
        Stream.source(df[col].tolist(), dtype="float").rename(col)
        for col in feature_cols
    ]

    # The feed is the collection of all streams the agent will observe
    feed = DataFeed(streams)
    feed.compile()

    # --- 2. OMS (Order Management System) Setup ---
    # Precision 0 for stocks means no fractional shares (NSE requirement)
    INR = Instrument("INR", precision=cfg['precision_inr'])
    STOCK = Instrument(symbol, precision=cfg['precision_stock'])

    # Simulated exchange with commission from config
    exchange = Exchange(
        "nse",
        service=execute_order,
        options=ExchangeOptions(commission=cfg['commission_pct'])
    )(price_stream)

    # Initial Wallet setup
    cash = Wallet(exchange, cfg['initial_cash'] * INR)
    asset = Wallet(exchange, 0 * STOCK)
    portfolio = Portfolio(INR, [cash, asset])

    # --- 3. Environment Assembly ---
    # Use BSH (Buy, Sell, Hold) action scheme
    # Attach reward_scheme if provided (e.g., our custom EvoTrade reward)
    action_scheme = BSH(cash=cash, asset=asset)
    if reward_scheme:
        action_scheme = action_scheme.attach(reward_scheme)

    env = create_env(
        portfolio=portfolio,
        action_scheme=action_scheme,
        reward_scheme=reward_scheme, # Passed to env for tracking
        feed=feed,
        window_size=cfg['window_size'],
        max_allowed_loss=cfg['max_allowed_loss']
    )

    return env

if __name__ == "__main__":
    # Quick test to verify the factory
    print("Testing make_env factory...")
    with open('configs/env.yaml', 'r') as f:
        env_cfg = yaml.safe_load(f)

    try:
        # Test with a slice of data (dates should match your CSV)
        test_env = make_env(
            symbol="RELIANCE",
            start_date="2020-01-01",
            end_date="2022-12-31",
            cfg=env_cfg
        )
        print("Environment created successfully!")
        print(f"Observation space: {test_env.observation_space}")
        print(f"Action space: {test_env.action_space}")
    except Exception as e:
        print(f"Factory test failed: {e}")
