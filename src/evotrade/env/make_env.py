import os
import pandas as pd
import yaml
from typing import Union, List, Optional

from tensortrade.env.default import create as create_env
from tensortrade.feed.core import DataFeed, Stream
from tensortrade.oms.exchanges import Exchange, ExchangeOptions
from tensortrade.oms.services.execution.simulated import execute_order
from tensortrade.oms.instruments import Instrument
from tensortrade.oms.wallets import Wallet, Portfolio
from tensortrade.env.default.actions import BSH, TargetWeightActionScheme
from tensortrade.env.default.rewards import TensorTradeRewardScheme


class _NullReward(TensorTradeRewardScheme):
    """No-op reward scheme used when no reward_scheme is provided."""
    def get_reward(self, portfolio) -> float:
        return 0.0


def make_env(symbols: Union[str, List[str]],
             start_date: str,
             end_date: str,
             cfg: dict,
             reward_scheme=None) -> any:
    """
    Factory function to create a TensorTrade environment for one or more symbols.

    Parameters
    ----------
    symbols : str or List[str]
        Single symbol (backward compatible) or list of symbols for multi-stock.
    start_date, end_date : str
        Date range for training/testing.
    cfg : dict
        Environment configuration.
    reward_scheme : optional
        Reward scheme to attach.

    Returns
    -------
    TradingEnv
    """
    # Normalize to list
    if isinstance(symbols, str):
        symbols = [symbols]

    # --- 1. Data Slicing ---
    processed_path = cfg.get('processed_data_path', 'data/processed/processed_nse.parquet')
    df = pd.read_parquet(processed_path)

    # Filter by symbols and dates
    df = df[(df['symbol'].isin(symbols)) &
            (df['date'] >= pd.to_datetime(start_date).tz_localize('UTC')) &
            (df['date'] <= pd.to_datetime(end_date).tz_localize('UTC'))]

    if df.empty:
        raise ValueError(f"No data found for {symbols} between {start_date} and {end_date}")

    # --- 2. Instruments, Exchanges, Wallets ---
    INR = Instrument("INR", precision=cfg['precision_inr'])
    stock_instruments = {}
    stock_wallets = {}
    all_price_streams = []

    # Create ONE exchange with ALL price streams (so orders can lock funds from any wallet)
    primary_symbol = symbols[0]
    primary_df = df[df['symbol'] == primary_symbol].sort_values('date').reset_index(drop=True)

    for sym in symbols:
        sym_df = df[df['symbol'] == sym].sort_values('date').reset_index(drop=True)

        # Price stream for this symbol
        price_stream = Stream.source(
            sym_df['close'].tolist(), dtype="float"
        ).rename(f"INR/{sym}")
        all_price_streams.append(price_stream)

        # Create instrument
        stock_instruments[sym] = Instrument(sym, precision=cfg['precision_stock'])

    # Single exchange with all price streams
    exchange = Exchange(
        "nse",
        service=execute_order,
        options=ExchangeOptions(commission=cfg['commission_pct'])
    )(*all_price_streams)

    # Cash wallet on the exchange
    cash = Wallet(
        exchange,
        cfg['initial_cash'] * INR
    )

    # Stock wallets on the same exchange
    for sym in symbols:
        stock_wallets[sym] = Wallet(
            exchange,
            0 * stock_instruments[sym]
        )

    # Portfolio with cash + one wallet per stock
    portfolio_wallets = [cash] + list(stock_wallets.values())
    portfolio = Portfolio(INR, portfolio_wallets)

    # --- 3. Build Observation Streams ---
    streams = []

    # Feature streams per symbol (OHLCV + indicators)
    for sym in symbols:
        sym_df = df[df['symbol'] == sym].sort_values('date').reset_index(drop=True)
        feature_cols = [c for c in sym_df.columns if c not in ['date', 'symbol']]

        for col in feature_cols:
            stream_name = f"{sym}_{col}"
            streams.append(
                Stream.source(sym_df[col].tolist(), dtype="float").rename(stream_name)
            )

    # Balance sensor streams so agent knows current holdings (for continuous actions)
    cash_balance_sensor = Stream.sensor(
        cash,
        lambda w: float(w.balance.as_float()),
        dtype="float"
    ).rename("cash_balance")
    streams.append(cash_balance_sensor)

    for sym in symbols:
        streams.append(
            Stream.sensor(
                stock_wallets[sym],
                lambda w, s=sym: float(w.balance.as_float()),
                dtype="float"
            ).rename(f"{sym}_balance")
        )

    # Compile feed
    feed = DataFeed(streams)
    feed.compile()

    # --- 4. Action Scheme ---
    if len(symbols) == 1:
        # Single stock: use discrete BSH
        asset = stock_wallets[symbols[0]]
        action_scheme = BSH(cash=cash, asset=asset)
    else:
        # Multi-stock: use continuous target-weight scheme
        action_scheme = TargetWeightActionScheme(
            cash=cash,
            assets=stock_wallets,
            min_trade_pct=cfg.get('min_trade_pct', 0.01)
        )

    # Ensure reward_scheme is never None
    if reward_scheme is None:
        reward_scheme = _NullReward()

    action_scheme = action_scheme.attach(reward_scheme)

    # --- 5. Environment Assembly ---
    env = create_env(
        portfolio=portfolio,
        action_scheme=action_scheme,
        reward_scheme=reward_scheme,
        feed=feed,
        window_size=cfg['window_size'],
        max_allowed_loss=cfg['max_allowed_loss']
    )

    return env


if __name__ == "__main__":
    # Quick test to verify the factory
    print("Testing make_env factory (multi-stock)...")
    with open('configs/env.yaml', 'r') as f:
        env_cfg = yaml.safe_load(f)

    try:
        # Test single symbol (backward compatible)
        test_env = make_env(
            symbols="RELIANCE",
            start_date="2020-01-01",
            end_date="2022-12-31",
            cfg=env_cfg
        )
        print("Single-symbol environment created successfully!")
        print(f"Observation space: {test_env.observation_space}")
        print(f"Action space: {test_env.action_space}")

        # Test multi-symbol
        test_env_multi = make_env(
            symbols=["RELIANCE", "TCS", "HDFCBANK"],
            start_date="2020-01-01",
            end_date="2022-12-31",
            cfg=env_cfg
        )
        print("\nMulti-symbol environment created successfully!")
        print(f"Observation space: {test_env_multi.observation_space}")
        print(f"Action space: {test_env_multi.action_space}")
        print(f"Portfolio wallets: {len(test_env_multi.action_scheme.portfolio.wallets)}")
        for w in test_env_multi.action_scheme.portfolio.wallets:
            print(f"  - {w.instrument.symbol}: precision={w.instrument.precision}")
    except Exception as e:
        print(f"Factory test failed: {e}")
        import traceback
        traceback.print_exc()
