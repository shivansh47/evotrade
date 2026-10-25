import pandas as pd
import numpy as np
import yaml
from src.evotrade.env.make_env import make_env

def run_buy_and_hold(symbol, start_date, end_date, cfg):
    """
    Baseline: Buy and Hold.
    Buys as much as possible on day 1 and holds until the end.
    """
    env = make_env(symbol, start_date, end_date, cfg)
    portfolio = env.portfolio

    # Initial Buy: Use all cash to buy asset
    # In TensorTrade, we can simulate this by manually updating the wallet
    # or running one 'Buy' action.
    # For a pure baseline, we calculate the final value:

    df = pd.read_parquet(cfg['processed_data_path'])
    df = df[(df['symbol'] == symbol) &
            (df['date'] >= pd.to_datetime(start_date)) &
            (df['date'] <= pd.to_datetime(end_date))]

    initial_price = df['close'].iloc[0]
    final_price = df['close'].iloc[-1]

    initial_cash = cfg['initial_cash']
    # Buy shares (ignoring commission for a moment, or applying it)
    shares = (initial_cash * (1 - cfg['commission_pct'])) / initial_price
    final_value = shares * final_price * (1 - cfg['commission_pct'])

    return final_value

if __name__ == "__main__":
    with open('configs/env.yaml', 'r') as f:
        env_cfg = yaml.safe_load(f)

    # Need to add processed_data_path to env_cfg for this to work
    env_cfg['processed_data_path'] = 'data/processed/processed_nse.parquet'

    val = run_buy_and_hold("RELIANCE", "2020-01-01", "2022-12-31", env_cfg)
    print(f"Buy and Hold Final Value: {val:.2f} INR")
