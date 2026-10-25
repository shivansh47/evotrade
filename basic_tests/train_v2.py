import os
import warnings
import numpy as np
import pandas as pd
import ta
import tensorflow as tf
from tensortrade.env.default import create as create_env
from tensortrade.agents import DQNAgent
from tensortrade.feed.core import DataFeed, Stream
from tensortrade.env.default.actions import BSH
from tensortrade.oms.exchanges import Exchange, ExchangeOptions
from tensortrade.oms.services.execution.simulated import execute_order
from tensortrade.oms.instruments import Instrument
from tensortrade.oms.wallets import Wallet, Portfolio
from tensortrade.env.default.rewards import RiskAdjustedReturns

# Settings for Reliability
n_steps = 2000
n_episodes = 200 # Increased for stability
window_size = 60 # Expanded context for better trend detection
save_path = 'agents_v2/'
initial_cash = 10000

warnings.filterwarnings("ignore")

def add_optimal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add scale-invariant features for reliable profit margin."""
    df = df.copy()

    # Returns
    for p in [1, 4, 12, 24]:
        df[f'ret_{p}'] = np.tanh(df['close'].pct_change(p) * 10)

    # RSI normalized [-1, 1]
    df['rsi'] = (ta.momentum.rsi(df['close'], window=14) - 50) / 50

    # Trend: SMA crossover
    sma_fast = df['close'].rolling(10).mean()
    sma_slow = df['close'].rolling(50).mean()
    df['trend'] = np.tanh((sma_fast - sma_slow) / sma_slow * 20)
    df['price_vs_sma'] = np.tanh((df['close'] - sma_slow) / sma_slow * 10)

    # Volatility
    vol = df['close'].rolling(24).std() / df['close']
    df['vol_norm'] = np.tanh((vol - vol.rolling(72).mean()) / (vol.rolling(72).std() + 1e-10))

    # ATR for volatility context
    df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
    df['atr_norm'] = np.tanh(df['atr'] / df['close'] * 100)

    return df.bfill().ffill()

def load_and_prepare_data(csv_path, stock_symbol):
    print(f"Loading data for {stock_symbol} from {csv_path}...")
    df = pd.read_csv(csv_path)

    if 'Symbol' in df.columns:
        df = df[df['Symbol'] == stock_symbol].copy()
    elif 'symbol' in df.columns:
        df = df[df['symbol'] == stock_symbol].copy()
    else:
        raise ValueError("CSV must contain 'Symbol' or 'symbol' column")

    mapping = {}
    possible = {
        'date': ['date', 'Date', 'timestamp', 'Timestamp'],
        'open': ['open', 'Open'],
        'high': ['high', 'High'],
        'low': ['low', 'Low'],
        'close': ['close', 'Close'],
        'volume': ['volume', 'Volume']
    }
    for target, opts in possible.items():
        for opt in opts:
            if opt in df.columns:
                mapping[opt] = target
                break

    df = df.rename(columns=mapping)
    df = df[['date', 'open', 'high', 'low', 'close', 'volume']]
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True)
    df.reset_index(drop=True, inplace=True)

    print("Generating optimal features...")
    df = add_optimal_features(df)

    return df

def main(stock_symbol):
    try:
        # 1. Data
        df = load_and_prepare_data('nse_data.csv', stock_symbol)

        # Train on a larger slice to cover more regimes
        train_df = df.tail(5000).copy()

        # 2. Streams
        price_stream = Stream.source(train_df['close'].tolist(), dtype="float").rename("INR/STOCK")

        feature_cols = [c for c in train_df.columns if c not in ['date', 'open', 'high', 'low', 'close', 'volume']]
        features = [price_stream] + [
            Stream.source(train_df[col].tolist(), dtype="float").rename(col)
            for col in feature_cols
        ]

        feed = DataFeed(features)
        feed.compile()

        # 3. OMS Setup
        INR = Instrument("INR", precision=2)
        STOCK = Instrument("STOCK", precision=4)

        exchange = Exchange("nse",
                           service=execute_order,
                           options=ExchangeOptions(commission=0.001))(price_stream)

        cash = Wallet(exchange, initial_cash * INR)
        asset = Wallet(exchange, 0 * STOCK)
        portfolio = Portfolio(INR, [cash, asset])

        # 4. Environment
        reward_scheme = RiskAdjustedReturns(
            return_algorithm='sharpe',
            risk_free_rate=0,
            window_size=20
        )
        action_scheme = BSH(cash=cash, asset=asset).attach(reward_scheme)

        env = create_env(
            portfolio=portfolio,
            action_scheme=action_scheme,
            reward_scheme=reward_scheme,
            feed=feed,
            window_size=window_size,
            max_allowed_loss=0.4
        )

        # 5. Agent
        print(f"Training Agent for {stock_symbol} on CPU...")
        agent = DQNAgent(env)
        agent.train(
            batch_size=128, # Increased for stability
            n_steps=n_steps,
            n_episodes=n_episodes,
            save_path=save_path,
            learning_rate=0.0005 # Lowered to prevent catastrophic forgetting
        )

        print("\n" + "="*30)
        print("TRADING REPORT")
        print("="*30)
        print(f"Stock:       {stock_symbol}")
        print(f"Steps:       {n_steps}")
        print(f"Episodes:    {n_episodes}")
        print(f"Initial:     {initial_cash} INR")
        print(f"Final Worth: {portfolio.net_worth:.2f} INR")
        print(f"P&L:         {portfolio.net_worth - initial_cash:.2f} INR")
        print("="*30)

    except Exception as e:
        print(f"FATAL ERROR for {stock_symbol}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Train on one stock first to ensure convergence
    stocks = ['RELIANCE']
    for s in stocks:
        main(s)
