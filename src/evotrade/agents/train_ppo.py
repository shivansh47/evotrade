import os
import sys

# Ensure the repo root is on the path so `tensortrade` and `src.evotrade`
# can be imported no matter where this script is launched from.
_repo_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..')
)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import yaml
import numpy as np
import pandas as pd
import gymnasium as gym
from datetime import datetime
from stable_baselines3 import PPO
from tensortrade.feed.core import Stream, DataFeed
from src.evotrade.env.make_env import make_env
from src.evotrade.env.rewards import EvoTradeReward

LOG_PATH = "training_history.md"


class TensorTradeGymWrapper(gym.Env):
    """
    Wraps a TensorTrade environment to make it compatible with Stable-Baselines3 (Gymnasium API).
    Supports both discrete (single-stock BSH) and continuous (multi-stock target-weight) action spaces.
    """
    def __init__(self, tt_env, feed):
        super().__init__()
        self.tt_env = tt_env
        self.feed = feed

        # Observation space from TensorTrade feed
        num_features = len(feed.inputs)
        obs_shape = num_features * tt_env.observer.window_size
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_shape,),
            dtype=np.float32
        )

        # Use the underlying env's action space (Discrete for single-stock, Box for multi-stock)
        self.action_space = tt_env.action_space

        # Track whether action space is continuous
        self._is_continuous = isinstance(self.action_space, gym.spaces.Box)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        result = self.tt_env.reset()
        state = result[0] if isinstance(result, tuple) else result
        flattened_state = np.array(state, dtype=np.float32).flatten()
        return flattened_state, {}

    def step(self, action):
        # Pass action to reward scheme for tracking
        if hasattr(self.tt_env, 'reward_scheme') and self.tt_env.reward_scheme:
            self.tt_env.reward_scheme.on_action(action)

        step_result = self.tt_env.step(action)

        if len(step_result) == 5:
            next_state, reward, terminated, truncated, _ = step_result
        else:
            next_state, reward, done, _ = step_result
            terminated = done
            truncated = False

        flattened_state = np.array(next_state, dtype=np.float32).flatten()
        return flattened_state, float(reward), terminated, truncated, {}


def _init_log_file():
    """Create the markdown log file with headers if it doesn't exist."""
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, 'w', encoding='utf-8') as f:
            f.write("# PPO Training History (Multi-Stock)\n\n")
            f.write("This file logs every training run so you can track model growth over time.\n\n")
            f.write("| Date | Symbols | Train Period | Val Period | Test Period | Final Worth | Total P&L | Sharpe | Max DD | Seed | Notes |\n")
            f.write("|------|---------|--------------|------------|-------------|-------------|-----------|--------|--------|------|-------|\n")


def _append_log(entry):
    """Append a single training result row to the markdown log."""
    with open(LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(
            "| {date} | {symbols} | {train} | {val} | {test} | {worth:.2f} | {pnl:.2f} | "
            "{sharpe:.2f} | {dd:.2%} | {seed} | {notes} |\n".format(**entry)
        )


def build_feed(df, cfg, symbols):
    """Build a TensorTrade DataFeed from a processed dataframe slice (multi-symbol aware)."""
    # Use symbol-prefixed columns as they appear in make_env's observation
    streams = []
    for sym in symbols:
        sym_df = df[df['symbol'] == sym].sort_values('date').reset_index(drop=True)
        feature_cols = [c for c in sym_df.columns if c not in ['date', 'symbol']]
        for col in feature_cols:
            stream_name = f"{sym}_{col}"
            streams.append(
                Stream.source(sym_df[col].tolist(), dtype="float").rename(stream_name)
            )
    # Add balance sensor streams (matching make_env)
    streams.append(
        Stream.source([0.0] * len(df), dtype="float").rename("cash_balance")
    )
    for sym in symbols:
        streams.append(
            Stream.source([0.0] * len(df), dtype="float").rename(f"{sym}_balance")
        )
    feed = DataFeed(streams)
    feed.compile()
    return feed


def evaluate_model(model, env, tt_env, initial_cash, symbols):
    """
    Run a deterministic evaluation episode and return performance metrics.
    Works with both discrete and continuous action spaces.
    """
    obs, _ = env.reset()
    done = False
    net_worth_history = [float(tt_env.action_scheme.portfolio.net_worth)]
    weight_history = []  # Track target weights for multi-stock

    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        net_worth_history.append(float(tt_env.action_scheme.portfolio.net_worth))

        # Track target weights if continuous
        if hasattr(tt_env.action_scheme, 'last_target_weights'):
            weight_history.append(tt_env.action_scheme.last_target_weights.copy())

        done = terminated or truncated

    final_worth = float(net_worth_history[-1])
    pnl = final_worth - float(initial_cash)

    # Annualised Sharpe (assumes daily returns)
    returns = np.diff(net_worth_history) / net_worth_history[:-1]
    if len(returns) > 0 and np.std(returns) > 0:
        sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(252))
    else:
        sharpe = 0.0

    # Maximum drawdown
    peak = np.maximum.accumulate(net_worth_history)
    drawdown = (peak - np.array(net_worth_history)) / peak
    max_dd = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

    # Compute average target weights per symbol (for multi-stock reporting)
    avg_weights = {}
    if weight_history:
        for sym in symbols:
            avg_weights[sym] = float(np.mean([w.get(sym, 0.0) for w in weight_history]))

    return {
        "final_worth": final_worth,
        "pnl": pnl,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "avg_weights": avg_weights,
    }


def train_ppo_professional(
    symbols,
    train_start,
    train_end,
    val_start,
    val_end,
    test_start,
    test_end,
    config_path='configs/env.yaml',
    seed=42,
    total_timesteps=1000000,
):
    if isinstance(symbols, str):
        symbols = [symbols]
    symbols_str = ",".join(symbols)

    print(f"Starting PPO Run for {symbols_str}")
    print(f"   Train: {train_start} -> {train_end}")
    print(f"   Val:   {val_start} -> {val_end}")
    print(f"   Test:  {test_start} -> {test_end}")

    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    processed_path = cfg.get('processed_data_path', 'data/processed/processed_nse.parquet')
    initial_cash = cfg['initial_cash']

    # ------------------------------------------------------------------
    # 1. Training environment (multi-stock)
    # ------------------------------------------------------------------
    df_train = pd.read_parquet(processed_path)
    df_train = df_train[(df_train['symbol'].isin(symbols)) &
                        (df_train['date'] >= pd.to_datetime(train_start).tz_localize('UTC')) &
                        (df_train['date'] <= pd.to_datetime(train_end).tz_localize('UTC'))]

    tt_env = make_env(
        symbols=symbols,
        start_date=train_start,
        end_date=train_end,
        cfg=cfg,
        reward_scheme=EvoTradeReward(),
    )
    feed = build_feed(df_train, cfg, symbols)
    env = TensorTradeGymWrapper(tt_env, feed)

    # ------------------------------------------------------------------
    # 2. Initialize PPO (handles both Discrete and Box action spaces)
    # ------------------------------------------------------------------
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.00003,
        ent_coef=0.05,
        n_steps=4096,
        batch_size=256,
        n_epochs=4,
        clip_range=0.1,
        tensorboard_log="./ppo_tensorboard/",
        seed=seed,
    )

    # ------------------------------------------------------------------
    # 3. Training
    # ------------------------------------------------------------------
    print("Training in progress...")
    model.learn(total_timesteps=total_timesteps)

    # ------------------------------------------------------------------
    # 4. Validation (held-out during training)
    # ------------------------------------------------------------------
    df_val = pd.read_parquet(processed_path)
    df_val = df_val[(df_val['symbol'].isin(symbols)) &
                    (df_val['date'] >= pd.to_datetime(val_start).tz_localize('UTC')) &
                    (df_val['date'] <= pd.to_datetime(val_end).tz_localize('UTC'))]
    feed_val = build_feed(df_val, cfg, symbols)
    tt_env_val = make_env(
        symbols=symbols,
        start_date=val_start,
        end_date=val_end,
        cfg=cfg,
        reward_scheme=EvoTradeReward(),
    )
    env_val = TensorTradeGymWrapper(tt_env_val, feed_val)
    val_metrics = evaluate_model(model, env_val, tt_env_val, initial_cash, symbols)
    print(f"[VAL]   Worth: {val_metrics['final_worth']:.2f} | P&L: {val_metrics['pnl']:.2f} | "
          f"Sharpe: {val_metrics['sharpe']:.2f} | Max DD: {val_metrics['max_dd']:.2%}")

    # ------------------------------------------------------------------
    # 5. Test (never seen during training or validation)
    # ------------------------------------------------------------------
    df_test = pd.read_parquet(processed_path)
    df_test = df_test[(df_test['symbol'].isin(symbols)) &
                      (df_test['date'] >= pd.to_datetime(test_start).tz_localize('UTC')) &
                      (df_test['date'] <= pd.to_datetime(test_end).tz_localize('UTC'))]
    feed_test = build_feed(df_test, cfg, symbols)
    tt_env_test = make_env(
        symbols=symbols,
        start_date=test_start,
        end_date=test_end,
        cfg=cfg,
        reward_scheme=EvoTradeReward(),
    )
    env_test = TensorTradeGymWrapper(tt_env_test, feed_test)
    test_metrics = evaluate_model(model, env_test, tt_env_test, initial_cash, symbols)
    print(f"[TEST]  Worth: {test_metrics['final_worth']:.2f} | P&L: {test_metrics['pnl']:.2f} | "
          f"Sharpe: {test_metrics['sharpe']:.2f} | Max DD: {test_metrics['max_dd']:.2%}")

    # ------------------------------------------------------------------
    # 6. Save model
    # ------------------------------------------------------------------
    model.save(f"ppo_{symbols_str.replace(',', '_')}_model")

    # ------------------------------------------------------------------
    # 7. Log to markdown history for future reference
    # ------------------------------------------------------------------
    _init_log_file()
    avg_weights_str = ",".join([f"{s}={w:.2f}" for s, w in test_metrics.get('avg_weights', {}).items()])
    entry = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "symbols": symbols_str,
        "train": f"{train_start} -> {train_end}",
        "val": f"{val_start} -> {val_end}",
        "test": f"{test_start} -> {test_end}",
        "worth": test_metrics["final_worth"],
        "pnl": test_metrics["pnl"],
        "sharpe": test_metrics["sharpe"],
        "dd": test_metrics["max_dd"],
        "seed": seed if seed is not None else "random",
        "notes": avg_weights_str,
    }
    _append_log(entry)

    print("\n" + "=" * 50)
    print("PPO TRAINING REPORT (Multi-Stock)")
    print("=" * 50)
    print(f"Symbols:    {symbols_str}")
    print(f"Train:      {train_start} -> {train_end}")
    print(f"Val:        {val_start} -> {val_end}")
    print(f"Test:       {test_start} -> {test_end}")
    print(f"Final Worth: {test_metrics['final_worth']:.2f} INR")
    print(f"Total P&L:   {test_metrics['pnl']:.2f} INR")
    print(f"Sharpe:      {test_metrics['sharpe']:.2f}")
    print(f"Max Drawdown: {test_metrics['max_dd']:.2%}")
    if test_metrics.get('avg_weights'):
        print(f"Avg Weights: {avg_weights_str}")
    print(f"Seed:        {seed if seed is not None else 'random'}")
    print(f"Logged to:   {LOG_PATH}")
    print("=" * 50)

    return test_metrics


if __name__ == "__main__":
    train_ppo_professional(
        symbols=["RELIANCE", "TCS", "HDFCBANK"],
        train_start="2014-01-01",
        train_end="2020-12-31",
        val_start="2021-01-01",
        val_end="2022-12-31",
        test_start="2023-01-01",
        test_end="2024-12-31",
        seed=None,
        total_timesteps=2000000,
    )
