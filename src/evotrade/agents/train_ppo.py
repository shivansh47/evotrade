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
    """
    def __init__(self, tt_env, feed):
        super().__init__()
        self.tt_env = tt_env
        self.feed = feed

        # Define observation space (from TensorTrade feed)
        num_features = len(feed.inputs)
        obs_shape = num_features * tt_env.observer.window_size
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_shape,),
            dtype=np.float32
        )

        # Define action space (BSH: 0=Hold, 1=Buy, 2=Sell)
        self.action_space = gym.spaces.Discrete(3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        result = self.tt_env.reset()
        state = result[0] if isinstance(result, tuple) else result
        flattened_state = np.array(state, dtype=np.float32).flatten()
        return flattened_state, {}

    def step(self, action):
        # Pass action to reward scheme for hold/trade penalty tracking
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
            f.write("# PPO Training History\n\n")
            f.write("This file logs every training run so you can track model growth over time.\n\n")
            f.write("| Date | Symbol | Train Period | Val Period | Test Period | Final Worth | Total P&L | Sharpe | Max DD | Hold | Buy | Sell | Seed | Notes |\n")
            f.write("|------|--------|--------------|------------|-------------|-------------|-----------|--------|--------|------|-----|------|------|-------|\n")


def _append_log(entry):
    """Append a single training result row to the markdown log."""
    with open(LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(
            "| {date} | {symbol} | {train} | {val} | {test} | {worth:.2f} | {pnl:.2f} | "
            "{sharpe:.2f} | {dd:.2f} | {hold} | {buy} | {sell} | {seed} | {notes} |\n".format(**entry)
        )


def build_feed(df, cfg):
    """Build a TensorTrade DataFeed from a processed dataframe slice."""
    feature_cols = [c for c in df.columns if c not in ['date', 'symbol']]
    streams = [Stream.source(df[col].tolist(), dtype="float").rename(col) for col in feature_cols]
    feed = DataFeed(streams)
    feed.compile()
    return feed


def evaluate_model(model, env, tt_env, initial_cash):
    """
    Run a deterministic evaluation episode and return performance metrics.
    """
    obs, _ = env.reset()
    done = False
    action_counts = {0: 0, 1: 0, 2: 0}
    net_worth_history = [tt_env.action_scheme.portfolio.net_worth]

    while not done:
        action, _states = model.predict(obs, deterministic=True)
        action_counts[int(action)] += 1
        obs, reward, terminated, truncated, info = env.step(action)
        net_worth_history.append(tt_env.action_scheme.portfolio.net_worth)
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

    return {
        "final_worth": final_worth,
        "pnl": pnl,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "hold": action_counts[0],
        "buy": action_counts[1],
        "sell": action_counts[2],
    }


def train_ppo_professional(
    symbol,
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
    print(f"Starting PPO Run for {symbol}")
    print(f"   Train: {train_start} -> {train_end}")
    print(f"   Val:   {val_start} -> {val_end}")
    print(f"   Test:  {test_start} -> {test_end}")

    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    processed_path = cfg.get('processed_data_path', 'data/processed/processed_nse.parquet')
    initial_cash = cfg['initial_cash']

    # ------------------------------------------------------------------
    # 1. Training environment
    # ------------------------------------------------------------------
    df_train = pd.read_parquet(processed_path)
    df_train = df_train[(df_train['symbol'] == symbol) &
                        (df_train['date'] >= pd.to_datetime(train_start).tz_localize('UTC')) &
                        (df_train['date'] <= pd.to_datetime(train_end).tz_localize('UTC'))]

    tt_env = make_env(
        symbol=symbol,
        start_date=train_start,
        end_date=train_end,
        cfg=cfg,
        reward_scheme=EvoTradeReward(),  # fresh instance per env
    )
    feed = build_feed(df_train, cfg)
    env = TensorTradeGymWrapper(tt_env, feed)

    # ------------------------------------------------------------------
    # 2. Initialize PPO (random seed unless you pass one)
    # ------------------------------------------------------------------
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.00003,   # Lower LR for stable Sharpe-focused learning
        ent_coef=0.05,           # High entropy: force exploration into Sell/Hold
        n_steps=4096,            # Longer rollouts for better return estimates
        batch_size=256,          # Larger batches for stable gradient updates
        n_epochs=4,              # Fewer epochs to avoid overfitting to batch
        clip_range=0.1,          # Conservative policy updates
        tensorboard_log="./ppo_tensorboard/",
        seed=seed,  # None => different random seed every run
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
    df_val = df_val[(df_val['symbol'] == symbol) &
                    (df_val['date'] >= pd.to_datetime(val_start).tz_localize('UTC')) &
                    (df_val['date'] <= pd.to_datetime(val_end).tz_localize('UTC'))]
    feed_val = build_feed(df_val, cfg)
    tt_env_val = make_env(
        symbol=symbol,
        start_date=val_start,
        end_date=val_end,
        cfg=cfg,
        reward_scheme=EvoTradeReward(),
    )
    env_val = TensorTradeGymWrapper(tt_env_val, feed_val)
    val_metrics = evaluate_model(model, env_val, tt_env_val, initial_cash)
    print(f"[VAL]   Worth: {val_metrics['final_worth']:.2f} | P&L: {val_metrics['pnl']:.2f} | "
          f"Sharpe: {val_metrics['sharpe']:.2f} | Max DD: {val_metrics['max_dd']:.2%}")

    # ------------------------------------------------------------------
    # 5. Test (never seen during training or validation)
    # ------------------------------------------------------------------
    df_test = pd.read_parquet(processed_path)
    df_test = df_test[(df_test['symbol'] == symbol) &
                      (df_test['date'] >= pd.to_datetime(test_start).tz_localize('UTC')) &
                      (df_test['date'] <= pd.to_datetime(test_end).tz_localize('UTC'))]
    feed_test = build_feed(df_test, cfg)
    tt_env_test = make_env(
        symbol=symbol,
        start_date=test_start,
        end_date=test_end,
        cfg=cfg,
        reward_scheme=EvoTradeReward(),
    )
    env_test = TensorTradeGymWrapper(tt_env_test, feed_test)
    test_metrics = evaluate_model(model, env_test, tt_env_test, initial_cash)
    print(f"[TEST]  Worth: {test_metrics['final_worth']:.2f} | P&L: {test_metrics['pnl']:.2f} | "
          f"Sharpe: {test_metrics['sharpe']:.2f} | Max DD: {test_metrics['max_dd']:.2%}")

    # ------------------------------------------------------------------
    # 6. Save model
    # ------------------------------------------------------------------
    model.save(f"ppo_{symbol}_model")

    # ------------------------------------------------------------------
    # 7. Log to markdown history for future reference
    # ------------------------------------------------------------------
    _init_log_file()
    entry = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "symbol": symbol,
        "train": f"{train_start} -> {train_end}",
        "val": f"{val_start} -> {val_end}",
        "test": f"{test_start} -> {test_end}",
        "worth": test_metrics["final_worth"],
        "pnl": test_metrics["pnl"],
        "sharpe": test_metrics["sharpe"],
        "dd": test_metrics["max_dd"],
        "hold": test_metrics["hold"],
        "buy": test_metrics["buy"],
        "sell": test_metrics["sell"],
        "seed": seed if seed is not None else "random",
        "notes": "",
    }
    _append_log(entry)

    print("\n" + "=" * 40)
    print("PPO TRAINING REPORT")
    print("=" * 40)
    print(f"Stock:        {symbol}")
    print(f"Train:        {train_start} -> {train_end}")
    print(f"Val:          {val_start} -> {val_end}")
    print(f"Test:         {test_start} -> {test_end}")
    print(f"Final Worth:  {test_metrics['final_worth']:.2f} INR")
    print(f"Total P&L:    {test_metrics['pnl']:.2f} INR")
    print(f"Sharpe:       {test_metrics['sharpe']:.2f}")
    print(f"Max Drawdown: {test_metrics['max_dd']:.2%}")
    print(f"Actions:      Hold={test_metrics['hold']}, Buy={test_metrics['buy']}, Sell={test_metrics['sell']}")
    print(f"Seed:         {seed if seed is not None else 'random'}")
    print(f"Logged to:    {LOG_PATH}")
    print("=" * 40)


if __name__ == "__main__":
    train_ppo_professional(
        symbol="RELIANCE",
        train_start="2014-01-01",
        train_end="2020-12-31",
        val_start="2021-01-01",
        val_end="2022-12-31",
        test_start="2023-01-01",
        test_end="2024-12-31",
        seed=None,            # random seed each run for exploration
        total_timesteps=2000000,
    )
