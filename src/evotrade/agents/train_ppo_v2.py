import os
import yaml
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from src.evotrade.env.make_env import make_env
from src.evotrade.env.rewards import EvoTradeReward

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
        # DEBUG: Print action every 1000 steps to verify movement
        if not hasattr(self, '_step_count'):
            self._step_count = 0
        self._step_count += 1
        if self._step_count % 1000 == 0:
            print(f"Step {self._step_count} | Action: {action}")

        step_result = self.tt_env.step(action)

        if len(step_result) == 5:
            next_state, reward, terminated, truncated, _ = step_result
        else:
            next_state, reward, done, _ = step_result
            terminated = done
            truncated = False

        flattened_state = np.array(next_state, dtype=np.float32).flatten()
        return flattened_state, float(reward), terminated, truncated, {}

def train_ppo_professional(symbol, start_date, end_date, config_path='configs/env.yaml'):
    print(f"🚀 Starting NEW v2 PPO Run for {symbol} using Stable-Baselines3...")

    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # 1. Setup Custom Reward
    reward_scheme = EvoTradeReward()

    # 2. Create TensorTrade Env via Factory
    tt_env = make_env(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        cfg=cfg,
        reward_scheme=reward_scheme
    )

    import pandas as pd
    processed_path = cfg.get('processed_data_path', 'data/processed/processed_nse.parquet')
    df = pd.read_parquet(processed_path)
    df = df[(df['symbol'] == symbol) &
            (df['date'] >= pd.to_datetime(start_date).tz_localize('UTC')) &
            (df['date'] <= pd.to_datetime(end_date).tz_localize('UTC'))]

    from tensortrade.feed.core import Stream, DataFeed
    feature_cols = [c for c in df.columns if c not in ['date', 'symbol']]
    streams = [Stream.source(df[col].tolist(), dtype="float").rename(col) for col in feature_cols]
    feed = DataFeed(streams)
    feed.compile()

    # 3. Wrap for Gymnasium/SB3
    env = TensorTradeGymWrapper(tt_env, feed)

    # 4. Initialize PPO Agent from SB3
    # Using lower learning rate and higher entropy to break passive deadlock
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0001, ent_coef=0.01, tensorboard_log="./ppo_tensorboard_v2/")

    # 5. Training
    print("Training in progress...")
    model.learn(total_timesteps=1000000)

    # 6. Save Model
    model.save(f"ppo_{symbol}_model_v2")

    # 7. Final Evaluation
    obs, _ = env.reset()
    done = False
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    final_worth = tt_env.action_scheme.portfolio.net_worth

    print("\n" + "="*30)
    print("PPO v2 PROFESSIONAL REPORT")
    print("="*30)
    print(f"Stock:       {symbol}")
    print(f"Final Worth: {final_worth:.2f} INR")
    print(f"Total P&L:    {final_worth - cfg['initial_cash']:.2f} INR")
    print("="*30)

if __name__ == "__main__":
    train_ppo_professional(
        symbol="RELIANCE",
        start_date="2014-01-01",
        end_date="2024-12-31"
    )
