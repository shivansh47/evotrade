
import sys
sys.path.insert(0, r'C:\Users\xtrex\tensortrade-repo')
from src.evotrade.agents.train_ppo import train_ppo_professional

train_ppo_professional(
    symbol="RELIANCE",
    train_start="2014-01-01",
    train_end="2020-12-31",
    val_start="2021-01-01",
    val_end="2022-12-31",
    test_start="2023-01-01",
    test_end="2024-12-31",
    seed=777,
    total_timesteps=1000000,
)
