# Training Context: EvoTrade PPO Agent

## Project Goal
Implement a profitable RL trading agent using TensorTrade and Stable-Baselines3 (PPO) for NSE equity data (RELIANCE).

## Current Stack
- **Frameworks**: TensorTrade, Stable-Baselines3, Gymnasium.
- **Environment**: Walk-forward architecture, BSH (Buy, Sell, Hold) action scheme.
- **Data**: NSE processed parquet files, UTC timestamps.
- **Python**: 3.12 (critical requirement for TensorTrade).

## Iteration History & Findings

### 1. Basic Setup
- Initial training on 3 years of data (2020-2022) with 100k timesteps resulted in a loss (~ -875 INR).
- Fixed observation shape mismatch by flattening `(window, features)` to 1D.
- Solved timezone mismatches between naive and UTC timestamps.

### 2. Data & Step Expansion
- Expanded training to 10 years of data (2014-2024).
- Increased timesteps to 1M.
- Result: Loss decreased but persisted (~ -283 INR).

### 3. Reward Engineering (The "Deadlock" Phase)
- **Issue**: Agent stuck in "Safe Mode" (Hold only).
- **Attempt 1**: Lowered `lambda_drawdown` (0.1 $\rightarrow$ 0.01) to reduce fear of loss.
- **Attempt 2**: Added `ent_coef=0.01` to PPO to force exploration.
- **Attempt 3**: Reward Scaling (10x) to make profit signals stronger.
- **Attempt 4**: Peak-Net-Worth Bonus added to reward breaking previous records.
- **Attempt 5**: "Force Trade" logic:
    - `lambda_drawdown` $\rightarrow$ 0.0.
    - Added `hold_penalty` (small penalty for action 0).
    - Added `trade_bonus` (reward for action 1 or 2).
- **Finding**: Despite these changes, P&L remained identical to the decimal (-283.84 INR), suggesting a potential execution or caching issue.

### 4. Debugging the "Impossible" Result
- Created `train_ppo_v2.py` to bypass possible cached state.
- Verified with debug prints that actions (1, 2) are being taken, yet final P&L remains static.
- Suspected failure in action execution or evaluation loop logic.

## Current Configuration (v2)
- **Learning Rate**: 0.0001 (lowered for stability).
- **Entropy Coef**: 0.01.
- **Timesteps**: 1,000,000.
- **Data Range**: 2014-01-01 to 2024-12-31.
- **Reward Formula**: `(diff_sharpe - (lambda_dd * drawdown) + peak_bonus - hold_penalty + trade_bonus) * 10.0`

## Pending Tasks / Hypotheses
- Verify if `tt_env.step(action)` actually modifies the portfolio during the evaluation phase.
- Check for "Deadly Hold" (agent trades but positions are too small/incorrect to affect net worth).
- Investigate if the `TensorTradeGymWrapper` is correctly passing actions to the underlying `tt_env`.
