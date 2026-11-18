# PROJECT SYNOPSIS

**Project Title:** EvoTrade: A Deep Reinforcement Learning Trading Agent for NSE-Listed Indian Equities

**Student:** [Your Name]  
**Guide:** [Guide Name]  
**Department:** Computer Science & Engineering  
**Institution:** [College/University Name]  
**Academic Year:** 2026–2027  
**Domain:** Reinforcement Learning / Algorithmic Trading / Quantitative Finance  

---

## ABSTRACT

Algorithmic trading systems traditionally rely on static, human-crafted rules that fail to adapt to changing market regimes. Deep Reinforcement Learning (DRL) enables an agent to learn an optimal trading policy through trial-and-error interaction with a simulated market, maximizing cumulative reward without explicit entry/exit programming. EvoTrade is a capstone project that builds a DRL-based trading agent for NSE-listed Indian equities (RELIANCE) using TensorTrade as the simulation environment and Stable-Baselines3 Proximal Policy Optimization (PPO) as the learning algorithm.

This synopsis documents the system design, reward engineering, training methodology, and a critical bug fix in the BSH (Buy/Sell/Hold) action scheme that previously locked the agent out of the market after its first sell. The project implements a train/validation/test split for unbiased evaluation and logs per-run results (P&L, Sharpe ratio, max drawdown, action distribution) to `training_history.md` for reproducibility.

---

## 1. INTRODUCTION

### 1.1 Background
The Indian equity market, particularly the National Stock Exchange (NSE), is increasingly dominated by algorithmic and high-frequency trading. Retail and institutional participants alike seek adaptive systems that can respond to dynamic price movements, transaction costs, and risk constraints. Conventional technical analysis and rule-based bots operate on fixed heuristics (e.g., "buy when RSI < 30") and cannot learn from new market regimes.

Reinforcement Learning (RL) frames trading as a sequential decision-making problem: an agent observes market state, takes actions (Buy, Sell, Hold), and receives scalar rewards based on portfolio performance. Over many episodes, the agent discovers policies that maximize long-term wealth rather than short-term price direction.

### 1.2 Problem Statement
Existing trading automation faces several limitations:
- **Static strategies:** Rule-based systems do not adapt to volatility regime changes.
- **No risk adjustment:** Objectives often optimize raw return, ignoring drawdown and transaction costs.
- **Lookahead bias & overfitting:** Models are frequently trained and tested on the same data, inflating performance.
- **Action-scheme bugs:** In the TensorTrade BSH implementation, the agent could become permanently locked out of trading after a single sell due to stale action-state logic.

EvoTrade addresses these by combining DRL with a risk-adjusted reward, a held-out test split, and a corrected action execution path.

### 1.3 Significance of the Study
- Provides a working template for DRL-based trading on NSE equities.
- Demonstrates the importance of environment correctness (BSH bug fix) before hyperparameter tuning.
- Establishes a reproducible logging pipeline (`training_history.md`) for tracking model growth across seeds and runs.
- Serves as a foundation for walk-forward retraining and multi-asset extensions.

### 1.4 Scope
- Single-stock universe: RELIANCE (NSE).
- Discrete action space: Hold, Buy, Sell (proportion 1.0 of available balance).
- Timeframe: 2014–2024, split into train/validation/test.
- Cost model: Configurable commission percentage; excludes STT, stamp duty, slippage (future work).
- No fractional shares: Instrument precision set to 0.

### 1.5 Limitations
- Results vary across random seeds; single-run performance is not conclusive.
- Single asset limits diversification insights.
- Backtest is simulated; no live brokerage integration.

---

## 2. REVIEW OF LITERATURE

### 2.1 Reinforcement Learning in Financial Trading
Early work by Moody and Saffell (2001) demonstrated that direct reinforcement learning can learn trading policies without price prediction, optimizing portfolio return directly. Subsequent research has applied Q-learning, DQN, and policy-gradient methods to equities, futures, and cryptocurrency markets.

### 2.2 Deep Reinforcement Learning Algorithms
- **DQN (Mnih et al., 2013):** Value-based, suitable for discrete actions but unstable with continuous or high-dimensional spaces.
- **A2C/A3C:** Actor-critic methods with parallel workers; effective but sample-inefficient.
- **PPO (Schulman et al., 2017):** Policy-gradient method with clipped surrogate objective. Balances stability and implementation simplicity, making it a standard choice for discrete-control tasks such as trading.

### 2.3 Trading Frameworks & Environments
- **TensorTrade:** Open-source Python framework providing action schemes (BSH, SimpleOrders), reward schemes, observers, and a full Order Management System (OMS) simulating wallets, exchanges, brokers, and execution with commissions.
- **FinRL:** Popular library for financial RL; however, the project team found it unsuitable for this use case and migrated to TensorTrade.
- **Stable-Baselines3:** Reliable implementation of PPO, A2C, DQN, and other RL algorithms with Gymnasium compatibility.

### 2.4 Risk-Adjusted Reward Design
Raw return maximization leads to excessive risk-taking. Literature supports using risk-adjusted objectives:
- **Sharpe Ratio:** Mean return per unit volatility.
- **Sortino Ratio:** Downside-risk variant of Sharpe.
- **Differential Sharpe Ratio (Moody & Saffell):** Incremental Sharpe update suitable for online, step-by-step RL rewards.
- **Drawdown Penalty:** Discourages policies that allow large peak-to-trough declines.

### 2.5 Research Gaps Addressed by EvoTrade
Most published RL trading studies train and test on the same period, report unadjusted returns, and ignore execution correctness bugs. EvoTrade contributes:
- A train/validation/test split for out-of-sample validation.
- A Differential Sharpe − λ×Drawdown reward function.
- Identification and repair of a BSH action-scheme deadlock in TensorTrade.
- A markdown-based training-history logger for multi-seed reproducibility.

---

## 3. OBJECTIVES OF THE STUDY

### 3.1 Primary Objectives
1. To build a Gymnasium-compatible TensorTrade environment for NSE equity trading using a discrete BSH action scheme.
2. To implement a custom risk-adjusted reward function combining Differential Sharpe Ratio and drawdown penalty.
3. To train a PPO agent (Stable-Baselines3) on 10 years of RELIANCE data (2014–2024).
4. To evaluate the agent on held-out test data using Total P&L, Sharpe ratio, and Maximum Drawdown.

### 3.2 Secondary Objectives
5. To log every training run (date, P&L, Sharpe, Max DD, action distribution) in `training_history.md` for growth tracking.
6. To identify and fix the BSH action-scheme deadlock where the agent ceased trading after its first sell.
7. To generate visual summaries of training sessions via `training_session_graph.py`.

---

## 4. METHODOLOGY

### 4.1 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Stable-Baselines3 PPO                    │
│             (MlpPolicy: Actor + Critic Networks)            │
└──────────────────────┬──────────────────────────────────────┘
                       │ actions: 0=Hold, 1=Buy, 2=Sell
┌──────────────────────▼──────────────────────────────────────┐
│              TensorTradeGymWrapper                          │
│        (Converts TensorTrade env to Gymnasium API)          │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                 TensorTrade TradingEnv                        │
│  ├── ActionScheme: BSH (Buy/Sell/Hold, FIXED)                 │
│  ├── RewardScheme: EvoTradeReward (DSR − λ×DD)                │
│  ├── Observer: TensorTradeObserver (windowed features)        │
│  ├── Stopper: MaxLossStopper                                  │
│  └── OMS: Broker → Exchange → Wallets (Cash + Asset)          │
└──────────────────────┬──────────────────────────────────────┘
                       │ market data / prices
┌──────────────────────▼──────────────────────────────────────┐
│              Data Feed: processed_nse.parquet               │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 Data Pipeline
- **Source:** `data/processed/processed_nse.parquet`
- **Symbol:** RELIANCE (NSE)
- **Period:** 2014-01-01 to 2024-12-31
- **Train/Test Split:**
  - Train: 2014-01-01 → 2020-12-31
  - Validation: 2021-01-01 → 2022-12-31
  - Test: 2023-01-01 → 2024-12-31
- **Features:** OHLCV + technical indicators (RSI, MACD, etc.)

### 4.3 Environment Configuration (`configs/env.yaml`)
| Parameter | Value | Description |
|-----------|-------|-------------|
| `initial_cash` | 10000 | Starting INR capital |
| `commission_pct` | 0.001 | 0.1% per trade |
| `window_size` | 60 | Lookback window for observations |
| `max_allowed_loss` | 0.4 | Episode stops if loss > 40% |
| `precision_inr` | 2 | INR decimal precision |
| `precision_stock` | 0 | No fractional RELIANCE shares |

### 4.4 Reward Function — EvoTradeReward

The per-step reward is computed as:

```
reward = (Differential Sharpe Ratio) − (λ × Drawdown)
         + Peak Bonus − Hold Penalty + Trade Bonus
```

**Components:**
1. **Differential Sharpe Ratio (DSR):** Moody & Saffell incremental Sharpe using exponential moving averages (EMA) of returns and squared returns. EMA rate `eta` controls responsiveness.
2. **Drawdown:** Percentage decline from running peak net worth:
   ```
   drawdown = (peak_net_worth − current_net_worth) / peak_net_worth
   ```
3. **λ (lambda_drawdown):** Risk-aversion coefficient in `configs/reward.yaml`. Higher λ penalizes drawdowns more, steering the agent toward capital preservation.
4. **Peak Bonus:** Reward for breaking previous net-worth highs.
5. **Hold Penalty / Trade Bonus:** Small incentives to discourage passive Hold-only behavior.

### 4.5 Training Configuration
| Parameter | Value |
|-----------|-------|
| Algorithm | PPO (MlpPolicy) |
| Library | Stable-Baselines3 |
| Total Timesteps | 1,000,000 |
| Learning Rate | 0.0001 |
| Entropy Coef (`ent_coef`) | 0.01 |
| Seed | Random (non-fixed) per run |
| TensorBoard Log | `./ppo_tensorboard/` |

### 4.6 Evaluation Protocol
After training, the agent is evaluated deterministically (`deterministic=True`) on:
1. **Validation set** (2021–2022) — for hyperparameter sanity check.
2. **Test set** (2023–2024) — held-out, never seen during training.

**Metrics recorded per run:**
- Final Net Worth (INR)
- Total P&L (INR)
- Sharpe Ratio (annualized)
- Maximum Drawdown (%)
- Action Distribution: Hold / Buy / Sell counts

### 4.7 Bug Fix — BSH Action Scheme Deadlock

**File:** `tensortrade/env/default/actions.py`

**Root Cause:** `BSH.get_orders()` determined trade direction using the **previous** action (`self.action`) instead of the incoming `action`. When the source wallet had zero balance, the method returned `[]` **before** updating `self.action`, permanently trapping the agent in a state where it could never buy again after its first sell.

**Fix Applied:**
- Trade direction is now determined by the **target** action (incoming).
- Hold (`0`) is handled explicitly with no trade.
- When `src.balance == 0`, `self.action` is updated before returning `[]`, preventing permanent lockout.

### 4.8 Training History Logger
Every run appends a row to `training_history.md`:
```
| Date | Symbol | Train | Val | Test | Final Worth | P&L | Sharpe | Max DD | Hold | Buy | Sell | Seed | Notes |
```
This enables tracking model growth across seeds and hyperparameter changes.

### 4.9 Visualization — `training_session_graph.py`
Reads `training_history.md` and generates a 4-panel figure:
1. Final Worth per session
2. Total P&L per session (profit/loss bars)
3. Sharpe Ratio per session
4. Max Drawdown per session

Output: `training_session_graph.png`

---

## 5. REFERENCES

1. Moody, J., & Saffell, M. (2001). Learning to trade via direct reinforcement. *IEEE Transactions on Neural Networks*, 12(4), 875–889.
2. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. *arXiv preprint arXiv:1707.06347*.
3. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2013). Playing Atari with Deep Reinforcement Learning. *arXiv preprint arXiv:1312.5602*.
4. TensorTrade. (2025). TensorTrade: A Python framework for building and backtesting trading reinforcement learning agents. https://github.com/tensortrade-org/tensortrade
5. Stable-Baselines3. (2023). Reliable Reinforcement Learning Algorithms. https://github.com/DLR-RM/stable-baselines3
6. Gymnasium. (2023). A standard API for reinforcement learning environments. https://gymnasium.farama.org/

---

## APPENDIX A: KEY FILES

| File | Purpose |
|------|---------|
| `src/evotrade/agents/train_ppo.py` | Main training script with train/val/test split and history logger |
| `tensortrade/env/default/actions.py` | BSH action scheme (bug fix applied) |
| `src/evotrade/env/rewards.py` | EvoTradeReward (DSR − λ×Drawdown) |
| `src/evotrade/env/make_env.py` | Environment factory |
| `configs/env.yaml` | Environment hyperparameters |
| `configs/reward.yaml` | Reward hyperparameters |
| `training_history.md` | Per-run results log |
| `training_session_graph.py` | Visualization of training runs |
| `.gitignore` | Excludes `.venv`, data, models, TensorBoard logs |
