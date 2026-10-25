# EvoTrade: Claude Code Context

Final-year B.Tech capstone. A deep RL trading agent for **NSE-listed Indian equities**, built on **TensorTrade (GitHub: tensortrade-org/tensortrade, Python 3.12+)**. Originally planned on FinRL, which didn't work out.

## What we're building (3 contributions)
1. **Walk-forward retraining**: rolling-window periodic retraining instead of train-once-freeze.
2. **Risk-adjusted reward**: `reward_t = differential_Sharpe_t - λ * drawdown_t` instead of raw return.
3. **NSE focus**: NSE data, NSE-realistic costs, NSE trading calendar.

Evaluation: stitched out-of-sample backtest with transaction costs, comparing walk-forward RL vs static RL vs plain LSTM vs buy-and-hold on Sharpe, Sortino, max drawdown, Calmar, cumulative return, turnover.

## Working rules
- **TensorTrade API: never write from memory.** Read the installed package source/docs first (`pip show tensortrade`, inspect `tensortrade/env/default/`). Class names in older tutorials (`RiskAdjustedReturns`, `SimpleOrders`, `BSH`, `ExchangeOptions`) may differ in this version.
- Do not `pip install tensortrade` from PyPI (v1.0.3 is the stale, inactive release). Install from the GitHub repo in editable mode on Python 3.12+.
- Build incrementally. Finish and test one milestone before starting the next. Don't scaffold everything at once.
- Add short comments explaining *why* (the concept), not just what. I want to understand the code, not just copy it.
- Config in YAML under `configs/`, no hardcoded dates, tickers, costs or hyperparameters in code.
- Set and log random seeds for every training run.
- If a design choice looks flawed (leakage, lookahead, bad cost model), say so before implementing it.

## Suggested layout (adapt if the repo already differs)
```
configs/            data.yaml, env.yaml, reward.yaml, walkforward.yaml
data/               raw/ interim/ processed/   (gitignored, parquet)
src/evotrade/
  data/             load.py clean.py reconcile.py validate.py features.py
  env/              make_env.py rewards.py actions.py costs.py
  agents/           train_ppo.py lstm_baseline.py buy_hold.py
  walkforward/      folds.py runner.py
  eval/             backtest.py metrics.py ablations.py
app/                Streamlit dashboard (last)
tests/
```

## Data
- Sources: Kaggle `andrewmvd/india-stock-market` (NSE Bhavcopy-style, ends 2022), Kaggle `manavanghan/nse-india-stock-market-data-2015-2024`, yfinance `.NS` tickers (extends to present; `Adj Close` is split/dividend adjusted).
- Cleaning (pandas): unify schema and dates; keep `SERIES == 'EQ'` only; drop duplicate `(symbol, date)`; drop zero/negative prices; flag spikes over 20-30% not explained by corporate actions; sort by date per symbol.
- Reconcile: compare Kaggle `Close` vs yfinance on overlapping dates; pick one ground truth per period; stitch at the boundary date; adjust for splits/bonuses if the source is unadjusted.
- Calendar: reindex to the NSE trading calendar (`pandas_market_calendars`); forward-fill gaps of 1-2 days only; drop symbols with larger gaps for that fold.
- Validate every stage with `pandera` (dtypes, no nulls, price > 0, dates monotonic per symbol).
- Indicators (MACD, RSI, CCI, ADX, Bollinger Bands via `pandas-ta`/`ta-lib`) are computed **after** cleaning, with past-only windows.
- Universe: fixed index constituents (e.g. Nifty 50) **as of the backtest start date**, not today's list (survivorship bias).
- Save each stage as parquet (raw -> interim -> processed) so failures can be traced.

## Environment (TensorTrade)
- State: prices + indicators + holdings + cash.
- Instruments: INR plus one `Instrument` per stock with precision 0 (no fractional shares on NSE).
- Price streams named `INR-<SYMBOL>`, indicator streams alongside, built from processed parquet.
- Costs: blended per-trade commission % for training; exact brokerage + STT + stamp duty + exchange fees + slippage in the final backtest (`env/costs.py`).
- `make_env(df, start, end, cfg)` must build a **fresh** feed, exchange and portfolio for any date range. Walk-forward depends on this.
- Start with 1-5 stocks and PPO. TensorTrade's built-in action schemes are discrete and blow up with many stocks, so the multi-stock target-weight action scheme and SAC (needs continuous actions) come later.

## Reward (`env/rewards.py`)
- Baseline reward (for ablation): raw return.
- EvoTrade reward: differential Sharpe (Moody & Saffell: incremental Sharpe from EMAs of return and squared return) minus `λ * drawdown`, where drawdown = (running peak net worth - net worth) / peak.
- Clip differential Sharpe in early steps to avoid blow-ups when variance is near zero. `λ` and EMA `eta` come from `reward.yaml`.

## Walk-forward (`walkforward/`)
- Rolling window primary, anchored as ablation. Example: 3 yr train / 3 mo val / 3 mo test, slide 3 mo (~15-20 folds).
- Warm-start vs cold-start retraining is an ablation, so make it a config flag.
- Fixed timestep budget per fold.
- Loop: for each fold, build train env, train, pick checkpoint on val env, run test env, save the net-worth series. Stitch all test series into one out-of-sample curve.
- **Leakage rules (must be enforced and unit-tested):** fit normalization on the train fold only; no overlap between a fold's val/test and its train window; fresh env and cleared buffers per fold.

## Baselines
- Buy-and-hold: same universe, costs, and test periods, run through the same exchange.
- LSTM: same features as the RL state, predicts next-period direction/return, converted to a threshold trading rule, evaluated on the same folds.

## Evaluation (`eval/`)
- Same cost model for all four systems.
- Metrics computed in pandas from the stitched net-worth series.
- Report fold-by-fold variance, not just one aggregate (only ~15-20 folds).
- Ablations: static + raw reward -> risk-adjusted only -> walk-forward only -> both; also retrain cadence, rolling vs anchored, warm vs cold start.

## Build order (stop and show me after each)
1. **Setup**: Python 3.12 venv, TensorTrade from GitHub, repo skeleton, configs. *Done when:* the TensorTrade example training script runs.
2. **Data pipeline**: load, clean, reconcile, validate, indicators. *Done when:* pandera passes and a sample symbol plots sanely against yfinance.
3. **Env**: `make_env` with costs on 1-5 stocks. *Done when:* a random agent runs a full episode and net worth reconciles with manual cost math.
4. **Rewards**: both implemented with unit tests (constant returns -> stable reward; drawdown raises penalty).
5. **Baselines**: buy-and-hold and LSTM on one fixed window.
6. **Single PPO run** on one fixed window. *Done when:* training curves look sane, not diverging.
7. **Walk-forward runner** with leakage tests (`tests/test_folds.py`: no overlap, correct ordering).
8. **Backtest + metrics** on the stitched curve for all four systems.
9. **Ablations.**
10. **Scale-up**: multi-stock action scheme, SAC.
11. **Streamlit app**: portfolio view, equity curve, trade log, agent vs baselines.

## Tests to write early
- Fold generator: no train/val/test overlap, correct count and ordering.
- Reward schemes: known inputs give known outputs.
- Cost model: hand-computed trade matches the code.
- Pandera schemas fail on injected bad rows (negative price, duplicate date).

## Commands (fill in as they are created)
- Setup: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -e <tensortrade clone>`
- Tests: `pytest tests -v`
- Data pipeline: TBD
- Train single run: TBD
- Walk-forward: TBD

## Known risks
- TensorTrade APIs vary across variants; verify against the installed source.
- NSE data is messier than US data; a flawed pipeline invalidates everything downstream.
- Walk-forward is compute-heavy: keep per-fold timesteps configurable and log cost per run.
- Lookahead bias, fold leakage, overfitting, survivorship bias, ignored transaction costs.
