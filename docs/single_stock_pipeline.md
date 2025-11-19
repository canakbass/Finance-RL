# Single-Stock RL Pipeline (v2)

This document captures the refreshed design for the NVDA-only percentage-change prediction flow. Any code touching this path should match the contract below so we avoid drifting back to the deprecated multi-stock infrastructure.

## Design Goals

- **True regression focus:** Treat the RL agent as a forecaster first. Rewards come primarily from directional accuracy + magnitude fit rather than portfolio value side-effects.
- **Feature clarity:** Work with a fixed, documented feature matrix derived from a single CSV. All preprocessing lives in `src/single_stock_features.py`.
- **Deterministic splits:** We always slice chronologically with a configurable ratio. Train statistics (mean/std) are reused for inference.
- **Portable gym env:** `SingleStockPredictionEnv` consumes simple numpy arrays so we can unit-test without touching SB3.
- **Fast iteration:** Episodes sample smaller rolling windows during training (random resets). Evaluation walks the entire test span sequentially.

## Module Overview

| Module | Responsibility |
| --- | --- |
| `src/config_prediction_single.py` | Declarative config (symbol, lookback, reward weights, PPO hyper-params, paths). |
| `src/single_stock_features.py` | Builds the feature DataFrame (returns, RSI, MACD, ATR, Bollinger width, volume z-score, etc.) and appends the `target` column (next-day pct change). |
| `src/single_stock_dataset.py` | Loads CSV, filters dates, applies the feature builder, standardizes using train statistics, and exposes `DatasetSplit` objects. |
| `src/single_stock_env.py` | Gymnasium env converting actions → predicted % change (bounded by `max_prediction_pct`). Handles reward shaping, history tracking, and info payloads for logging/backtests. |
| `train_prediction_single.py` | End-to-end PPO learner that wires dataset → env → model, plus a metric-aware callback for early halting/logging. |
| `run_backtest_prediction_single.py` | Deterministic evaluation on the held-out split with analytics + plots. |

## Reward Sketch

```
Reward = (accuracy_term) + (direction_bonus) + (magnitude_bonus) + (synthetic_pnl)

accuracy_term   = (1 - clamp(|pred-actual| / max_pct)) * mae_weight
direction_bonus = +- direction_weight
magnitude_bonus = clamp(|actual| - |error|) * magnitude_weight
synthetic_pnl   = pred * actual * trading_weight
```

The constants come from the config file so we can iterate without editing env logic.

## Expected Usage

```powershell
py train_prediction_single.py           # respects TRAIN_TOTAL_TIMESTEPS override
py run_backtest_prediction_single.py    # requires a saved model zip
```

Both scripts depend only on the CSV inside `data/stocks`. If you refresh the dataset, re-run training because the scaler/statistics live in the checkpoint.
