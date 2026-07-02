# 📈 Trading Agent — NumPy DQN

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/NumPy-Neural%20Net%20from%20Scratch-orange?style=for-the-badge&logo=numpy"/>
  <img src="https://img.shields.io/badge/GUI-tkinter%20%2B%20ttkbootstrap-4c8dff?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Data-Yahoo%20Finance-16a34a?style=for-the-badge&logo=yahoo"/>
</p>

> **Trading Agent** is a professional algorithmic trading system powered by a Deep Reinforcement Learning (DQN) agent. It learns to buy, sell or hold financial assets from historical price data — and every piece of the neural network, from forward pass to Adam optimizer, is implemented **from scratch in pure NumPy**, with no PyTorch or TensorFlow involved.

---

## ✨ Features

- 🧠 **Dueling + Double DQN** — state-of-the-art RL architecture, hand-built on NumPy
- 🎯 **Prioritized Experience Replay (PER)** — samples the most informative transitions first
- 📉 **Custom market simulation (`TradingEnv`)** — realistic transaction costs, slippage, no-lookahead guarantee
- 🩳 **Shorting & margin calls** — optional short positions with a protective liquidation floor
- 🧩 **Seed ensembling** — averages Q-values across multiple trained seeds for more robust decisions
- 📊 **Full backtesting suite** — compares the agent against Buy & Hold, Random, and MA-Crossover baselines
- 📐 **Professional risk metrics** — Sharpe, Sortino, Calmar, Max Drawdown, Alpha, Beta, Turnover
- 🔁 **Walk-forward validation** — tests strategy robustness across rolling time windows
- 🌍 **Cross-ticker generalization test** — trains on a basket of tickers, evaluates on a holdout asset
- 🖥️ **Live desktop GUI** — Bloomberg/TradingView-style dark "Terminal" theme, RU/EN switchable
- 💾 **Local data caching** — fewer Yahoo Finance calls, faster iteration
- ✅ **Extensive test suite** — accounting invariants, no-leakage checks, ensemble math, all covered

---

## 📁 Project Structure

```
trading-agent-numpy/
├── gui/
│   └── app.py                 # Desktop GUI (tkinter + ttkbootstrap), RU/EN
│
├── env/
│   ├── trading_env.py         # Market simulation: state, actions, reward
│   └── __init__.py
│
├── agent/
│   ├── network.py             # Dueling Q-network, pure NumPy (forward/backward/Adam)
│   ├── qlearning.py           # Double DQN + Prioritized Experience Replay
│   ├── ensemble.py            # EnsembleQNetwork — multi-seed averaging
│   └── __init__.py
│
├── data/
│   ├── loader.py              # Historical data loading, indicators, leak-free normalization
│   └── __init__.py
│
├── training/
│   ├── train.py                # Multi-seed training loop + ensemble builder
│   └── __init__.py
│
├── demo/
│   ├── backtest.py            # Backtest vs Buy & Hold / Random / MA-Crossover
│   ├── walk_forward.py        # Walk-forward validation across rolling folds
│   └── cross_ticker_test.py   # Generalization test on a holdout ticker
│
├── tests/
│   ├── conftest.py
│   ├── test_env_invariants.py     # Accounting & risk invariants for TradingEnv
│   ├── test_loader_no_leakage.py  # Train/test normalization leak checks
│   ├── test_ensemble.py           # EnsembleQNetwork correctness
│   └── cross_ticker_test.py
│
├── config.py                  # Single source of truth for all hyperparameters
├── requirements.txt
└── README.md
```

---

## ⚙️ Requirements

```
numpy
pandas
matplotlib
yfinance
ttkbootstrap
pytest
```

Install everything with:

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/trading-agent-numpy.git
cd trading-agent-numpy
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the GUI (recommended)

```bash
python gui/app.py
```

### 5. …or run everything from the command line

```bash
# Train a DQN agent on AAPL
python -m training.train --ticker AAPL --start 2015-01-01 --episodes 50 --n-seeds 3

# Backtest the trained (or ensembled) model
python -m demo.backtest --ticker AAPL --model models/dqn_agent.npz

# Walk-forward validation
python -m demo.walk_forward --ticker AAPL --n-folds 5 --episodes 30 --n-seeds 3

# Cross-ticker generalization test
python -m demo.cross_ticker_test --train-tickers AAPL MSFT GOOGL AMZN --holdout-ticker TSLA
```

---

## 🧠 How It Works

```
Historical OHLCV data (Yahoo Finance)
              ↓
Feature engineering: returns, moving averages, RSI, MACD,
Bollinger Bands, volume momentum, volatility
              ↓
Leak-free train/test split — normalization stats fit on train only
              ↓
TradingEnv simulates the market: window of past features → state
              ↓
DQN agent (Dueling + Double DQN + PER) picks an action:
sell / hold / buy — at variable position sizes (and optional shorts)
              ↓
Reward = step return + Sharpe bonus − overtrading/margin-call penalty
              ↓
Multi-seed training → optional seed ensemble (EnsembleQNetwork)
              ↓
Backtest vs Buy & Hold / Random / MA-Crossover
              ↓
Risk metrics: Sharpe, Sortino, Calmar, Max Drawdown, Alpha, Beta
```

---

## 🏗️ The Neural Network — 100% NumPy

Every component of the learning pipeline is implemented from first principles, without any deep learning framework:

| Component | Implementation |
|---|---|
| **Architecture** | Dueling MLP: shared layers → separate Value / Advantage heads |
| **Forward pass** | Manual matrix multiplications + ReLU |
| **Backward pass** | Hand-derived gradients through the dueling decomposition |
| **Optimizer** | Adam, implemented from scratch with bias correction |
| **Regularization** | Global L2-norm gradient clipping |
| **Target network** | Hard or soft (Polyak) updates |
| **Exploration** | Epsilon-greedy or softmax action sampling |
| **Replay buffer** | Proportional Prioritized Experience Replay (PER) |

---

## 🩳 Shorts & Risk Management

The environment optionally supports short positions, controlled entirely through configuration — long-only behavior is preserved by default:

| Parameter | Description |
|---|---|
| `max_short_frac` | Max fraction of net worth allowed in a short position (`0.0` = shorts disabled) |
| `max_long_frac` | Max fraction of net worth allowed in a long position |
| `margin_call_frac` | Net worth threshold (as a fraction of initial balance) that forces liquidation |
| `margin_call_penalty` | Reward penalty applied when a margin call is triggered |

---

## 🧩 Ensembling & Multi-Seed Training

Training a single seed is noisy — the agent's final policy can vary a lot run to run. This project addresses that with:

- **Multi-seed training** — trains N independent agents per run
- **Seed ensembling** — averages Q-values across all seeds (`EnsembleQNetwork`), weighted by net worth or uniformly
- **Automatic fallback** — the best single seed is always saved, even if ensembling is disabled

---

## 📊 Backtesting & Risk Metrics

Every backtest compares the agent against three classical baselines and reports:

| Metric | Description |
|---|---|
| **Annualized Return** | Compounded yearly return over the test period |
| **Sharpe Ratio** | Risk-adjusted return |
| **Sortino Ratio** | Downside-risk-adjusted return |
| **Calmar Ratio** | Return relative to max drawdown |
| **Max Drawdown** | Largest peak-to-trough decline |
| **Alpha / Beta** | Performance relative to a benchmark (e.g. SPY) |
| **Turnover** | Average trades per day |

---

## 🖥️ Desktop GUI

The GUI (`gui/app.py`) is a dark, terminal-style trading dashboard built with `tkinter` + `ttkbootstrap`:

- ⚙️ Configure ticker, date range, episodes, window size, and more
- 🧪 Multi-seed training with live progress and ensemble controls
- 🩳 Shorts & margin call settings
- 📈 Real-time training curves and backtest charts (matplotlib, dark theme)
- 🧮 Live results panel: net worth, return, Sharpe, drawdown, turnover
- 🌐 Instant RU / EN interface switch

---

## 🧪 Testing

The project ships with an extensive `pytest` suite covering the parts that matter most in a trading system:

```bash
pytest tests/
```

| Test file | What it guarantees |
|---|---|
| `test_env_invariants.py` | Accounting identity holds on every step; shorts/margin calls behave correctly |
| `test_loader_no_leakage.py` | Normalization statistics never leak information from the test period |
| `test_ensemble.py` | Ensemble Q-value averaging is mathematically correct |

---

## 🗄 Configuration

All hyperparameters live in a single typed source of truth: `config.py` (`RunConfig`), covering data, environment, agent, training, and ensemble settings. CLI flags for every script are generated automatically from it — no duplicated defaults across `train.py`, `backtest.py`, `walk_forward.py`, and the GUI.

---

## 📜 Disclaimer

This project is built for **educational and research purposes**. It is not financial advice, and past backtested performance does not guarantee future results. Trade at your own risk.

---

## 📄 License

MIT License — feel free to use, modify and distribute.