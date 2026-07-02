"""
conftest.py — общая конфигурация pytest.

Добавляет корень проекта в sys.path, чтобы тесты могли делать
`from env.trading_env import TradingEnv` и т.п. так же, как это делают
training/train.py, demo/backtest.py и остальные скрипты проекта.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)