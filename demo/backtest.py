"""
backtest.py — тест агента на тестовых данных против baseline-стратегий (v5).

Изменения относительно v4:
- run_ma_crossover_baseline(): индексы действий "полный лонг" / "флэт"
  больше не жёстко закодированы как 0 / env.n_actions - 1. До TradingEnv
  v4 (шорты) это было безопасно, т.к. действие 0 всегда означало ровно
  0%, а последнее действие в списке — ровно 100% лонга. При включённых
  шортах (max_short_frac > 0) env.position_levels сдвигаются в
  отрицательную область (например (-1.0, -0.5, 0.0, 0.5, 1.0)), и
  действие 0 превращается в МАКСИМАЛЬНЫЙ ШОРТ, а не в флэт — со старым
  кодом MA-crossover при "нет сигнала" случайно уходил бы в шорт вместо
  выхода в кэш. Теперь оба индекса ищутся динамически по фактическим
  env.position_levels конкретного env: флэт — уровень, ближайший к 0.0,
  полный лонг — максимальный уровень. В лонг-онли конфигурации
  (allow_shorts=False) это даёт РОВНО ТЕ ЖЕ индексы 0 / n_actions-1, что
  и раньше — поведение не меняется.
- main(): распределение действий агента печатается через env.action_names
  (реальные уровни ИМЕННО этого прогона — со всеми max_short_frac/
  max_long_frac/n_levels, с которыми был создан env), а не через
  модульную константу ACTION_NAMES, которая описывает только дефолтный
  лонг-онли набор из 5 значений. При шортах ACTION_NAMES либо не покрывал
  бы часть индексов, либо давал неверные подписи ("75%" вместо "-50%" и
  т.п.). Это то же самое, что gui/app.py уже делает в
  _update_backtest_plot() (action_names параметр).
- Модульные ACTION_NAMES/POSITION_LEVELS больше не импортируются в этом
  файле — они здесь были не нужны и раньше (POSITION_LEVELS не
  использовался вовсе), а после фикса выше не нужен и ACTION_NAMES.
  Обратная совместимость не страдает: другие модули (env/trading_env.py,
  tests/test_env_invariants.py, gui/app.py) импортируют их напрямую из
  env.trading_env, а не отсюда.

run_backtest(), run_random_baseline(), compute_risk_metrics(),
load_inference_net() и весь CLI/argparse не менялись — они и раньше не
зависели от конкретных индексов действий (работают через env.n_actions /
net.forward(), а не через хардкод позиций).
"""
import argparse
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import load_dataset, download_prices
from env.trading_env import TradingEnv
from agent.network import QNetwork
from agent.ensemble import EnsembleQNetwork
from config import RunConfig, add_dataclass_arguments, run_config_from_args


def buy_and_hold_curve(prices, initial_balance):
    shares = initial_balance / prices[0]
    return shares * prices


def run_backtest(env: TradingEnv, net):
    """
    Прогоняет среду с жадной (без исследования) политикой сети.

    net может быть как QNetwork (одиночная модель), так и
    EnsembleQNetwork (agent/ensemble.py) — обоим достаточно метода
    forward(x) -> (batch, output_dim), сама функция не знает и не
    обязана знать, с каким из двух типов она работает.
    """
    state = env.reset()
    done = False
    net_worth_curve = [env.net_worth]
    actions_taken = []
    while not done:
        q_values = net.forward(state[None, :])
        action = int(np.argmax(q_values[0]))
        actions_taken.append(action)
        next_state, reward, done, info = env.step(action)
        net_worth_curve.append(env.net_worth)
        state = next_state if next_state is not None else state
    return np.array(net_worth_curve), actions_taken


def run_random_baseline(env: TradingEnv, seed: int = 0):
    rng = np.random.default_rng(seed)
    state = env.reset()
    done = False
    net_worth_curve = [env.net_worth]
    actions_taken = []
    while not done:
        action = int(rng.integers(0, env.n_actions))
        actions_taken.append(action)
        next_state, reward, done, info = env.step(action)
        net_worth_curve.append(env.net_worth)
        state = next_state if next_state is not None else state
    return np.array(net_worth_curve), actions_taken


def run_ma_crossover_baseline(env: TradingEnv, prices: np.ndarray, short=10, long=50):
    """
    Простая MA-crossover стратегия: когда короткая MA выше длинной —
    занимаем максимально доступную длинную позицию, иначе — уходим в
    позицию, максимально близкую к 0% (полный флэт).

    Индексы действий "полный лонг" / "флэт" ищутся динамически по
    env.position_levels конкретного env (флэт — уровень, ближайший к
    0.0, полный лонг — максимальный уровень), а не жёстко заданы как
    0 / env.n_actions - 1 — см. changelog модуля про шорты.
    """
    ma_short = np.convolve(prices, np.ones(short) / short, mode="same")
    ma_long = np.convolve(prices, np.ones(long) / long, mode="same")
    signal = (ma_short > ma_long).astype(int)

    flat_action = min(range(env.n_actions), key=lambda i: abs(env.position_levels[i]))
    full_long_action = max(range(env.n_actions), key=lambda i: env.position_levels[i])

    state = env.reset()
    done = False
    net_worth_curve = [env.net_worth]
    actions_taken = []
    step_idx = env.window_size
    while not done:
        target_in_market = bool(signal[min(step_idx, len(signal) - 1)])
        action = full_long_action if target_in_market else flat_action
        actions_taken.append(action)
        next_state, reward, done, info = env.step(action)
        net_worth_curve.append(env.net_worth)
        state = next_state if next_state is not None else state
        step_idx += 1
    return np.array(net_worth_curve), actions_taken


def load_benchmark_returns(dates, benchmark_ticker: str = "SPY", use_cache: bool = True):
    if len(dates) < 2:
        return None
    try:
        start = (pd.Timestamp(dates[0]) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        end = (pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        bench_df = download_prices(benchmark_ticker, start, end, use_cache=use_cache)

        bench_close = bench_df["Close"].reindex(pd.DatetimeIndex(dates))
        bench_close = bench_close.ffill().bfill()

        if bench_close.isna().any():
            return None

        returns = bench_close.pct_change().to_numpy()[1:]
        return returns.astype(np.float64)
    except Exception as e:
        print(f"⚠️  Не удалось загрузить бенчмарк '{benchmark_ticker}' для alpha/beta: {e}")
        return None


def compute_alpha_beta(returns: np.ndarray, benchmark_returns: np.ndarray,
                        periods_per_year: int = 252, risk_free: float = 0.0) -> dict:
    n = min(len(returns), len(benchmark_returns))
    if n < 2:
        return {"alpha": float("nan"), "beta": float("nan"), "r_squared": float("nan")}

    r = np.asarray(returns[-n:], dtype=np.float64)
    b = np.asarray(benchmark_returns[-n:], dtype=np.float64)

    rf_period = risk_free / periods_per_year
    r_excess = r - rf_period
    b_excess = b - rf_period

    var_b = np.var(b_excess)
    if var_b < 1e-12:
        return {"alpha": float("nan"), "beta": float("nan"), "r_squared": float("nan")}

    cov_rb = np.cov(r_excess, b_excess, ddof=0)[0, 1]
    beta = float(cov_rb / var_b)
    alpha_daily = float(np.mean(r_excess) - beta * np.mean(b_excess))
    alpha_annualized = alpha_daily * periods_per_year

    with np.errstate(invalid="ignore"):
        corr = np.corrcoef(r_excess, b_excess)[0, 1]
    r_squared = float(corr ** 2) if not np.isnan(corr) else float("nan")

    return {"alpha": alpha_annualized, "beta": beta, "r_squared": r_squared}


def compute_risk_metrics(net_worth_curve: np.ndarray, periods_per_year: int = 252,
                          n_rebalances: int = None, benchmark_returns: np.ndarray = None) -> dict:
    if len(net_worth_curve) < 2:
        return {
            "max_drawdown": 0.0, "sharpe_ratio": 0.0, "sortino_ratio": 0.0,
            "calmar_ratio": float("nan"), "annualized_return": 0.0, "turnover": 0.0,
            "alpha": float("nan"), "beta": float("nan"), "r_squared": float("nan"),
        }

    returns = np.diff(net_worth_curve) / net_worth_curve[:-1]
    running_max = np.maximum.accumulate(net_worth_curve)
    drawdowns = (net_worth_curve - running_max) / running_max
    max_drawdown = float(drawdowns.min())

    mean_r = returns.mean()
    std_r = returns.std() + 1e-8
    sharpe_ratio = float(mean_r / std_r * np.sqrt(periods_per_year))

    downside_returns = returns[returns < 0]
    downside_std = downside_returns.std() + 1e-8 if len(downside_returns) > 0 else 1e-8
    sortino_ratio = float(mean_r / downside_std * np.sqrt(periods_per_year))

    total_return = net_worth_curve[-1] / net_worth_curve[0] - 1.0
    n_periods = len(net_worth_curve)
    annualized_return = float((1 + total_return) ** (periods_per_year / max(n_periods, 1)) - 1)
    calmar_ratio = (
        float(annualized_return / abs(max_drawdown)) if abs(max_drawdown) > 1e-8 else float("nan")
    )
    turnover = float(n_rebalances / max(n_periods, 1)) if n_rebalances is not None else float("nan")

    if benchmark_returns is not None:
        alpha_beta = compute_alpha_beta(returns, benchmark_returns, periods_per_year=periods_per_year)
    else:
        alpha_beta = {"alpha": float("nan"), "beta": float("nan"), "r_squared": float("nan")}

    return {
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "annualized_return": annualized_return,
        "turnover": turnover,
        **alpha_beta,
    }


def print_risk_metrics(name: str, metrics: dict):
    print(f"\n  {name} — риск-метрики:")
    print(f"    Max drawdown:      {metrics['max_drawdown'] * 100:7.2f}%")
    print(f"    Sharpe ratio:       {metrics['sharpe_ratio']:7.2f}")
    print(f"    Sortino ratio:      {metrics['sortino_ratio']:7.2f}")
    calmar_str = f"{metrics['calmar_ratio']:7.2f}" if not np.isnan(metrics["calmar_ratio"]) else "    —  "
    print(f"    Calmar ratio:       {calmar_str}")
    print(f"    Annualized return:  {metrics['annualized_return'] * 100:7.2f}%")
    if not np.isnan(metrics.get("turnover", float("nan"))):
        print(f"    Turnover (сделок/день): {metrics['turnover']:.2f}")
    if not np.isnan(metrics.get("beta", float("nan"))):
        print(f"    Alpha (год., vs бенчмарк): {metrics['alpha'] * 100:7.2f}%")
        print(f"    Beta (vs бенчмарк):        {metrics['beta']:7.2f}")
        print(f"    R² (vs бенчмарк):          {metrics['r_squared']:7.2f}")


# ----------------------------------------------------------------------------
# Загрузка модели/ансамбля — общая точка входа для CLI (main() ниже) и GUI
# (gui/app.py), чтобы логика выбора "одна модель vs ансамбль" не дублировалась.
# ----------------------------------------------------------------------------
def load_inference_net(env: TradingEnv, model_path: str = None, model_paths=None,
                        ensemble_manifest: str = None):
    """
    Загружает сеть для инференса по одному из трёх источников (приоритет
    сверху вниз, первый заданный источник побеждает):
        1. ensemble_manifest — JSON-манифест, сохранённый
           training/train.py::build_and_save_ensemble() ->
           EnsembleQNetwork.load_manifest(). Состав и веса берутся из
           манифеста как есть (обычно веса по net_worth каждого сида).
        2. model_paths — список из 2+ путей к .npz -> собирается ансамбль
           через EnsembleQNetwork.from_paths() с равными весами (для
           взвешивания по net_worth используйте --ensemble-manifest,
           который сохраняет и веса тоже). Если передан список из ОДНОГО
           пути, ведёт себя как обычная одиночная модель.
        3. model_path — одиночный .npz -> обычная QNetwork (поведение
           как в предыдущих версиях backtest.py, без изменений).

    Возвращает (net, description), где description — короткая строка для
    логов/заголовка графика ("модель models/dqn_agent.npz" или
    "ансамбль из 3 сид(ов)").
    """
    if ensemble_manifest:
        net = EnsembleQNetwork.load_manifest(ensemble_manifest)
        desc = f"ансамбль из {len(net)} сид(ов) (манифест {ensemble_manifest})"
        return net, desc

    if model_paths and len(model_paths) > 1:
        net = EnsembleQNetwork.from_paths(model_paths)
        desc = f"ансамбль из {len(net)} сид(ов) (равные веса, {len(model_paths)} файлов)"
        return net, desc

    single_path = (model_paths[0] if model_paths else None) or model_path
    if not single_path:
        raise ValueError("Не указан ни --model, ни --models, ни --ensemble-manifest.")

    net = QNetwork(input_dim=env.state_dim, output_dim=env.n_actions)
    net.load(single_path)
    desc = f"модель {single_path}"
    return net, desc


def print_ensemble_info(net) -> None:
    """Если net — ансамбль, печатает состав (seed, вес, файл) в консоль."""
    if not isinstance(net, EnsembleQNetwork):
        return
    print("\nСостав ансамбля:")
    for info in net.get_info():
        print(f"  seed {info['seed']}: вес={info['weight']:.3f}  {info['source_path']}")


def main():
    parser = argparse.ArgumentParser(description="Бэктест обученного DQN-агента (одна модель или ансамбль)")
    add_dataclass_arguments(parser, RunConfig)
    # --model/--models/--ensemble-manifest/--plot-path не входят в
    # RunConfig (специфичны для бэктеста) — добавляются вручную поверх
    # сгенерированных из RunConfig.
    parser.add_argument("--model", type=str, default="models/dqn_agent.npz",
                         help="Путь к одиночной модели (.npz). Игнорируется, если задан --models "
                              "с несколькими путями или --ensemble-manifest.")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                         help="Несколько путей к .npz — прогон через ансамбль (равные веса). "
                              "Один путь в списке эквивалентен --model.")
    parser.add_argument("--ensemble-manifest", type=str, default=None,
                         help="Путь к манифесту ансамбля (JSON), сохранённому "
                              "training/train.py (--ensemble-manifest-path). Имеет приоритет "
                              "над --models и --model.")
    parser.add_argument("--plot-path", type=str, default="demo/backtest_result.png")
    args = parser.parse_args()
    run_config = run_config_from_args(args, RunConfig)

    data_cfg = run_config.data
    env_cfg = run_config.env

    print(f"Загружаю данные для {data_cfg.ticker}...")
    _, _, _, test_feat, test_prices, test_dates = load_dataset(
        data_cfg.ticker, **data_cfg.to_dataset_kwargs()
    )

    env = TradingEnv(test_feat, test_prices, **env_cfg.to_env_kwargs())
    net, net_desc = load_inference_net(
        env, model_path=args.model, model_paths=args.models, ensemble_manifest=args.ensemble_manifest
    )
    print(f"Загружена {net_desc}")
    print_ensemble_info(net)

    agent_curve, agent_actions = run_backtest(env, net)
    random_curve, _ = run_random_baseline(env, seed=0)
    ma_curve, _ = run_ma_crossover_baseline(env, test_prices)
    hold_curve = buy_and_hold_curve(
        test_prices[env_cfg.window_size: env_cfg.window_size + len(agent_curve)], env.initial_balance
    )

    agent_label = "DQN-ансамбль" if isinstance(net, EnsembleQNetwork) else "DQN-агент"
    curves = {
        agent_label: (agent_curve, env.n_rebalances),
        "Buy & Hold": (hold_curve, None),
        "Случайный агент": (random_curve, None),
        "MA-crossover": (ma_curve, None),
    }

    benchmark_returns = None
    if data_cfg.benchmark:
        if data_cfg.benchmark.upper() == data_cfg.ticker.upper():
            print(f"ℹ️  Бенчмарк совпадает с тикером ({data_cfg.ticker}) — beta будет ~1.0, alpha ~0.0 по построению.")
        bench_dates = test_dates[env_cfg.window_size: env_cfg.window_size + len(agent_curve)]
        benchmark_returns = load_benchmark_returns(
            bench_dates, benchmark_ticker=data_cfg.benchmark, use_cache=data_cfg.use_cache
        )
        if benchmark_returns is None:
            print(f"⚠️  Alpha/beta не будут посчитаны (бенчмарк '{data_cfg.benchmark}' недоступен).")

    print(f"\nРезультаты на тестовом периоде ({test_dates[env_cfg.window_size].date()} — {test_dates[-1].date()}):")
    for name, (curve, _) in curves.items():
        ret = (curve[-1] / env.initial_balance - 1) * 100
        print(f"  {name:18s}: {curve[-1]:10.2f}  ({ret:+6.2f}%)")

    unique, counts = np.unique(agent_actions, return_counts=True)
    print(f"\nРаспределение действий {agent_label}:")
    for a, c in zip(unique, counts):
        print(f"  {env.action_names[a]:6s}: {c} ({c / len(agent_actions) * 100:.1f}%)")

    metrics = {}
    for name, (curve, n_rebal) in curves.items():
        metrics[name] = compute_risk_metrics(curve, n_rebalances=n_rebal, benchmark_returns=benchmark_returns)
        print_risk_metrics(name, metrics[name])

    if metrics[agent_label]["sharpe_ratio"] <= metrics["Случайный агент"]["sharpe_ratio"]:
        print(
            f"\n⚠️  Внимание: {agent_label} не превзошёл случайного по Sharpe ratio — "
            "возможно, обучение не сошлось или сигнала в данных недостаточно."
        )

    if not np.isnan(metrics[agent_label].get("beta", float("nan"))):
        agent_beta = metrics[agent_label]["beta"]
        agent_alpha = metrics[agent_label]["alpha"]
        if agent_beta > 0.8 and agent_alpha <= 0:
            print(
                f"\n⚠️  Внимание: beta {agent_label} высокая ({agent_beta:.2f}) при alpha <= 0 — "
                f"похоже, доходность объясняется в основном движением рынка ({data_cfg.benchmark}), "
                f"а не собственной стратегией агента."
            )

    os.makedirs(os.path.dirname(args.plot_path), exist_ok=True)
    plt.figure(figsize=(10, 5))
    colors = {agent_label: "#2563eb", "Buy & Hold": "#9ca3af", "Случайный агент": "#ef4444", "MA-crossover": "#16a34a"}
    styles = {agent_label: "-", "Buy & Hold": "--", "Случайный агент": ":", "MA-crossover": "-."}
    for name, (curve, _) in curves.items():
        ret = (curve[-1] / env.initial_balance - 1) * 100
        sharpe = metrics[name]["sharpe_ratio"]
        plt.plot(curve, label=f"{name} ({ret:+.1f}%, Sharpe {sharpe:.2f})",
                  color=colors[name], linestyle=styles[name], linewidth=2 if name == agent_label else 1.4)
    plt.axhline(env.initial_balance, color="black", linewidth=0.7, alpha=0.5)
    title = f"Бэктест: {data_cfg.ticker} — {agent_label} vs baseline-стратегии"
    if not np.isnan(metrics[agent_label].get("beta", float("nan"))):
        title += f"  |  α={metrics[agent_label]['alpha']*100:+.1f}%  β={metrics[agent_label]['beta']:.2f} (vs {data_cfg.benchmark})"
    plt.title(title)
    plt.xlabel("Торговый день (тестовый период)")
    plt.ylabel("Стоимость портфеля")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.plot_path, dpi=120)
    print(f"\nГрафик сохранён в {args.plot_path}")


if __name__ == "__main__":
    main()