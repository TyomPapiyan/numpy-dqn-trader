"""
walk_forward.py — walk-forward валидация с мультисидом и ансамблем (v4).

Изменения относительно v3:
- Раньше на test-части каждого fold'а агент оценивался ПООДИНОЧКЕ для
  каждого сида (run_backtest(test_env, agent.online_net)), а по фолду
  усреднялись только метрики (mean/std по сидам) — сам инференс никогда
  не использовал ансамбль, даже если было обучено несколько сидов.

  Теперь, если run_config.ensemble.build_ensemble=True и n_seeds > 1:
    1. Все агенты, обученные в рамках ОДНОГО fold'а (по всем сидам),
       собираются в EnsembleQNetwork через DQNAgent.build_ensemble()
       (agent/qlearning.py) — без сохранения на диск, прямо в памяти.
    2. Веса усреднения берутся по run_config.ensemble.ensemble_weighting:
       "net_worth" — пропорционально финальному train net_worth сида
       (тот же критерий, что и в training/train.py), "uniform" — поровну.
    3. Ансамбль прогоняется через run_backtest() на test-части fold'а —
       ОДИН РАЗ на весь фолд, а не по сиду. Метрики ансамбля выводятся
       и сохраняются в CSV отдельной строкой (seed="ensemble") рядом с
       метриками отдельных сидов, чтобы можно было сравнить: обыгрывает
       ли ансамбль лучший/средний одиночный сид на holdout-данных фолда.
  Если build_ensemble=False или n_seeds == 1 — поведение как в v3
  (только метрики по сидам, без ансамбля).

- Итоговая сводка по всем fold'ам теперь дополнительно печатает
  агрегаты по ансамблю (mean/std возврата и Sharpe ансамбля по фолдам),
  если ансамбль собирался хотя бы в одном fold'е.

- Как и в v3, все гиперпараметры берутся из единого RunConfig (config.py);
  --n-folds и --results-path остаются собственными флагами скрипта.

Запуск:
    python -m demo.walk_forward --ticker AAPL --start 2012-01-01 \
        --n-folds 5 --episodes 30 --n-seeds 3 --build-ensemble
"""
import argparse
import sys
import os
import csv
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import download_prices, compute_features, fit_normalization_stats, apply_normalization, _df_to_arrays
from env.trading_env import TradingEnv
from agent.qlearning import DQNAgent
from agent.ensemble import EnsembleQNetwork
from demo.backtest import compute_risk_metrics, buy_and_hold_curve, run_backtest
from config import RunConfig, EnvConfig, AgentConfig, EnsembleConfig, add_dataclass_arguments, run_config_from_args


def make_folds(feat_df, n_folds: int, train_frac: float = 0.7):
    total_len = len(feat_df)
    fold_len = total_len // n_folds
    folds = []
    for i in range(n_folds):
        start_idx = i * fold_len
        end_idx = total_len if i == n_folds - 1 else (i + 1) * fold_len
        window = feat_df.iloc[start_idx:end_idx]
        split_idx = int(len(window) * train_frac)
        train_part = window.iloc[:split_idx]
        test_part = window.iloc[split_idx:]
        if len(train_part) > 30 and len(test_part) > 30:
            folds.append((train_part, test_part))
    return folds


def train_seed_agent(train_f, train_p, env_cfg: EnvConfig, agent_cfg: AgentConfig, episodes: int, seed: int):
    """Обучает одного агента (один сид) на train-части fold'а. Возвращает
    (agent, final_train_net_worth) — net_worth нужен как вес при сборке
    ансамбля по схеме 'net_worth' (см. EnsembleConfig.ensemble_weighting)."""
    train_env = TradingEnv(train_f, train_p, **env_cfg.to_env_kwargs())
    agent = DQNAgent(
        state_dim=train_env.state_dim, n_actions=train_env.n_actions, seed=seed,
        **agent_cfg.to_agent_kwargs(),
    )

    final_net_worth = train_env.initial_balance
    for _ in range(episodes):
        state = train_env.reset()
        done = False
        while not done:
            action = agent.select_action(state, explore=True)
            next_state, reward, done, _ = train_env.step(action)
            agent.remember(state, action, reward, next_state if next_state is not None else state, done)
            agent.learn()
            state = next_state if next_state is not None else state
        agent.decay_epsilon()
        final_net_worth = train_env.net_worth

    return agent, final_net_worth


def evaluate_net_on_test(net, test_f, test_p, env_cfg: EnvConfig):
    """Прогоняет жадную политику net (QNetwork или EnsembleQNetwork) на
    test-части fold'а и возвращает риск-метрики. Каждый вызов строит
    свежий TradingEnv, т.к. run_backtest делает env.reset() внутри, но
    состояние среды не должно течь между сидом и ансамблем."""
    test_env = TradingEnv(test_f, test_p, **env_cfg.to_env_kwargs())
    curve, _ = run_backtest(test_env, net)
    return compute_risk_metrics(curve, n_rebalances=test_env.n_rebalances)


def run_fold(train_df, test_df, env_cfg: EnvConfig, agent_cfg: AgentConfig, ensemble_cfg: EnsembleConfig,
             episodes: int, seeds: list):
    """
    Обучает по одному агенту на каждый seed из `seeds` на train-части
    fold'а, оценивает каждого на test-части, и (если ensemble_cfg.build_ensemble
    и len(seeds) > 1) дополнительно собирает EnsembleQNetwork по всем
    обученным сидам и оценивает его на той же test-части.

    Возвращает:
        per_seed_results : list[(seed, agent_metrics, hold_metrics)]
        ensemble_metrics  : dict метрик ансамбля или None, если ансамбль
                             не собирался для этого fold'а
    """
    stats = fit_normalization_stats(train_df)
    train_norm = apply_normalization(train_df, stats)
    test_norm = apply_normalization(test_df, stats)
    train_f, train_p, _ = _df_to_arrays(train_norm)
    test_f, test_p, _ = _df_to_arrays(test_norm)

    # hold-метрики зависят только от test-части фолда, не от сида —
    # считаем один раз, чтобы не пересчитывать N раз одно и то же.
    probe_env = TradingEnv(test_f, test_p, **env_cfg.to_env_kwargs())
    hold_curve = buy_and_hold_curve(
        test_p[env_cfg.window_size: env_cfg.window_size + len(probe_env.prices) - env_cfg.window_size - 1],
        probe_env.initial_balance,
    )
    hold_metrics = compute_risk_metrics(hold_curve)

    agents = []
    train_net_worths = []
    per_seed_results = []

    for seed in seeds:
        agent, final_train_net_worth = train_seed_agent(train_f, train_p, env_cfg, agent_cfg, episodes, seed)
        agents.append(agent)
        train_net_worths.append(final_train_net_worth)

        agent_metrics = evaluate_net_on_test(agent.online_net, test_f, test_p, env_cfg)
        per_seed_results.append((seed, agent_metrics, hold_metrics))

    ensemble_metrics = None
    if ensemble_cfg.build_ensemble and len(agents) > 1:
        weights = train_net_worths if ensemble_cfg.ensemble_weighting == "net_worth" else None
        ensemble = DQNAgent.build_ensemble(agents, weights=weights)
        ensemble_metrics = evaluate_net_on_test(ensemble, test_f, test_p, env_cfg)

    return per_seed_results, ensemble_metrics, hold_metrics


def main():
    parser = argparse.ArgumentParser(description="Walk-forward валидация торгового агента")
    add_dataclass_arguments(parser, RunConfig)
    # --n-folds и --results-path не входят ни в одну секцию RunConfig —
    # это специфичные для walk-forward флаги, добавляются вручную поверх
    # сгенерированных из RunConfig (так же, как --model/--plot-path в
    # demo/backtest.py).
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--results-path", type=str, default="demo/walk_forward_results.csv")
    args = parser.parse_args()

    try:
        run_config = run_config_from_args(args, RunConfig)
    except ValueError as e:
        parser.error(str(e))
        return

    data_cfg = run_config.data
    env_cfg = run_config.env
    agent_cfg = run_config.agent
    train_cfg = run_config.train
    ensemble_cfg = run_config.ensemble

    raw = download_prices(data_cfg.ticker, data_cfg.start, data_cfg.end, use_cache=data_cfg.use_cache)
    feat_df = compute_features(raw)
    folds = make_folds(feat_df, args.n_folds)

    use_ensemble = ensemble_cfg.build_ensemble and train_cfg.n_seeds > 1
    print(f"Walk-forward: {len(folds)} fold(ов) x {train_cfg.n_seeds} сид(ов) по {data_cfg.ticker}")
    if use_ensemble:
        print(f"Ансамбль сидов включён (веса: {ensemble_cfg.ensemble_weighting}) — "
              f"будет оцениваться дополнительно к отдельным сидам.\n")
    else:
        print("Ансамбль сидов выключен (--build-ensemble не задан или --n-seeds=1) — "
              "оцениваются только отдельные сиды.\n")

    all_rows = []
    fold_agent_returns, fold_hold_returns, fold_agent_sharpes, fold_agent_dds = [], [], [], []
    fold_ensemble_returns, fold_ensemble_sharpes = [], []

    for i, (train_df, test_df) in enumerate(folds, 1):
        print(f"--- Fold {i}/{len(folds)} ---")
        seeds = [train_cfg.base_seed + s for s in range(train_cfg.n_seeds)]

        per_seed_results, ensemble_metrics, hold_metrics = run_fold(
            train_df, test_df, env_cfg, agent_cfg, ensemble_cfg, train_cfg.episodes, seeds
        )

        seed_agent_returns, seed_sharpes, seed_dds = [], [], []
        for seed, agent_m, hold_m in per_seed_results:
            print(f"  [seed {seed}] Агент: return={agent_m['annualized_return']*100:+6.1f}%  "
                  f"sharpe={agent_m['sharpe_ratio']:5.2f}  dd={agent_m['max_drawdown']*100:6.1f}%  "
                  f"| Hold: return={hold_m['annualized_return']*100:+6.1f}%")
            seed_agent_returns.append(agent_m["annualized_return"])
            seed_sharpes.append(agent_m["sharpe_ratio"])
            seed_dds.append(agent_m["max_drawdown"])
            all_rows.append({
                "fold": i, "seed": seed,
                "agent_return": agent_m["annualized_return"], "agent_sharpe": agent_m["sharpe_ratio"],
                "agent_max_dd": agent_m["max_drawdown"], "agent_turnover": agent_m.get("turnover", ""),
                "hold_return": hold_m["annualized_return"], "hold_sharpe": hold_m["sharpe_ratio"],
            })

        if ensemble_metrics is not None:
            print(f"  [ансамбль] Агент: return={ensemble_metrics['annualized_return']*100:+6.1f}%  "
                  f"sharpe={ensemble_metrics['sharpe_ratio']:5.2f}  "
                  f"dd={ensemble_metrics['max_drawdown']*100:6.1f}%")
            all_rows.append({
                "fold": i, "seed": "ensemble",
                "agent_return": ensemble_metrics["annualized_return"],
                "agent_sharpe": ensemble_metrics["sharpe_ratio"],
                "agent_max_dd": ensemble_metrics["max_drawdown"],
                "agent_turnover": ensemble_metrics.get("turnover", ""),
                "hold_return": hold_metrics["annualized_return"], "hold_sharpe": hold_metrics["sharpe_ratio"],
            })
            fold_ensemble_returns.append(ensemble_metrics["annualized_return"])
            fold_ensemble_sharpes.append(ensemble_metrics["sharpe_ratio"])

        print(f"  Fold {i} итог: агент(сиды) return mean={np.mean(seed_agent_returns)*100:+6.1f}% "
              f"std={np.std(seed_agent_returns)*100:.1f}%  | "
              f"hold={hold_metrics['annualized_return']*100:+6.1f}%")
        if ensemble_metrics is not None:
            print(f"  Fold {i} ансамбль: return={ensemble_metrics['annualized_return']*100:+6.1f}%  "
                  f"(vs средний по сидам {np.mean(seed_agent_returns)*100:+6.1f}%)")

        fold_agent_returns.append(np.mean(seed_agent_returns))
        fold_hold_returns.append(hold_metrics["annualized_return"])
        fold_agent_sharpes.append(np.mean(seed_sharpes))
        fold_agent_dds.append(np.mean(seed_dds))

    print("\n=== Итог по всем fold'ам (усреднено по сидам внутри fold'а) ===")
    print(f"Агент(сиды) — средняя годовая доходность: {np.mean(fold_agent_returns)*100:+6.1f}%  "
          f"(std по fold'ам={np.std(fold_agent_returns)*100:.1f}%)")
    print(f"Hold        — средняя годовая доходность: {np.mean(fold_hold_returns)*100:+6.1f}%  "
          f"(std по fold'ам={np.std(fold_hold_returns)*100:.1f}%)")
    print(f"Агент(сиды) — средний Sharpe: {np.mean(fold_agent_sharpes):.2f}")
    print(f"Агент(сиды) — средняя max drawdown: {np.mean(fold_agent_dds)*100:.1f}%")
    print(
        f"\nДоля fold'ов, где средний по сидам агент обыграл buy&hold: "
        f"{np.mean([a > h for a, h in zip(fold_agent_returns, fold_hold_returns)]) * 100:.0f}%"
    )

    if fold_ensemble_returns:
        print("\n=== Итог по ансамблю (усреднено по fold'ам) ===")
        print(f"Ансамбль — средняя годовая доходность: {np.mean(fold_ensemble_returns)*100:+6.1f}%  "
              f"(std по fold'ам={np.std(fold_ensemble_returns)*100:.1f}%)")
        print(f"Ансамбль — средний Sharpe: {np.mean(fold_ensemble_sharpes):.2f}")
        print(
            f"Доля fold'ов, где ансамбль обыграл средний по сидам результат: "
            f"{np.mean([e > a for e, a in zip(fold_ensemble_returns, fold_agent_returns)]) * 100:.0f}%"
        )
        print(
            f"Доля fold'ов, где ансамбль обыграл buy&hold: "
            f"{np.mean([e > h for e, h in zip(fold_ensemble_returns, fold_hold_returns)]) * 100:.0f}%"
        )
    else:
        print(
            "\nℹ️  Ансамбль не собирался ни в одном fold'е "
            "(--build-ensemble не задан или --n-seeds=1)."
        )

    os.makedirs(os.path.dirname(args.results_path) or ".", exist_ok=True)
    with open(args.results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nПодробные результаты сохранены в {args.results_path}")


if __name__ == "__main__":
    main()