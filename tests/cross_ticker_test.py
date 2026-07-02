"""
cross_ticker_test.py — проверка обобщающей способности агента (v1).

walk_forward.py проверяет устойчивость стратегии ВО ВРЕМЕНИ на одном и том
же тикере. Этот скрипт проверяет устойчивость МЕЖДУ АКТИВАМИ: агент
обучается на корзине тикеров (с помощью MultiTickerSampler — на каждом
эпизоде случайный тикер из корзины), а тестируется на тикере, который
вообще не входил в обучающую корзину.

Если агент работает заметно лучше на "своих" тикерах, чем на отложенном —
это сигнал, что он подгоняется под специфику конкретных бумаг/периодов, а
не учит что-то обобщаемое про рыночное поведение (паттерны импульса,
реакцию на волатильность и т.п.).

Запуск:
    python -m demo.cross_ticker_test \
        --train-tickers AAPL MSFT GOOGL AMZN \
        --holdout-ticker TSLA \
        --start 2015-01-01 --episodes 40 --n-seeds 3
"""
import argparse
import sys
import os
import csv
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import load_multi_ticker_datasets, MultiTickerSampler, load_dataset
from env.trading_env import TradingEnv
from agent.qlearning import DQNAgent
from demo.backtest import (
    compute_risk_metrics,
    buy_and_hold_curve,
    run_backtest,
    run_random_baseline,
)


def train_on_basket(datasets: dict, window_size: int, episodes: int, seed: int):
    """
    Обучает одного агента на смеси тикеров: на каждом эпизоде среда строится
    заново на train-данных случайно выбранного тикера (MultiTickerSampler),
    так что архитектура и веса сети едины для всей корзины — агент не может
    "запомнить" один конкретный временной ряд, ему приходится находить
    признаки, работающие в среднем по разным бумагам.
    """
    sampler = MultiTickerSampler(datasets, seed=seed)

    # state_dim одинаков для всех тикеров (одинаковый набор фичей и
    # window_size), поэтому агента можно создать по любому из них.
    any_ticker = sampler.tickers[0]
    any_features, any_prices, _ = datasets[any_ticker]["train"]
    probe_env = TradingEnv(any_features, any_prices, window_size=window_size)
    agent = DQNAgent(state_dim=probe_env.state_dim, n_actions=probe_env.n_actions, seed=seed)

    episode_rows = []
    for episode in range(1, episodes + 1):
        ticker, (features, prices, _dates) = sampler.sample_train()
        env = TradingEnv(features, prices, window_size=window_size)
        state = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action = agent.select_action(state, explore=True)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state if next_state is not None else state, done)
            agent.learn()
            total_reward += reward
            state = next_state if next_state is not None else state
        agent.decay_epsilon()

        episode_rows.append({
            "seed": seed, "episode": episode, "ticker": ticker,
            "net_worth": env.net_worth, "total_reward": total_reward, "epsilon": agent.epsilon,
        })
        print(
            f"[seed {seed}] Эпизод {episode:3d}/{episodes} | ticker={ticker:6s} | "
            f"Net worth: {env.net_worth:10.2f} | Epsilon: {agent.epsilon:.3f}"
        )

    return agent, episode_rows


def evaluate_on_ticker(agent: DQNAgent, features, prices, window_size: int):
    """Прогоняет жадную (без исследования) политику обученного агента на
    данных одного тикера и считает риск-метрики против baseline."""
    env = TradingEnv(features, prices, window_size=window_size)
    agent_curve, _ = run_backtest(env, agent.online_net)
    hold_curve = buy_and_hold_curve(prices[window_size: window_size + len(agent_curve)], env.initial_balance)
    random_curve, _ = run_random_baseline(env, seed=0)

    agent_metrics = compute_risk_metrics(agent_curve, n_rebalances=env.n_rebalances)
    hold_metrics = compute_risk_metrics(hold_curve)
    random_metrics = compute_risk_metrics(random_curve)
    return agent_metrics, hold_metrics, random_metrics


def main():
    parser = argparse.ArgumentParser(description="Кросс-тикерный тест обобщающей способности агента")
    parser.add_argument("--train-tickers", type=str, nargs="+", default=["AAPL", "MSFT", "GOOGL", "AMZN"],
                         help="Тикеры обучающей корзины")
    parser.add_argument("--holdout-ticker", type=str, default="TSLA",
                         help="Тикер, НЕ входящий в обучающую корзину — используется только для теста")
    parser.add_argument("--start", type=str, default="2015-01-01")
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--episodes", type=int, default=40, help="Эпизодов обучения на корзине (на каждый сид)")
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--results-path", type=str, default="demo/cross_ticker_results.csv")
    args = parser.parse_args()

    if args.holdout_ticker in args.train_tickers:
        raise ValueError(
            f"holdout-ticker '{args.holdout_ticker}' не должен входить в train-tickers "
            f"{args.train_tickers} — иначе тест не проверяет обобщение на новый актив"
        )

    print(f"Обучающая корзина: {args.train_tickers}")
    print(f"Отложенный (holdout) тикер: {args.holdout_ticker}\n")

    print("Загружаю обучающую корзину...")
    train_datasets = load_multi_ticker_datasets(
        args.train_tickers, args.start, args.end, test_ratio=args.test_ratio
    )
    print("Загружаю отложенный тикер...")
    _, _, _, holdout_test_feat, holdout_test_prices, holdout_test_dates = load_dataset(
        args.holdout_ticker, args.start, args.end, test_ratio=args.test_ratio
    )

    all_rows = []
    in_basket_metrics = []   # метрики на test-части тикеров ИЗ корзины (своя test-часть каждого)
    holdout_metrics_list = []
    holdout_random_metrics_list = []

    for s in range(args.n_seeds):
        seed = args.base_seed + s
        print(f"\n=== Сид {seed} ===")
        agent, episode_rows = train_on_basket(train_datasets, args.window_size, args.episodes, seed)
        all_rows.extend(episode_rows)

        # --- оценка на test-частях тикеров ИЗ корзины (in-basket) ---
        print("\n  Оценка на test-частях тикеров из корзины:")
        seed_in_basket = []
        for ticker in args.train_tickers:
            feat, prices, dates = train_datasets[ticker]["test"]
            m, hold_m, rand_m = evaluate_on_ticker(agent, feat, prices, args.window_size)
            seed_in_basket.append(m["annualized_return"])
            print(f"    {ticker:6s}: agent_return={m['annualized_return']*100:+6.1f}%  "
                  f"sharpe={m['sharpe_ratio']:5.2f}  | hold={hold_m['annualized_return']*100:+6.1f}%")
        in_basket_metrics.append(np.mean(seed_in_basket))

        # --- оценка на отложенном тикере (holdout) ---
        holdout_m, holdout_hold_m, holdout_rand_m = evaluate_on_ticker(
            agent, holdout_test_feat, holdout_test_prices, args.window_size
        )
        holdout_metrics_list.append(holdout_m)
        holdout_random_metrics_list.append(holdout_rand_m)
        print(f"\n  Holdout ({args.holdout_ticker}): agent_return={holdout_m['annualized_return']*100:+6.1f}%  "
              f"sharpe={holdout_m['sharpe_ratio']:5.2f}  dd={holdout_m['max_drawdown']*100:6.1f}%")
        print(f"               buy&hold:    return={holdout_hold_m['annualized_return']*100:+6.1f}%  "
              f"sharpe={holdout_hold_m['sharpe_ratio']:5.2f}")
        print(f"               random:      return={holdout_rand_m['annualized_return']*100:+6.1f}%  "
              f"sharpe={holdout_rand_m['sharpe_ratio']:5.2f}")

        all_rows.append({
            "seed": seed, "episode": "FINAL_HOLDOUT", "ticker": args.holdout_ticker,
            "net_worth": "", "total_reward": "",
            "holdout_return": holdout_m["annualized_return"],
            "holdout_sharpe": holdout_m["sharpe_ratio"],
            "holdout_max_dd": holdout_m["max_drawdown"],
        })

    holdout_returns = [m["annualized_return"] for m in holdout_metrics_list]
    holdout_sharpes = [m["sharpe_ratio"] for m in holdout_metrics_list]
    random_returns_on_holdout = [m["annualized_return"] for m in holdout_random_metrics_list]

    print("\n=== Итог: обобщение на отложенный тикер ===")
    print(f"In-basket (свои тикеры) — средняя годовая доходность: {np.mean(in_basket_metrics)*100:+6.1f}%")
    print(f"Holdout ({args.holdout_ticker}) — средняя годовая доходность: "
          f"{np.mean(holdout_returns)*100:+6.1f}% (std={np.std(holdout_returns)*100:.1f}%)")
    print(f"Holdout — средний Sharpe: {np.mean(holdout_sharpes):.2f}")
    print(f"Random baseline на holdout — средняя доходность: {np.mean(random_returns_on_holdout)*100:+6.1f}%")

    generalization_gap = np.mean(in_basket_metrics) - np.mean(holdout_returns)
    print(f"\nGeneralization gap (in-basket − holdout): {generalization_gap*100:+.1f} п.п.")
    if generalization_gap > 0.10:
        print(
            "⚠️  Большой разрыв между in-basket и holdout результатами — "
            "похоже, агент переобучился под тикеры из обучающей корзины и "
            "плохо обобщается на новые активы."
        )
    if np.mean(holdout_sharpes) <= np.mean([m["sharpe_ratio"] for m in holdout_random_metrics_list]):
        print(
            "⚠️  На отложенном тикере агент не превзошёл случайную политику по Sharpe — "
            "выученная стратегия не переносится на новый актив."
        )

    os.makedirs(os.path.dirname(args.results_path) or ".", exist_ok=True)
    fieldnames = sorted({k for row in all_rows for k in row.keys()})
    with open(args.results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"\nПодробные результаты сохранены в {args.results_path}")


if __name__ == "__main__":
    main()