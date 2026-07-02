"""
training/train.py — обучение DQN торгового агента, мультисид (v3).

Изменения относительно v2:
    Раньше параметры мультисид/ансамбль-логики (--no-save-all-seeds,
    --no-ensemble, --ensemble-weighting, --ensemble-manifest-path) были
    собственными argparse-флагами этого скрипта, отдельными от RunConfig.
    Это дублировало дефолты, которые GUI (gui/app.py) задавал захардкоженно
    (True/True), и создавало риск разъехаться при следующей правке.

    Теперь все параметры ансамбля читаются из единой секции
    config.EnsembleConfig (внутри RunConfig.ensemble), как и данные/среда/
    агент/обучение:
        --save-all-seeds / --no-save-all-seeds   (было --no-save-all-seeds)
        --build-ensemble / --no-build-ensemble   (было --no-ensemble)
        --ensemble-weighting {uniform,net_worth} (то же имя, что и раньше)
        --ensemble-manifest-path <path>          (то же имя, что и раньше)
    Флаги генерируются автоматически add_dataclass_arguments(RunConfig) —
    добавлять их вручную больше не нужно.

    Валидация (build_ensemble=True требует save_all_seeds=True) теперь
    происходит внутри EnsembleConfig.__post_init__ и срабатывает
    одинаково независимо от источника конфига (CLI/GUI/JSON) — main()
    просто ловит ValueError и печатает понятную ошибку вместо трейсбэка.

Поведение относительно сохранения моделей не изменилось:
    1. Веса КАЖДОГО обученного сида сохраняются на диск отдельным файлом
       (seed_model_path()), если ensemble_cfg.save_all_seeds=True.
    2. По всем сохранённым сидам собирается EnsembleQNetwork
       (agent/ensemble.py) и сохраняется как манифест
       (ensemble_cfg.ensemble_manifest_path), если ensemble_cfg.build_ensemble=True.
       Веса усреднения — по ensemble_cfg.ensemble_weighting
       ("net_worth" по умолчанию, либо "uniform").
    3. Сохранение "лучшего" сида по прежнему пути (train_cfg.save_path)
       не изменилось — обратная совместимость с demo/backtest.py и
       gui/app.py, которые по умолчанию грузят один файл.
"""
import argparse
import sys
import os
import csv
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import load_dataset
from env.trading_env import TradingEnv
from agent.qlearning import DQNAgent
from agent.ensemble import EnsembleQNetwork
from config import RunConfig, add_dataclass_arguments, run_config_from_args


def run_episode(env, agent, train_mode=True):
    state = env.reset()
    done = False
    total_reward = 0.0
    losses = []
    while not done:
        action = agent.select_action(state, explore=train_mode)
        next_state, reward, done, info = env.step(action)
        if train_mode:
            agent.remember(state, action, reward, next_state if next_state is not None else state, done)
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
        total_reward += reward
        state = next_state if next_state is not None else state
    if train_mode:
        agent.decay_epsilon()
    avg_loss = float(np.mean(losses)) if losses else None
    return env.net_worth, total_reward, avg_loss


def train_one_seed(train_feat, train_prices, run_config: RunConfig, seed):
    train_env = TradingEnv(train_feat, train_prices, **run_config.env.to_env_kwargs())
    agent = DQNAgent(
        state_dim=train_env.state_dim, n_actions=train_env.n_actions, seed=seed,
        **run_config.agent.to_agent_kwargs(),
    )

    episodes = run_config.train.episodes
    net_worth_history, reward_history, rows = [], [], []
    for episode in range(1, episodes + 1):
        net_worth, total_reward, avg_loss = run_episode(train_env, agent, train_mode=True)
        net_worth_history.append(net_worth)
        reward_history.append(total_reward)
        profit_pct = (net_worth / train_env.initial_balance - 1) * 100
        loss_str = f"{avg_loss:.5f}" if avg_loss is not None else "—"
        print(
            f"[seed {seed}] Эпизод {episode:3d}/{episodes} | "
            f"Net worth: {net_worth:10.2f} ({profit_pct:+6.2f}%) | "
            f"Epsilon: {agent.epsilon:.3f} | Loss: {loss_str}"
        )
        rows.append({
            "seed": seed, "episode": episode, "net_worth": net_worth,
            "total_reward": total_reward, "epsilon": agent.epsilon,
            "avg_loss": avg_loss if avg_loss is not None else "",
        })
    return agent, train_env, net_worth_history, reward_history, rows


def seed_model_path(save_path: str, seed: int) -> str:
    """
    Строит путь для весов отдельного сида на основе основного save_path.
    'models/dqn_agent.npz' + seed=43 -> 'models/dqn_agent_seed43.npz'.

    Используется для сохранения ВСЕХ обученных сидов на диск (не только
    лучшего), чтобы потом собрать по ним EnsembleQNetwork.from_paths()/
    from_glob('models/dqn_agent_seed*.npz').
    """
    base, ext = os.path.splitext(save_path)
    if not ext:
        ext = ".npz"
    return f"{base}_seed{seed}{ext}"


def save_all_seed_models(results, run_config: RunConfig) -> list:
    """
    Сохраняет веса каждого обученного сида отдельным файлом (через
    seed_model_path()), с полным run_config в extra_meta (плюс сам seed).
    Возвращает список путей в том же порядке, что и `results`, — для
    последующей сборки ансамбля.
    """
    train_cfg = run_config.train
    os.makedirs(os.path.dirname(train_cfg.save_path) or ".", exist_ok=True)

    paths = []
    for net_worth, agent, env, nw_hist, rw_hist, seed in results:
        path = seed_model_path(train_cfg.save_path, seed)
        agent.online_net.save(
            path,
            extra_meta={**run_config.to_dict(), "seed": seed},
        )
        paths.append(path)
        print(f"  💾  Сид {seed}: веса сохранены в {path} (net worth {net_worth:.2f})")
    return paths


def build_and_save_ensemble(results, seed_paths: list, weighting: str, manifest_path: str) -> EnsembleQNetwork:
    """
    Собирает EnsembleQNetwork по путям, сохранённым save_all_seed_models(),
    и записывает манифест (список путей + веса усреднения) на диск.

    weighting:
        "uniform"   — все сиды усредняются с равным весом.
        "net_worth" — вес сида пропорционален его финальному net_worth на
                       train-данных.
    """
    if weighting == "net_worth":
        weights = [net_worth for net_worth, _, _, _, _, _ in results]
    elif weighting == "uniform":
        weights = None
    else:
        raise ValueError(f"Неизвестная схема весов ансамбля: '{weighting}'")

    ensemble = EnsembleQNetwork.from_paths(seed_paths, weights=weights)
    ensemble.save_manifest(manifest_path)
    return ensemble


def main():
    parser = argparse.ArgumentParser(description="Обучение DQN торгового агента")
    add_dataclass_arguments(parser, RunConfig)
    args = parser.parse_args()

    try:
        run_config = run_config_from_args(args, RunConfig)
    except ValueError as e:
        parser.error(str(e))
        return

    data_cfg = run_config.data
    train_cfg = run_config.train
    ensemble_cfg = run_config.ensemble

    print(f"Загружаю данные для {data_cfg.ticker}...")
    train_feat, train_prices, train_dates, test_feat, test_prices, test_dates = load_dataset(
        data_cfg.ticker, **data_cfg.to_dataset_kwargs()
    )
    print(f"Train: {len(train_feat)} дней | Test: {len(test_feat)} дней")

    all_rows = []
    results = []

    print(f"\nНачинаю обучение ({train_cfg.n_seeds} сид(ов))...\n")
    for i in range(train_cfg.n_seeds):
        seed = train_cfg.base_seed + i
        agent, env, nw_hist, rw_hist, rows = train_one_seed(train_feat, train_prices, run_config, seed)
        all_rows.extend(rows)
        results.append((nw_hist[-1], agent, env, nw_hist, rw_hist, seed))

    final_net_worths = [r[0] for r in results]
    print("\n=== Итог по сидам ===")
    print(f"Финальный net worth: mean={np.mean(final_net_worths):.2f}  std={np.std(final_net_worths):.2f}")
    for nw, _, _, _, _, seed in results:
        print(f"  seed {seed}: {nw:.2f} ({(nw / results[0][2].initial_balance - 1) * 100:+.2f}%)")

    best = max(results, key=lambda r: r[0])
    best_net_worth, best_agent, best_env, best_nw_hist, best_rw_hist, best_seed = best
    print(f"\nЛучший сид: {best_seed} (net worth {best_net_worth:.2f}) — сохраняю его веса.")

    os.makedirs(os.path.dirname(train_cfg.save_path) or ".", exist_ok=True)
    # extra_meta берётся из полного RunConfig.to_dict() — это гарантирует,
    # что в .meta.json попадают все параметры, реально влиявшие на прогон
    # (data/env/agent/train/ensemble секции), а не только вручную
    # перечисленный набор полей.
    best_agent.online_net.save(
        train_cfg.save_path,
        extra_meta={
            **run_config.to_dict(),
            "seed": best_seed,
            "n_seeds_tried": train_cfg.n_seeds,
        },
    )
    print(f"Веса лучшего сида сохранены в {train_cfg.save_path}")

    # --- сохранение весов ВСЕХ сидов + сборка ансамбля ---
    if not ensemble_cfg.save_all_seeds:
        # ensemble_cfg.build_ensemble гарантированно False в этом случае
        # (EnsembleConfig.__post_init__ не пропустил бы build_ensemble=True
        # при save_all_seeds=False), поэтому дополнительная проверка не нужна.
        print(
            "\nℹ️  --no-save-all-seeds: сохранён только лучший сид, "
            "веса остальных сидов и ансамбль не собираются."
        )
    else:
        print(f"\nСохраняю веса всех {len(results)} сид(ов) на диск...")
        seed_paths = save_all_seed_models(results, run_config)

        if not ensemble_cfg.build_ensemble:
            print("Сборка ансамбля пропущена (--no-build-ensemble).")
        else:
            manifest_path = ensemble_cfg.ensemble_manifest_path
            if manifest_path is None:
                base, _ = os.path.splitext(train_cfg.save_path)
                manifest_path = f"{base}_ensemble.json"

            ensemble = build_and_save_ensemble(
                results, seed_paths, weighting=ensemble_cfg.ensemble_weighting, manifest_path=manifest_path
            )
            print(f"\n🧩  Ансамбль из {len(ensemble)} сид(ов) собран (веса: {ensemble_cfg.ensemble_weighting}).")
            for member_info in ensemble.get_info():
                print(f"    seed {member_info['seed']}: вес={member_info['weight']:.3f}  {member_info['source_path']}")
            print(f"Манифест ансамбля сохранён в {manifest_path}")
            print(
                "Загрузить обратно: "
                "agent.ensemble.EnsembleQNetwork.load_manifest(" + repr(manifest_path) + ")"
            )

    os.makedirs(os.path.dirname(train_cfg.log_path) or ".", exist_ok=True)
    with open(train_cfg.log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "episode", "net_worth", "total_reward", "epsilon", "avg_loss"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nCSV-лог сохранён в {train_cfg.log_path}")

    os.makedirs(os.path.dirname(train_cfg.plot_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for _, _, _, nw_hist, rw_hist, seed in results:
        alpha = 1.0 if seed == best_seed else 0.35
        axes[0].plot(nw_hist, alpha=alpha, label=f"seed {seed}" if train_cfg.n_seeds > 1 else None)
        axes[1].plot(rw_hist, alpha=alpha, label=f"seed {seed}" if train_cfg.n_seeds > 1 else None)
    axes[0].axhline(best_env.initial_balance, color="gray", linestyle="--", label="Стартовый капитал")
    axes[0].set_title("Net worth по эпизодам")
    axes[0].set_xlabel("Эпизод")
    axes[0].set_ylabel("Net worth")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Суммарная награда по эпизодам")
    axes[1].set_xlabel("Эпизод")
    axes[1].set_ylabel("Total reward")
    if train_cfg.n_seeds > 1:
        axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(train_cfg.plot_path, dpi=120)
    print(f"График обучения сохранён в {train_cfg.plot_path}")


if __name__ == "__main__":
    main()