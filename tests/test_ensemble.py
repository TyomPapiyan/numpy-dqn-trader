"""
test_ensemble.py — проверка agent/ensemble.py (EnsembleQNetwork).

Покрывает:
    1. Базовые инварианты конструктора (пустой список членов, отрицательные
       веса, нормировка весов к сумме 1.0, откат на равномерные веса при
       нулевой сумме).
    2. Математическую корректность усреднения Q-значений — forward()
       ансамбля должен совпадать с ручным взвешенным средним forward()
       отдельных сетей, а не просто "не падать".
    3. Проверку совместимости архитектур (_check_compatibility) — разный
       input_dim/output_dim должен кидать EnsembleCompatibilityError, а не
       давать сломанный numpy broadcast где-то внутри forward().
    4. q_disagreement() — нулевой разброс для идентичных сетей, ненулевой
       для разных.
    5. Все три способа построения ансамбля: from_networks (в памяти),
       from_paths / from_glob (с диска, через QNetwork.save()/.meta.json).
    6. save_manifest()/load_manifest() — полный round-trip и явную ошибку,
       если ансамбль собран из сетей без source_path.
    7. get_info()/__len__() — сервисные методы для логирования.
    8. Интеграционный smoke-тест: EnsembleQNetwork можно передать в
       demo.backtest.run_backtest(env, net) вместо QNetwork без изменений
       в самом backtest.py — т.к. оба реализуют совместимый forward(x).

Все сети в тестах — маленькие (input_dim/hidden_dims минимальны), чтобы
тесты были быстрыми; сама числовая корректность DQN-обучения здесь не
проверяется (это отдельная зона agent/qlearning.py и его тестов) — только
механика ансамблирования уже готовых сетей.
"""
import json
import os

import numpy as np
import pytest

from agent.network import QNetwork
from agent.ensemble import EnsembleQNetwork, EnsembleMember, EnsembleCompatibilityError
from env.trading_env import TradingEnv
from demo.backtest import run_backtest


# ----------------------------------------------------------------------------
# Вспомогательные фабрики
# ----------------------------------------------------------------------------

def make_net(seed=0, input_dim=6, output_dim=3, hidden_dims=(8, 4)):
    """Маленькая QNetwork для быстрых тестов ансамблирования."""
    return QNetwork(input_dim=input_dim, hidden_dims=hidden_dims, output_dim=output_dim, seed=seed)


def make_batch(input_dim=6, n_samples=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_samples, input_dim)).astype(np.float32)


def make_synthetic_env_data(n_steps=120, n_features=5, seed=0):
    """Синтетические данные для TradingEnv — без сетевых загрузок, как в
    test_env_invariants.py."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.0002, scale=0.01, size=n_steps)
    prices = 100.0 * np.cumprod(1 + returns).astype(np.float32)
    features = rng.normal(size=(n_steps, n_features)).astype(np.float32)
    return features, prices


# ----------------------------------------------------------------------------
# 1. Базовые инварианты конструктора
# ----------------------------------------------------------------------------

def test_empty_members_raises():
    with pytest.raises(ValueError):
        EnsembleQNetwork([])


def test_negative_weight_raises():
    net1, net2 = make_net(seed=1), make_net(seed=2)
    with pytest.raises(ValueError):
        EnsembleQNetwork.from_networks([net1, net2], weights=[-1.0, 2.0])


def test_weights_are_normalized_to_sum_one():
    net1, net2, net3 = make_net(1), make_net(2), make_net(3)
    ensemble = EnsembleQNetwork.from_networks([net1, net2, net3], weights=[5.0, 3.0, 2.0])
    assert ensemble.weights.sum() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(ensemble.weights, [0.5, 0.3, 0.2], atol=1e-6)


def test_all_zero_weights_fall_back_to_uniform():
    net1, net2 = make_net(1), make_net(2)
    ensemble = EnsembleQNetwork.from_networks([net1, net2], weights=[0.0, 0.0])
    np.testing.assert_allclose(ensemble.weights, [0.5, 0.5], atol=1e-6)


def test_single_member_forward_matches_original_net_exactly():
    """Ансамбль из одной сети не должен ничего искажать: forward() должен
    буквально совпадать с forward() исходной сети (вес нормируется в 1.0)."""
    net = make_net(seed=7)
    ensemble = EnsembleQNetwork.from_networks([net])
    x = make_batch(seed=42)
    np.testing.assert_allclose(ensemble.forward(x), net.forward(x), rtol=1e-6, atol=1e-6)


# ----------------------------------------------------------------------------
# 2. Математическая корректность усреднения Q-значений
# ----------------------------------------------------------------------------

def test_forward_matches_manual_uniform_average():
    net1, net2 = make_net(seed=1), make_net(seed=2)
    x = make_batch(seed=10)
    q1, q2 = net1.forward(x), net2.forward(x)

    ensemble = EnsembleQNetwork.from_networks([net1, net2])  # веса по умолчанию равные
    expected = (q1 + q2) / 2.0
    np.testing.assert_allclose(ensemble.forward(x), expected, rtol=1e-5, atol=1e-6)


def test_forward_matches_manual_weighted_average():
    net1, net2, net3 = make_net(1), make_net(2), make_net(3)
    x = make_batch(seed=11)
    q1, q2, q3 = net1.forward(x), net2.forward(x), net3.forward(x)

    raw_weights = np.array([2.0, 1.0, 1.0])
    ensemble = EnsembleQNetwork.from_networks([net1, net2, net3], weights=list(raw_weights))

    norm_weights = raw_weights / raw_weights.sum()
    expected = norm_weights[0] * q1 + norm_weights[1] * q2 + norm_weights[2] * q3
    np.testing.assert_allclose(ensemble.forward(x), expected, rtol=1e-5, atol=1e-6)


def test_forward_output_shape():
    nets = [make_net(seed=s, input_dim=6, output_dim=5) for s in range(4)]
    ensemble = EnsembleQNetwork.from_networks(nets)
    x = make_batch(input_dim=6, n_samples=9, seed=0)
    q = ensemble.forward(x)
    assert q.shape == (9, 5)


# ----------------------------------------------------------------------------
# 3. Проверка совместимости архитектур
# ----------------------------------------------------------------------------

def test_incompatible_input_dim_raises():
    net_a = make_net(seed=1, input_dim=6)
    net_b = make_net(seed=2, input_dim=7)
    with pytest.raises(EnsembleCompatibilityError):
        EnsembleQNetwork.from_networks([net_a, net_b])


def test_incompatible_output_dim_raises():
    net_a = make_net(seed=1, output_dim=3)
    net_b = make_net(seed=2, output_dim=5)
    with pytest.raises(EnsembleCompatibilityError):
        EnsembleQNetwork.from_networks([net_a, net_b])


def test_from_networks_mismatched_lengths_raises():
    net1, net2 = make_net(1), make_net(2)
    with pytest.raises(ValueError):
        EnsembleQNetwork.from_networks([net1, net2], weights=[1.0])  # 2 сети, 1 вес


# ----------------------------------------------------------------------------
# 4. q_disagreement()
# ----------------------------------------------------------------------------

def test_q_disagreement_zero_for_identical_networks():
    net = make_net(seed=5)
    ensemble = EnsembleQNetwork.from_networks([net, net, net])  # один и тот же объект трижды
    x = make_batch(seed=3)
    disagreement = ensemble.q_disagreement(x)
    np.testing.assert_allclose(disagreement, 0.0, atol=1e-7)


def test_q_disagreement_nonzero_for_different_networks():
    net1, net2 = make_net(seed=1), make_net(seed=99)
    ensemble = EnsembleQNetwork.from_networks([net1, net2])
    x = make_batch(seed=3)
    disagreement = ensemble.q_disagreement(x)
    assert np.all(disagreement >= 0.0)
    assert disagreement.sum() > 0.0, "разные по инициализации сети не должны давать нулевой разброс"


# ----------------------------------------------------------------------------
# 5. Построение ансамбля с диска: from_paths / from_glob
# ----------------------------------------------------------------------------

def _save_seed_nets(tmp_path, seeds=(1, 2), prefix="model_seed", input_dim=6, output_dim=3):
    """Сохраняет по одной QNetwork на каждый seed в tmp_path, возвращает
    список путей в том же порядке, что и seeds."""
    paths = []
    for seed in seeds:
        net = make_net(seed=seed, input_dim=input_dim, output_dim=output_dim)
        path = str(tmp_path / f"{prefix}{seed}.npz")
        net.save(path, extra_meta={"seed": seed})
        paths.append(path)
    return paths


def test_from_paths_roundtrip_loads_correct_members(tmp_path):
    paths = _save_seed_nets(tmp_path, seeds=(1, 2))
    ensemble = EnsembleQNetwork.from_paths(paths, weights=[3.0, 1.0])

    assert len(ensemble) == 2
    info = ensemble.get_info()
    assert [m["seed"] for m in info] == [1, 2]
    assert [m["source_path"] for m in info] == paths
    np.testing.assert_allclose([m["weight"] for m in info], [0.75, 0.25], atol=1e-6)


def test_from_paths_weights_length_mismatch_raises(tmp_path):
    paths = _save_seed_nets(tmp_path, seeds=(1, 2))
    with pytest.raises(ValueError):
        EnsembleQNetwork.from_paths(paths, weights=[1.0])  # 2 пути, 1 вес


def test_from_paths_empty_list_raises():
    with pytest.raises(ValueError):
        EnsembleQNetwork.from_paths([])


def test_from_paths_missing_meta_json_raises(tmp_path):
    """Без <path>.meta.json собрать сеть с правильной архитектурой невозможно
    (input_dim/output_dim неизвестны) — from_paths должен явно упасть, а не
    угадывать размеры."""
    net = make_net(seed=1)
    path = str(tmp_path / "no_meta.npz")
    net.save(path, extra_meta={"seed": 1})
    meta_path = QNetwork._meta_path(path)
    os.remove(meta_path)
    assert not os.path.exists(meta_path)

    with pytest.raises(EnsembleCompatibilityError):
        EnsembleQNetwork.from_paths([path], strict=True)
    # текущая реализация _load_network_with_meta падает независимо от
    # strict, если .meta.json физически отсутствует (не хватает
    # input_dim/output_dim для конструирования сети) — фиксируем это
    # поведение явно, чтобы будущая правка не поменяла его незаметно.
    with pytest.raises(EnsembleCompatibilityError):
        EnsembleQNetwork.from_paths([path], strict=False)


def test_from_glob_finds_matching_files(tmp_path):
    _save_seed_nets(tmp_path, seeds=(1, 2, 3), prefix="dqn_agent_seed")
    pattern = str(tmp_path / "dqn_agent_seed*.npz")
    ensemble = EnsembleQNetwork.from_glob(pattern)
    assert len(ensemble) == 3
    seeds = sorted(m["seed"] for m in ensemble.get_info())
    assert seeds == [1, 2, 3]


def test_from_glob_no_match_raises(tmp_path):
    pattern = str(tmp_path / "nonexistent_seed*.npz")
    with pytest.raises(ValueError):
        EnsembleQNetwork.from_glob(pattern)


# ----------------------------------------------------------------------------
# 6. save_manifest() / load_manifest()
# ----------------------------------------------------------------------------

def test_save_manifest_requires_source_path():
    """Ансамбль, собранный из сетей в памяти (from_networks), не имеет
    source_path у своих членов — save_manifest() должен явно об этом
    сообщить, а не молча записать null-пути."""
    net1, net2 = make_net(1), make_net(2)
    ensemble = EnsembleQNetwork.from_networks([net1, net2])
    with pytest.raises(ValueError):
        ensemble.save_manifest("unused_path_ensemble.json")


def test_save_and_load_manifest_roundtrip(tmp_path):
    paths = _save_seed_nets(tmp_path, seeds=(10, 20))
    original = EnsembleQNetwork.from_paths(paths, weights=[7.0, 3.0])

    manifest_path = str(tmp_path / "my_ensemble.json")
    original.save_manifest(manifest_path)
    assert os.path.exists(manifest_path)

    with open(manifest_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    assert len(raw["members"]) == 2
    assert raw["members"][0]["path"] == paths[0]

    loaded = EnsembleQNetwork.load_manifest(manifest_path)
    assert len(loaded) == len(original)
    np.testing.assert_allclose(loaded.weights, original.weights, atol=1e-6)

    loaded_seeds = [m["seed"] for m in loaded.get_info()]
    original_seeds = [m["seed"] for m in original.get_info()]
    assert loaded_seeds == original_seeds

    # forward() загруженного из манифеста ансамбля должен давать те же
    # Q-значения, что и оригинальный ансамбль (веса и сети идентичны).
    x = make_batch(seed=0)
    np.testing.assert_allclose(loaded.forward(x), original.forward(x), rtol=1e-5, atol=1e-6)


def test_load_manifest_with_no_members_raises(tmp_path):
    manifest_path = tmp_path / "empty_ensemble.json"
    manifest_path.write_text(json.dumps({"members": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        EnsembleQNetwork.load_manifest(str(manifest_path))


# ----------------------------------------------------------------------------
# 7. Сервисные методы: get_info() / __len__()
# ----------------------------------------------------------------------------

def test_len_returns_member_count():
    nets = [make_net(seed=s) for s in range(4)]
    ensemble = EnsembleQNetwork.from_networks(nets)
    assert len(ensemble) == 4


def test_get_info_structure_and_values():
    net1, net2 = make_net(1), make_net(2)
    metas = [{"seed": 1, "ticker": "AAPL"}, {"seed": 2, "ticker": "AAPL"}]
    ensemble = EnsembleQNetwork.from_networks([net1, net2], weights=[1.0, 1.0], metas=metas)

    info = ensemble.get_info()
    assert len(info) == 2
    for i, entry in enumerate(info):
        assert set(entry.keys()) == {"index", "seed", "weight", "source_path"}
        assert entry["index"] == i
        assert entry["source_path"] is None  # from_networks не задаёт source_path
    assert [entry["seed"] for entry in info] == [1, 2]
    np.testing.assert_allclose([entry["weight"] for entry in info], [0.5, 0.5], atol=1e-6)


def test_ensemble_member_seed_property_without_meta():
    """EnsembleMember без meta (например, собран вручную) не должен падать
    при обращении к .seed — просто вернуть None."""
    net = make_net(seed=1)
    member = EnsembleMember(net=net, weight=1.0)
    assert member.seed is None


# ----------------------------------------------------------------------------
# 8. Интеграция с demo.backtest.run_backtest — совместимость интерфейса
# ----------------------------------------------------------------------------

def test_ensemble_is_drop_in_replacement_for_qnetwork_in_run_backtest():
    """EnsembleQNetwork должен работать в run_backtest() так же, как и
    одиночная QNetwork — оба реализуют forward(x) -> (batch, n_actions).
    Проверяем, что бэктест через ансамбль не падает и возвращает кривую
    net worth и список действий согласованной длины."""
    window_size = 10
    features, prices = make_synthetic_env_data(n_steps=150, n_features=5, seed=1)
    env = TradingEnv(features, prices, window_size=window_size)

    nets = [
        QNetwork(input_dim=env.state_dim, output_dim=env.n_actions, seed=s)
        for s in (1, 2, 3)
    ]
    ensemble = EnsembleQNetwork.from_networks(nets, weights=[3.0, 2.0, 1.0])

    curve, actions_taken = run_backtest(env, ensemble)

    assert len(curve) == len(actions_taken) + 1
    assert curve[0] == pytest.approx(env.initial_balance)
    assert all(0 <= a < env.n_actions for a in actions_taken)


def test_ensemble_forward_differs_from_any_single_member_in_general():
    """Sanity-проверка: усреднённые Q-значения ансамбля в общем случае не
    совпадают ни с одним отдельным членом (иначе усреднение вырождено) —
    проверяем на случайных, заведомо разных по инициализации сетях."""
    net1, net2 = make_net(seed=1), make_net(seed=123)
    ensemble = EnsembleQNetwork.from_networks([net1, net2])
    x = make_batch(seed=0)

    q_ensemble = ensemble.forward(x)
    q1 = net1.forward(x)
    q2 = net2.forward(x)

    assert not np.allclose(q_ensemble, q1)
    assert not np.allclose(q_ensemble, q2)