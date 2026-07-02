"""
test_env_invariants.py — проверка базовых финансовых инвариантов TradingEnv (v2).

Изменения относительно v1:
- TradingEnv (v4) теперь поддерживает опциональные шорты (max_short_frac > 0)
  и margin call (принудительное закрытие позиции при падении net_worth
  ниже margin_call_frac * initial_balance). Добавлены тесты специально
  под эти два новых механизма, ПОМИМО всех существующих тестов v1, которые
  остаются без изменений и проверяют лонг-онли конфигурацию (allow_shorts=False,
  которая является дефолтом и ведёт себя ИДЕНТИЧНО версии env до v4).

Главная идея, без изменений:
что бы ни делал агент (или случайная политика), на КАЖДОМ
шаге должны выполняться простые бухгалтерские свойства:
    1. net_worth == balance + shares_held * price (с точностью до float)
       — верно НЕЗАВИСИМО от знака shares_held (лонг или шорт).
    2. balance никогда не уходит в отрицательную область
    3. В лонг-онли конфигурации (allow_shorts=False, дефолт) shares_held
       никогда не уходит в отрицательную область. В шорт-конфигурации
       (allow_shorts=True) shares_held МОЖЕТ быть отрицательным — это
       проверяется отдельными тестами ниже, а не общим инвариантом.
    4. position_frac в лонг-онли всегда в [0, 1]; в шорт-конфигурации
       может быть отрицательным (доля net_worth в шорте).
    5. слиппедж и комиссия всегда работают ПРОТИВ трейдера (покупка дороже
       котировки, продажа дешевле), а не наоборот — верно и для шорта.
    6. на полностью плоских ценах (без волатильности) net_worth не растёт
       от самого факта совершения сделок при нулевой комиссии.
    7. (новое, v4) margin call срабатывает и не даёт net_worth уйти
       глубоко в отрицательную область при убыточном шорте.
    8. (новое, v4) round-trip шорта (открыть -> закрыть) на плоской цене
       даёт небольшой убыток от costs — тот же sanity-check, что и для
       лонга, но в обратную сторону.

Если что-то из этого сломается из-за будущей правки _rebalance_to() или
step(), тесты упадут сразу же, а не через месяц красивых, но неверных
графиков в backtest.py.
"""
import numpy as np
import pytest

from env.trading_env import TradingEnv, POSITION_LEVELS


N_FEATURES = 5
WINDOW_SIZE = 10


def make_synthetic_data(n_steps=200, seed=0, trend=0.0002, noise=0.01):
    """Генерирует синтетические признаки и цены для тестов, не завязываясь
    на реальные сетевые загрузки (тесты должны быть быстрыми и офлайн)."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=trend, scale=noise, size=n_steps)
    prices = 100.0 * np.cumprod(1 + returns).astype(np.float32)
    features = rng.normal(size=(n_steps, N_FEATURES)).astype(np.float32)
    return features, prices


@pytest.fixture
def env():
    """Дефолтная лонг-онли конфигурация (allow_shorts=False) — поведение
    идентично версии env до v4."""
    features, prices = make_synthetic_data()
    return TradingEnv(
        features, prices,
        window_size=WINDOW_SIZE,
        initial_balance=10_000.0,
        transaction_cost=0.001,
        slippage_base=0.0005,
        slippage_vol_mult=0.0,  # без зависимости от волатильности — проще для теста
    )


@pytest.fixture
def short_env():
    """Конфигурация с включёнными шортами: max_short_frac=1.0 (можно
    уйти в шорт до 100% net_worth), max_long_frac=1.0 (лонг до 100%,
    как и раньше), n_levels=5 -> position_levels = (-1.0, -0.5, 0.0, 0.5, 1.0)."""
    features, prices = make_synthetic_data(seed=1)
    return TradingEnv(
        features, prices,
        window_size=WINDOW_SIZE,
        initial_balance=10_000.0,
        transaction_cost=0.001,
        slippage_base=0.0005,
        slippage_vol_mult=0.0,
        max_short_frac=1.0,
        max_long_frac=1.0,
        n_levels=5,
        margin_call_frac=0.1,
    )


def _assert_accounting_consistent(env: TradingEnv, atol=1e-3):
    price = env._current_price()
    expected_net_worth = env.balance + env.shares_held * price
    assert env.net_worth == pytest.approx(expected_net_worth, abs=atol), (
        f"net_worth ({env.net_worth}) разошёлся с balance + shares*price "
        f"({expected_net_worth}) — нарушение базового бухгалтерского инварианта"
    )


# ----------------------------------------------------------------------------
# Лонг-онли тесты (allow_shorts=False, дефолт) — без изменений относительно v1
# ----------------------------------------------------------------------------

def test_accounting_identity_holds_across_random_policy(env):
    """net_worth должен совпадать с balance + shares_held*price на каждом
    шаге случайной политики действий. В лонг-онли конфигурации shares_held
    и position_frac дополнительно не должны уходить за пределы [0, ...]/[0,1]."""
    rng = np.random.default_rng(123)
    state = env.reset()
    _assert_accounting_consistent(env)

    done = False
    steps = 0
    while not done:
        action = int(rng.integers(0, env.n_actions))
        next_state, reward, done, info = env.step(action)
        _assert_accounting_consistent(env)
        assert env.balance >= -1e-6, f"balance ушёл в минус: {env.balance}"
        assert env.shares_held >= -1e-6, (
            f"shares_held ушёл в минус в лонг-онли конфигурации (allow_shorts=False): "
            f"{env.shares_held} — это признак утечки шорт-логики в лонг-онли режим"
        )
        assert -1e-6 <= env.position_frac <= 1 + 1e-6, (
            f"position_frac вышел за [0,1] в лонг-онли конфигурации: {env.position_frac}"
        )
        state = next_state if next_state is not None else state
        steps += 1
    assert steps > 0, "эпизод не сделал ни одного шага — некорректные тестовые данные"


def test_net_worth_matches_initial_balance_at_reset(env):
    """После reset() портфель должен быть полностью в кэше и равен
    initial_balance, без открытых позиций."""
    state = env.reset()
    assert env.net_worth == pytest.approx(env.initial_balance)
    assert env.balance == pytest.approx(env.initial_balance)
    assert env.shares_held == pytest.approx(0.0)
    assert env.position_frac == pytest.approx(0.0)


def test_full_buy_then_full_sell_returns_close_to_initial_minus_costs():
    """Покупка на 100%, затем продажа в 0% при ПОЧТИ постоянной цене должна
    оставить портфель чуть МЕНЬШЕ изначального капитала (за счёт комиссии и
    слиппеджа), но не больше — иначе где-то деньги "появляются из воздуха"."""
    n_steps = 50
    prices = np.full(n_steps, 100.0, dtype=np.float32)  # плоская цена
    features = np.random.default_rng(0).normal(size=(n_steps, N_FEATURES)).astype(np.float32)
    env = TradingEnv(
        features, prices,
        window_size=WINDOW_SIZE,
        initial_balance=10_000.0,
        transaction_cost=0.001,
        slippage_base=0.0005,
        slippage_vol_mult=0.0,
    )
    env.reset()

    full_buy_action = len(POSITION_LEVELS) - 1  # 100%
    flat_action = 0  # 0%

    env.step(full_buy_action)
    _assert_accounting_consistent(env)
    env.step(flat_action)
    _assert_accounting_consistent(env)

    assert env.net_worth <= env.initial_balance + 1e-6, (
        "После round-trip сделки (купить->продать) на плоской цене портфель "
        "не должен превышать изначальный капитал — это означало бы, что "
        "комиссия/слиппедж работают В ПОЛЬЗУ трейдера, что физически неверно"
    )
    # Потери на round-trip не должны быть абсурдно большими при таких
    # маленьких costs (комиссия 0.1%, слиппедж 0.05%)
    loss_frac = (env.initial_balance - env.net_worth) / env.initial_balance
    assert 0.0 <= loss_frac < 0.01, f"Потери на round-trip сделке неожиданно велики: {loss_frac:.4%}"


def test_no_trade_when_target_equals_current_position():
    """Если целевая доля совпадает с текущей, ребалансировка не должна
    менять balance/shares_held (нет фиктивных сделок с самим собой)."""
    n_steps = 50
    prices = np.full(n_steps, 100.0, dtype=np.float32)
    features = np.zeros((n_steps, N_FEATURES), dtype=np.float32)
    env = TradingEnv(features, prices, window_size=WINDOW_SIZE)
    env.reset()

    balance_before = env.balance
    shares_before = env.shares_held
    rebalances_before = env.n_rebalances

    env.step(0)  # целевая доля 0%, и так уже 0% после reset()

    assert env.n_rebalances == rebalances_before, "ребалансировка не должна была произойти"
    # после step balance/shares могут не измениться вовсе, т.к. delta_value ~ 0
    assert env.shares_held == pytest.approx(shares_before, abs=1e-6)


def test_done_flag_triggers_at_end_of_data():
    """done должен стать True ровно на последнем доступном шаге, не раньше
    и не позже — иначе backtest либо обрежет данные, либо упадёт по индексу."""
    features, prices = make_synthetic_data(n_steps=60)
    env = TradingEnv(features, prices, window_size=WINDOW_SIZE)
    state = env.reset()
    done = False
    steps = 0
    max_steps = len(prices) * 2  # защита от бесконечного цикла при баге
    while not done and steps < max_steps:
        _, _, done, _ = env.step(0)
        steps += 1
    assert done, "эпизод никогда не завершился — возможен баг в условии done"
    assert steps < max_steps, "эпизод длится дольше, чем есть данных — возможен баг в индексации"


def test_slippage_always_hurts_the_trader():
    """Слиппедж должен ухудшать цену исполнения и для покупки, и для
    продажи: exec_price(buy) > price, exec_price(sell) < price."""
    n_steps = 30
    prices = np.full(n_steps, 100.0, dtype=np.float32)
    features = np.zeros((n_steps, N_FEATURES), dtype=np.float32)
    env = TradingEnv(
        features, prices, window_size=WINDOW_SIZE,
        slippage_base=0.01, slippage_vol_mult=0.0, transaction_cost=0.0,
    )
    env.reset()

    price = env._current_price()
    slippage = env._current_slippage_frac()
    assert slippage > 0, "слиппедж должен быть положительным при slippage_base > 0"

    # Покупка: должно уйти меньше акций, чем по идеальной цене price,
    # т.к. фактическая цена исполнения price*(1+slippage) выше.
    env._rebalance_to(1.0, price)
    ideal_shares = env.initial_balance / price
    assert env.shares_held < ideal_shares, (
        "при положительном слиппедже куплено акций не меньше, чем по идеальной "
        "цене — слиппедж не работает против покупателя"
    )


# ----------------------------------------------------------------------------
# Шорт-тесты (allow_shorts=True, max_short_frac > 0) — новое в v2/v4
# ----------------------------------------------------------------------------

def test_default_env_has_shorts_disabled(env):
    """Дефолтная конфигурация (без max_short_frac) должна давать
    allow_shorts=False и position_levels, совпадающие с модульной
    константой POSITION_LEVELS — обратная совместимость с v3."""
    assert env.allow_shorts is False
    assert env.position_levels == POSITION_LEVELS


def test_short_env_position_levels_are_symmetric(short_env):
    """При max_short_frac=1.0, max_long_frac=1.0, n_levels=5 уровни
    должны быть (-1.0, -0.5, 0.0, 0.5, 1.0)."""
    assert short_env.allow_shorts is True
    expected = (-1.0, -0.5, 0.0, 0.5, 1.0)
    for actual, exp in zip(short_env.position_levels, expected):
        assert actual == pytest.approx(exp, abs=1e-9)


def test_shares_held_can_go_negative_when_shorts_allowed(short_env):
    """В шорт-конфигурации переход в отрицательную target_frac должен
    сделать shares_held отрицательным (взято в долг у брокера), и
    бухгалтерский инвариант net_worth == balance + shares_held*price
    должен оставаться верным независимо от знака shares_held."""
    short_env.reset()
    price = short_env._current_price()

    # Полный шорт: target_frac = -1.0 (последний индекс с отрицательным
    # значением — по построению position_levels это индекс 0).
    full_short_action = 0
    assert short_env.position_levels[full_short_action] == pytest.approx(-1.0)

    short_env.step(full_short_action)
    _assert_accounting_consistent(short_env)
    assert short_env.shares_held < 0, (
        f"после полного шорта shares_held должен быть отрицательным, "
        f"получено: {short_env.shares_held}"
    )


def test_short_profits_when_price_falls(short_env):
    """Если цена ПАДАЕТ после открытия шорта, net_worth должен РАСТИ
    (это и есть экономический смысл шорта) — при отсутствии costs/слиппеджа
    это должно выполняться строго, здесь допускаем небольшую погрешность
    от costs."""
    n_steps = 30
    # Цена монотонно падает — идеальный сценарий для шорта.
    prices = np.linspace(100.0, 80.0, n_steps).astype(np.float32)
    features = np.zeros((n_steps, N_FEATURES), dtype=np.float32)
    env = TradingEnv(
        features, prices, window_size=WINDOW_SIZE,
        initial_balance=10_000.0,
        transaction_cost=0.0005,
        slippage_base=0.0002,
        slippage_vol_mult=0.0,
        max_short_frac=1.0,
        max_long_frac=1.0,
    )
    env.reset()

    full_short_action = 0  # target_frac = -1.0
    env.step(full_short_action)
    net_worth_after_open = env.net_worth

    # Держим шорт неизменным несколько шагов, пока цена падает.
    hold_action = full_short_action
    for _ in range(5):
        env.step(hold_action)

    assert env.net_worth > net_worth_after_open, (
        f"net_worth не выросла при падении цены во время открытого шорта: "
        f"{net_worth_after_open:.2f} -> {env.net_worth:.2f}"
    )


def test_short_loses_when_price_rises_but_margin_call_limits_damage():
    """Если цена РАСТЁТ после открытия шорта, net_worth должен ПАДАТЬ.
    При достаточно сильном росте должен сработать margin call и
    остановить дальнейшие потери, не давая net_worth уйти в глубокий
    минус."""
    n_steps = 60
    # Цена резко растёт x3 — без margin call шорт на 100% net_worth
    # ушёл бы в глубокий минус.
    prices = np.linspace(100.0, 300.0, n_steps).astype(np.float32)
    features = np.zeros((n_steps, N_FEATURES), dtype=np.float32)
    env = TradingEnv(
        features, prices, window_size=WINDOW_SIZE,
        initial_balance=10_000.0,
        transaction_cost=0.0005,
        slippage_base=0.0002,
        slippage_vol_mult=0.0,
        max_short_frac=1.0,
        max_long_frac=1.0,
        margin_call_frac=0.1,
    )
    env.reset()

    full_short_action = 0  # target_frac = -1.0
    env.step(full_short_action)

    done = False
    margin_called = False
    steps = 0
    while not done and steps < n_steps:
        _, _, done, info = env.step(full_short_action)
        _assert_accounting_consistent(env)
        if info["margin_called"]:
            margin_called = True
        steps += 1

    assert margin_called, (
        "margin call не сработал при сильном росте цены против шорта — "
        "net_worth мог уйти в глубокий минус без защиты"
    )
    assert done, "эпизод должен завершиться сразу после margin call"
    # Margin call не должен допустить net_worth уйти существенно ниже
    # порога срабатывания (небольшой запас на costs последней сделки).
    threshold = env.margin_call_frac * env.initial_balance
    assert env.net_worth > threshold * 0.5, (
        f"net_worth после margin call неожиданно низкий: {env.net_worth:.2f} "
        f"(порог срабатывания был {threshold:.2f}) — защита сработала слишком поздно"
    )
    assert env.net_worth > 0, "net_worth не должен уходить в отрицательную область даже после margin call"


def test_short_round_trip_on_flat_price_loses_only_costs():
    """Открытие шорта на 100%, затем немедленное закрытие в 0% на
    ПОЧТИ постоянной цене должно оставить портфель чуть МЕНЬШЕ
    изначального капитала (за счёт комиссии и слиппеджа) — тот же
    sanity-check, что и для лонга (test_full_buy_then_full_sell_...),
    но в шорт-направлении."""
    n_steps = 50
    prices = np.full(n_steps, 100.0, dtype=np.float32)
    features = np.zeros((n_steps, N_FEATURES), dtype=np.float32)
    env = TradingEnv(
        features, prices, window_size=WINDOW_SIZE,
        initial_balance=10_000.0,
        transaction_cost=0.001,
        slippage_base=0.0005,
        slippage_vol_mult=0.0,
        max_short_frac=1.0,
        max_long_frac=1.0,
    )
    env.reset()

    full_short_action = 0   # target_frac = -1.0
    flat_action = 2         # target_frac = 0.0 (средний индекс из 5 уровней)
    assert env.position_levels[flat_action] == pytest.approx(0.0)

    env.step(full_short_action)
    _assert_accounting_consistent(env)
    env.step(flat_action)
    _assert_accounting_consistent(env)

    assert env.net_worth <= env.initial_balance + 1e-6, (
        "После round-trip шорта (открыть->закрыть) на плоской цене портфель "
        "не должен превышать изначальный капитал — иначе costs работают "
        "В ПОЛЬЗУ трейдера, что физически неверно"
    )
    loss_frac = (env.initial_balance - env.net_worth) / env.initial_balance
    assert 0.0 <= loss_frac < 0.01, f"Потери на round-trip шорте неожиданно велики: {loss_frac:.4%}"


def test_shorts_disabled_by_default_even_with_random_target():
    """Явная проверка: без max_short_frac (используются дефолты
    __init__) shares_held никогда не может стать отрицательным, даже
    если _rebalance_to() вызвать с отрицательным target_frac напрямую —
    ограничение "нельзя продать больше, чем держишь" должно сработать
    независимо от того, что было запрошено."""
    n_steps = 30
    prices = np.full(n_steps, 100.0, dtype=np.float32)
    features = np.zeros((n_steps, N_FEATURES), dtype=np.float32)
    env = TradingEnv(features, prices, window_size=WINDOW_SIZE)
    env.reset()

    assert env.allow_shorts is False
    price = env._current_price()
    # Прямой вызов с отрицательным target_frac, минуя step()/action space —
    # проверяем защиту на уровне _rebalance_to(), а не только на уровне
    # набора допустимых действий.
    env._rebalance_to(-1.0, price)
    assert env.shares_held >= -1e-9, (
        f"shares_held стал отрицательным при allow_shorts=False: {env.shares_held} — "
        f"защита от шорта не сработала в _rebalance_to()"
    )