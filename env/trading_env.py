"""
trading_env.py — симуляция рынка для RL-агента (v4, шорты + margin call).

История изменений:
v3: слиппедж, зависящий от объёма/волатильности; no-lookahead инвариант.
v4:
  - Шорты (опционально, выключены по умолчанию). POSITION_LEVELS больше
    не жёстко (0.0, 0.25, 0.50, 0.75, 1.0) — это набор строится в
    __init__ из новых параметров:
        max_short_frac : максимальная доля net_worth в шорте (0.0 =
                          шорты выключены — старое поведение без изменений)
        max_long_frac  : максимальная доля net_worth в лонге (по
                          умолчанию 1.0, как и раньше)
        n_levels       : количество уровней позиции (по умолчанию 5)
    self.position_levels = linspace(-max_short_frac, max_long_frac, n_levels).
    При дефолтных значениях (max_short_frac=0.0, max_long_frac=1.0,
    n_levels=5) это даёт РОВНО ТЕ ЖЕ уровни (0.0, 0.25, 0.50, 0.75, 1.0),
    что и в v3 — полная обратная совместимость по умолчанию.

    Модульные константы POSITION_LEVELS и ACTION_NAMES НЕ удалены и не
    изменены — они и раньше, и сейчас описывают именно дефолтный
    лонг-онли набор уровней и используются напрямую в
    tests/test_env_invariants.py и других модулях. Для конфигураций С
    шортами (max_short_frac > 0) нужно использовать per-instance
    env.position_levels / env.action_names, а не модульные константы —
    они не совпадают с фактическими уровнями конкретного env.

  - shares_held может уходить в отрицательную область ТОЛЬКО когда
    allow_shorts=True (т.е. max_short_frac > 0). При allow_shorts=False
    ограничение "нельзя продать больше, чем держишь" сохранено
    буквально как в v3 — поведение лонг-онли конфигурации НЕ МЕНЯЕТСЯ
    ни на бит.

  - Margin call: если net_worth падает ниже margin_call_frac *
    initial_balance (по умолчанию 10%), позиция принудительно
    закрывается в 0% по текущей цене (с учётом costs) и эпизод
    завершается (done=True) на этом шаге. Это защитный пол против
    неограниченного риска шорта (в лонге максимальный убыток — 100%,
    цена не может уйти ниже нуля; в шорте убыток теоретически
    неограничен, и без margin call net_worth может уйти в отрицательную
    область, что ломает деление в position_frac). Применяется
    одинаково в лонг-онли и шорт-конфигурациях (в лонг-онли он просто
    почти никогда не сработает при разумных ценах, но защищает от
    патологических сценариев).

Важный инвариант (no-lookahead), без изменений с v3:
  На шаге t наблюдение _get_observation() строится по окну признаков
  features[t-window_size : t), т.е. НЕ включает признаки на самом шаге t.
  Исполнение сделки в step() происходит по цене prices[current_step] —
  той же цене, которая отсутствует в только что выданном наблюдении (она
  появится в наблюдении лишь на следующем шаге). Иными словами: агент
  принимает решение, не видя цену/признаки дня, по которому оно
  исполняется — будущая информация в state не протекает.
"""
import numpy as np
from collections import deque

# Дефолтный лонг-онли набор уровней позиции — используется, если
# TradingEnv создаётся без max_short_frac/max_long_frac/n_levels (или с
# их дефолтными значениями max_short_frac=0.0, max_long_frac=1.0,
# n_levels=5), а также напрямую импортируется тестами и другими
# модулями, которые ожидают именно эти 5 значений. НЕ используйте эти
# константы для env с включёнными шортами (max_short_frac > 0) — там
# фактические уровни — env.position_levels, они не совпадают с этим
# набором.
POSITION_LEVELS = (0.0, 0.25, 0.50, 0.75, 1.0)


def _format_position_label(frac: float) -> str:
    """'0.25' -> '25%', '-0.5' -> '-50%', '0.0' -> '0%'. Используется и
    для модульного ACTION_NAMES (лонг-онли), и для per-instance
    env.action_names (в т.ч. с шортами)."""
    pct = int(round(frac * 100))
    return f"{pct}%"


ACTION_NAMES = {i: _format_position_label(p) for i, p in enumerate(POSITION_LEVELS)}


class TradingEnv:
    def __init__(
        self,
        features: np.ndarray,
        prices: np.ndarray,
        window_size: int = 10,
        initial_balance: float = 10_000.0,
        transaction_cost: float = 0.001,
        overtrading_penalty: float = 0.0005,
        sharpe_window: int = 20,
        reward_weights: dict = None,
        slippage_base: float = 0.0005,
        slippage_vol_mult: float = 2.0,
        volatility_col_idx: int = None,
        max_short_frac: float = 0.0,
        max_long_frac: float = 1.0,
        n_levels: int = 5,
        margin_call_frac: float = 0.1,
        margin_call_penalty: float = 1.0,
    ):
        assert len(features) == len(prices), "features и prices должны быть одной длины"
        assert len(features) > window_size + 1, "Недостаточно данных для заданного window_size"
        assert max_short_frac >= 0.0, "max_short_frac не может быть отрицательным (это доля, не знак)"
        assert max_long_frac > 0.0, "max_long_frac должен быть положительным"
        assert n_levels >= 2, "n_levels должен быть не меньше 2 (иначе нет выбора действий)"
        assert 0.0 <= margin_call_frac < 1.0, "margin_call_frac должен быть в [0, 1)"

        self.features = features.astype(np.float32)
        self.prices = prices.astype(np.float32)
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.overtrading_penalty = overtrading_penalty
        self.sharpe_window = sharpe_window
        self.reward_weights = reward_weights or {"step": 1.0, "sharpe": 0.3, "terminal": 1.0}
        self.slippage_base = slippage_base
        self.slippage_vol_mult = slippage_vol_mult
        self.volatility_col_idx = volatility_col_idx
        self.n_features = features.shape[1]
        self.state_dim = self.window_size * self.n_features + 3

        # --- уровни позиции: динамические, зависят от max_short_frac ---
        self.max_short_frac = max_short_frac
        self.max_long_frac = max_long_frac
        self.allow_shorts = max_short_frac > 1e-12
        self.position_levels = tuple(
            float(x) for x in np.linspace(-max_short_frac, max_long_frac, n_levels)
        )
        self.action_names = {
            i: _format_position_label(p) for i, p in enumerate(self.position_levels)
        }
        self.n_actions = len(self.position_levels)

        # --- margin call: защитный пол против неограниченного риска шорта ---
        self.margin_call_frac = margin_call_frac
        self.margin_call_penalty = margin_call_penalty

        self.reset()

    def reset(self) -> np.ndarray:
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.position_frac = 0.0
        self.target_frac_prev = 0.0
        self.net_worth = self.initial_balance
        self.prev_net_worth = self.initial_balance
        self.returns_window = deque(maxlen=self.sharpe_window)
        self.n_rebalances = 0
        self.margin_called = False
        self.history = []
        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        # Окно [current_step - window_size, current_step) — строго до
        # текущего шага, см. docstring модуля про no-lookahead.
        window = self.features[self.current_step - self.window_size: self.current_step]
        flat_window = window.flatten()
        norm_balance = self.net_worth / self.initial_balance
        last_change = self.target_frac_prev
        obs = np.concatenate(
            [flat_window, [norm_balance, self.position_frac, last_change]]
        ).astype(np.float32)
        return obs

    def _current_price(self) -> float:
        return float(self.prices[self.current_step])

    def _current_slippage_frac(self) -> float:
        if self.volatility_col_idx is None:
            return self.slippage_base
        vol_raw = self.features[self.current_step, self.volatility_col_idx]
        vol_signal = np.log1p(np.exp(np.clip(vol_raw, -10, 10)))
        return self.slippage_base * (1.0 + self.slippage_vol_mult * vol_signal)

    def _rebalance_to(self, target_frac: float, price: float):
        """
        Ребалансирует портфель к target_frac (доля net_worth в позиции,
        может быть отрицательной, если allow_shorts=True).

        При allow_shorts=False поведение ИДЕНТИЧНО v3: продажа не может
        превысить текущий shares_held (нельзя продать то, чего нет).
        При allow_shorts=True это ограничение снимается для сделок,
        уходящих в шорт (target_value < 0 или переход через 0) — тогда
        shares_held может стать отрицательным, что означает "взято в
        долг у брокера". net_worth = balance + shares_held * price
        остаётся верной формулой независимо от знака shares_held —
        рост цены при отрицательном shares_held уменьшает net_worth
        (убыток шорта), падение цены — увеличивает (прибыль шорта).
        """
        target_value = self.net_worth * target_frac
        current_value = self.shares_held * price
        delta_value = target_value - current_value
        if abs(delta_value) < 1e-8:
            return

        slippage_frac = self._current_slippage_frac()
        cost = abs(delta_value) * self.transaction_cost

        if delta_value > 0:
            # Покупка (в т.ч. покрытие шорта, если shares_held < 0).
            exec_price = price * (1 + slippage_frac)
            spend = min(delta_value, self.balance)
            shares_bought = (spend - cost) / exec_price if spend > cost else 0.0
            self.shares_held += max(shares_bought, 0.0)
            self.balance -= spend
        else:
            # Продажа (в т.ч. открытие/увеличение шорта, если
            # allow_shorts=True и delta_value уходит дальше текущего
            # shares_held).
            exec_price = price * (1 - slippage_frac)
            shares_to_sell = -delta_value / price
            if not self.allow_shorts:
                # Буквально то же ограничение, что было в v3: нельзя
                # продать больше, чем держишь. Сохранено без изменений
                # для лонг-онли конфигурации.
                shares_to_sell = min(shares_to_sell, self.shares_held)
            proceeds = shares_to_sell * exec_price * (1 - self.transaction_cost)
            self.shares_held -= shares_to_sell
            self.balance += proceeds

        self.n_rebalances += 1

    def _check_margin_call(self, price: float) -> bool:
        """
        Если net_worth упал ниже margin_call_frac * initial_balance,
        принудительно закрывает позицию по текущей цене (с учётом
        costs/слиппеджа) и сигнализирует, что эпизод должен завершиться.

        Это защитный пол, а не полноценная модель маржи: без него шорт
        (или патологический лонг-сценарий) может увести net_worth в
        отрицательную область, что ломает position_frac = value/net_worth
        и делает дальнейшую симуляцию физически бессмысленной.
        """
        threshold = self.margin_call_frac * self.initial_balance
        current_net_worth = self.balance + self.shares_held * price
        if current_net_worth >= threshold:
            return False

        self._rebalance_to(0.0, price)
        self.margin_called = True
        return True

    def step(self, action: int):
        target_frac = self.position_levels[action]
        price = self._current_price()
        self._rebalance_to(target_frac, price)

        self.current_step += 1
        done = self.current_step >= len(self.prices) - 1
        new_price = self._current_price()

        margin_call_triggered = self._check_margin_call(new_price)
        if margin_call_triggered:
            done = True

        self.net_worth = self.balance + self.shares_held * new_price
        self.position_frac = (self.shares_held * new_price) / max(self.net_worth, 1e-8)

        step_return = np.log(max(self.net_worth, 1e-8) / max(self.prev_net_worth, 1e-8))
        self.returns_window.append(step_return)

        if len(self.returns_window) >= 5:
            window_arr = np.array(self.returns_window)
            mean_r = window_arr.mean()
            std_r = window_arr.std() + 1e-6
            sharpe_component = mean_r / std_r
        else:
            sharpe_component = 0.0

        changed_position = abs(target_frac - self.target_frac_prev) > 1e-8
        overtrade_cost = self.overtrading_penalty if changed_position else 0.0
        self.target_frac_prev = target_frac

        terminal_bonus = 0.0
        if done:
            total_return = (self.net_worth - self.initial_balance) / self.initial_balance
            terminal_bonus = total_return

        margin_call_cost = self.margin_call_penalty if margin_call_triggered else 0.0

        w = self.reward_weights
        reward = (
            w["step"] * step_return
            + w["sharpe"] * sharpe_component
            - overtrade_cost
            - margin_call_cost
            + (w["terminal"] * terminal_bonus if done else 0.0)
        )

        self.prev_net_worth = self.net_worth
        self.history.append((self.current_step, action, self.net_worth, self.position_frac))

        next_obs = self._get_observation() if not done else None
        info = {
            "net_worth": self.net_worth,
            "balance": self.balance,
            "shares_held": self.shares_held,
            "position_frac": self.position_frac,
            "price": new_price,
            "target_frac": target_frac,
            "action_name": self.action_names[action],
            "rebalanced": changed_position,
            "n_rebalances": self.n_rebalances,
            "margin_called": margin_call_triggered,
        }
        return next_obs, reward, done, info

    def render(self):
        print(
            f"Step {self.current_step:5d} | "
            f"Balance: {self.balance:10.2f} | "
            f"Position: {self.position_frac * 100:5.1f}% | "
            f"Net worth: {self.net_worth:10.2f}"
            + (" | ⚠️ MARGIN CALL" if self.margin_called else "")
        )