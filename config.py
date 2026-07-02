"""
config.py — единый источник дефолтов конфигурации проекта (v3).

Проблема, которую решает этот файл: дефолты гиперпараметров были
разбросаны по training/train.py (argparse), demo/backtest.py (argparse),
demo/walk_forward.py (argparse), gui/app.py (tk.StringVar) и по
__init__() классов TradingEnv / DQNAgent / QNetwork. Сейчас значения
совпадают, но это исторический факт, а не гарантия — при следующей
правке одного из мест легко забыть остальные.

Здесь дефолты объявлены РОВНО ОДИН РАЗ, сгруппированы по смыслу:
    DataConfig     — что и как грузить (тикер, диапазон дат, кэш, бенчмарк)
    EnvConfig      — параметры симуляции рынка (TradingEnv)
    AgentConfig    — параметры RL-агента и сети (DQNAgent / QNetwork)
    TrainConfig    — параметры цикла обучения (эпизоды, сиды, пути сохранения)
    EnsembleConfig — параметры сборки ансамбля сидов (agent/ensemble.py)
    RunConfig      — обёртка над всеми пятью + сериализация в JSON

История изменений:
v2:
  - Добавлена секция EnsembleConfig (см. предыдущую версию в истории).

v3:
  - EnvConfig дополнен параметрами шортов и margin call, добавленными в
    env/trading_env.py (TradingEnv v4):
        max_short_frac      : максимальная доля net_worth в шорте.
                               0.0 (дефолт) = шорты выключены, поведение
                               TradingEnv идентично версии до v4.
        max_long_frac       : максимальная доля net_worth в лонге
                               (дефолт 1.0, как и раньше).
        n_levels             : количество уровней позиции между
                               -max_short_frac и max_long_frac
                               (дефолт 5, как и раньше — даёт классические
                               (0.0, 0.25, 0.50, 0.75, 1.0) при
                               max_short_frac=0.0).
        margin_call_frac    : порог net_worth (доля от initial_balance),
                               ниже которого позиция принудительно
                               закрывается (дефолт 0.1 = 10%).
        margin_call_penalty : штраф в reward при срабатывании margin call
                               (дефолт 1.0).
    При дефолтных значениях to_env_kwargs() передаёт в TradingEnv ровно
    те же параметры, что и раньше, плюс новые (тоже с дефолтами,
    воспроизводящими старое поведение) — обратная совместимость
    сохранена для всех вызывающих train.py/backtest.py/walk_forward.py/GUI.

Использование в CLI-скриптах (train.py / backtest.py / walk_forward.py):
    from config import RunConfig, add_dataclass_arguments, run_config_from_args

    parser = argparse.ArgumentParser(...)
    add_dataclass_arguments(parser, RunConfig)
    args = parser.parse_args()
    run_config = run_config_from_args(args, RunConfig)

    train_env = TradingEnv(train_feat, train_prices, **run_config.env.to_env_kwargs())
    agent = DQNAgent(state_dim=..., n_actions=..., seed=seed, **run_config.agent.to_agent_kwargs())

    if run_config.ensemble.build_ensemble:
        ...

Использование в GUI (gui/app.py):
    вместо ручных tk.StringVar(value="AAPL") и т.п. — брать значения из
    RunConfig() как единственного источника дефолтов для полей формы,
    включая чекбоксы "Строить ансамбль сидов" (run_config.ensemble.build_ensemble)
    и "Сохранять веса всех сидов" (run_config.ensemble.save_all_seeds), а
    также новое поле "Доля шорта" (run_config.env.max_short_frac).

Использование при сохранении модели:
    best_agent.online_net.save(model_path, extra_meta=run_config.to_dict())
    — это заменяет вручную собираемый extra_meta-словарь в train.py/GUI
    и гарантирует, что в .meta.json попадает ВСЁ, что реально влияло на
    обучение, а не только те поля, которые кто-то не забыл туда вписать.

Известный неполный стык (не исправляется в этом файле, чтобы не смешивать
рефакторинг конфигурации с изменением поведения loader'а):
    DataConfig.cache_max_age_days существует и соответствует параметру
    download_prices(), но load_dataset() сейчас его не пробрасывает —
    при интеграции конфига в data/loader.py стоит либо добавить этот
    параметр в load_dataset()/load_dataset_with_context(), либо явно
    задокументировать, что для CLI/GUI используется только дефолт (1 день).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field, fields, asdict, MISSING
from typing import Optional, Any, Type, get_type_hints

try:
    # Python 3.10+: типы вида "int | None" через UnionType.
    from types import UnionType  # type: ignore
except ImportError:  # pragma: no cover
    UnionType = None  # type: ignore

import typing


# ----------------------------------------------------------------------------
# Секции конфигурации
# ----------------------------------------------------------------------------

@dataclass
class DataConfig:
    """Что и как грузить: тикер, диапазон дат, train/test split, кэш."""

    ticker: str = "AAPL"
    start: str = "2015-01-01"
    end: Optional[str] = None
    test_ratio: float = 0.2
    use_cache: bool = True
    cache_max_age_days: float = 1.0
    benchmark: str = "SPY"

    def to_dataset_kwargs(self) -> dict:
        """Совпадает с сигнатурой data.loader.load_dataset()."""
        return {
            "start": self.start,
            "end": self.end,
            "test_ratio": self.test_ratio,
            "use_cache": self.use_cache,
        }


@dataclass
class EnvConfig:
    """
    Параметры симуляции рынка — соответствуют env.trading_env.TradingEnv.

    max_short_frac/max_long_frac/n_levels определяют набор допустимых
    уровней позиции: position_levels = linspace(-max_short_frac,
    max_long_frac, n_levels). При дефолтных значениях (max_short_frac=0.0,
    max_long_frac=1.0, n_levels=5) это даёт классические
    (0.0, 0.25, 0.50, 0.75, 1.0) — шорты выключены, поведение полностью
    совпадает с версией TradingEnv до добавления шортов.

    margin_call_frac/margin_call_penalty — защитный пол против
    неограниченного риска шорта (см. TradingEnv._check_margin_call()).
    В лонг-онли конфигурации margin call почти никогда не сработает при
    разумных ценах, но параметр всё равно валиден и применяется
    одинаково в обоих режимах.
    """

    window_size: int = 10
    initial_balance: float = 10_000.0
    transaction_cost: float = 0.001
    overtrading_penalty: float = 0.0005
    sharpe_window: int = 20
    slippage_base: float = 0.0005
    slippage_vol_mult: float = 2.0
    volatility_col_idx: Optional[int] = None

    # reward_weights в TradingEnv — это dict {"step", "sharpe", "terminal"};
    # здесь разложен на три плоских поля, чтобы argparse/GUI могли задавать
    # их отдельными флагами/полями формы, а не JSON-строкой.
    reward_weight_step: float = 1.0
    reward_weight_sharpe: float = 0.3
    reward_weight_terminal: float = 1.0

    # --- шорты и margin call (TradingEnv v4) ---
    max_short_frac: float = 0.0
    max_long_frac: float = 1.0
    n_levels: int = 5
    margin_call_frac: float = 0.1
    margin_call_penalty: float = 1.0

    def to_env_kwargs(self) -> dict:
        """Совпадает с сигнатурой TradingEnv.__init__ (без features/prices)."""
        return {
            "window_size": self.window_size,
            "initial_balance": self.initial_balance,
            "transaction_cost": self.transaction_cost,
            "overtrading_penalty": self.overtrading_penalty,
            "sharpe_window": self.sharpe_window,
            "reward_weights": {
                "step": self.reward_weight_step,
                "sharpe": self.reward_weight_sharpe,
                "terminal": self.reward_weight_terminal,
            },
            "slippage_base": self.slippage_base,
            "slippage_vol_mult": self.slippage_vol_mult,
            "volatility_col_idx": self.volatility_col_idx,
            "max_short_frac": self.max_short_frac,
            "max_long_frac": self.max_long_frac,
            "n_levels": self.n_levels,
            "margin_call_frac": self.margin_call_frac,
            "margin_call_penalty": self.margin_call_penalty,
        }


@dataclass
class AgentConfig:
    """Параметры DQNAgent / QNetwork. seed сюда намеренно не входит —
    он приходит извне на каждой итерации мультисид-обучения
    (training/train.py --n-seeds, gui/app.py, walk_forward.py)."""

    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    buffer_capacity: int = 50_000
    batch_size: int = 64
    target_update_every: int = 200
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_frames: int = 100_000
    grad_clip_norm: float = 5.0
    use_soft_update: bool = False
    soft_tau: float = 0.005
    exploration_mode: str = "epsilon_greedy"  # "epsilon_greedy" | "softmax"
    softmax_temperature: float = 1.0

    def to_agent_kwargs(self) -> dict:
        """Совпадает с сигнатурой DQNAgent.__init__ (без state_dim/n_actions/seed)."""
        return asdict(self)


@dataclass
class TrainConfig:
    """Параметры цикла обучения: сколько эпизодов/сидов и куда сохранять."""

    episodes: int = 50
    n_seeds: int = 1
    base_seed: int = 42
    save_path: str = "models/dqn_agent.npz"
    log_path: str = "training/training_log.csv"
    plot_path: str = "training/training_progress.png"


@dataclass
class EnsembleConfig:
    """
    Параметры сборки ансамбля сидов (agent/ensemble.py::EnsembleQNetwork).

    save_all_seeds : bool
        Сохранять на диск веса КАЖДОГО обученного сида отдельным файлом
        (training.train.seed_model_path), а не только "лучшего" по
        net_worth. Без этого ансамбль собрать невозможно.
    build_ensemble : bool
        Собирать EnsembleQNetwork по всем сохранённым сидам и сохранять
        манифест (--ensemble-manifest-path) после обучения. Требует
        save_all_seeds=True (проверяется в __post_init__).
    ensemble_weighting : str
        Схема весов усреднения Q-значений: "net_worth" — пропорционально
        финальному net_worth сида на train-данных (по умолчанию,
        совпадает с прежним критерием выбора "лучшего" сида, только
        применённым как мягкий вес, а не жёсткий отбор), "uniform" — все
        сиды поровну.
    ensemble_manifest_path : Optional[str]
        Явный путь для манифеста ансамбля. Если не задан (None),
        вызывающий код (train.py/GUI) строит его по умолчанию как
        '<save_path без .npz>_ensemble.json'.
    """

    save_all_seeds: bool = True
    build_ensemble: bool = True
    ensemble_weighting: str = "net_worth"  # "net_worth" | "uniform"
    ensemble_manifest_path: Optional[str] = None

    _VALID_WEIGHTINGS = ("uniform", "net_worth")

    def __post_init__(self):
        if self.ensemble_weighting not in self._VALID_WEIGHTINGS:
            raise ValueError(
                f"ensemble_weighting должен быть одним из {self._VALID_WEIGHTINGS}, "
                f"получено: '{self.ensemble_weighting}'"
            )
        if self.build_ensemble and not self.save_all_seeds:
            raise ValueError(
                "build_ensemble=True требует save_all_seeds=True — "
                "ансамбль нельзя собрать, если веса отдельных сидов не "
                "сохраняются на диск."
            )


@dataclass
class RunConfig:
    """Полная конфигурация одного прогона (обучение и/или бэктест)."""

    data: DataConfig = field(default_factory=DataConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)

    # ------------------------------------------------------------------
    # Сериализация
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return cls(
            data=DataConfig(**d.get("data", {})),
            env=EnvConfig(**d.get("env", {})),
            agent=AgentConfig(**d.get("agent", {})),
            train=TrainConfig(**d.get("train", {})),
            ensemble=EnsembleConfig(**d.get("ensemble", {})),
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "RunConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ----------------------------------------------------------------------------
# Генерация argparse-флагов прямо из полей dataclass'ов.
#
# Позволяет каждому CLI-скрипту (train.py / backtest.py / walk_forward.py)
# получить флаги вида --window-size / --test-ratio / --n-seeds напрямую из
# RunConfig, без ручного дублирования parser.add_argument(...) для каждого
# параметра. Скрипт может добрать свои специфичные флаги (--model,
# --n-folds, --results-path и т.п.) обычным add_argument() поверх.
# ----------------------------------------------------------------------------

def _resolve_optional(tp) -> tuple[Any, bool]:
    """Возвращает (базовый_тип, is_optional) для аннотаций вида Optional[X]."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or (UnionType is not None and isinstance(tp, UnionType)):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return tp, False


def _iter_leaf_fields(dc_type: Type, prefix: str = ""):
    """Рекурсивно обходит поля dataclass'а (включая вложенные dataclass'ы
    типа RunConfig.data/env/agent/train/ensemble) и возвращает плоский
    список (dotted_name, cli_flag, field_type, default, is_optional)."""
    hints = get_type_hints(dc_type)
    for f in fields(dc_type):
        if f.name.startswith("_"):
            # Служебные атрибуты вроде EnsembleConfig._VALID_WEIGHTINGS не
            # являются настоящими dataclass-полями (у них нет аннотации,
            # поэтому dataclass их и не подхватывает как field) — но на
            # случай будущих приватных полей явно пропускаем на всякий
            # случай.
            continue
        tp = hints[f.name]
        base_tp, is_optional = _resolve_optional(tp)
        dotted = f"{prefix}{f.name}" if not prefix else f"{prefix}.{f.name}"

        if is_dataclass_type(base_tp):
            yield from _iter_leaf_fields(base_tp, prefix=dotted)
            continue

        if f.default is not MISSING:
            default = f.default
        elif f.default_factory is not MISSING:  # type: ignore[misc]
            default = f.default_factory()  # type: ignore[misc]
        else:
            default = None

        # Плоское имя флага: последняя часть dotted-пути с подчёркиваниями
        # заменяется на дефисы, как в существующих скриптах
        # (window_size -> --window-size).
        leaf_name = f.name.replace("_", "-")
        yield dotted, f"--{leaf_name}", base_tp, default, is_optional


def is_dataclass_type(tp) -> bool:
    return hasattr(tp, "__dataclass_fields__")


def add_dataclass_arguments(parser: argparse.ArgumentParser, dc_type: Type) -> None:
    """Добавляет в parser по одному флагу на каждое "листовое" поле
    dataclass'а (рекурсивно спускаясь во вложенные dataclass'ы).
    Булевы поля становятся флагами --no-<name> для отключения."""
    seen_flags = set()
    for dotted, flag, tp, default, is_optional in _iter_leaf_fields(dc_type):
        if flag in seen_flags:
            # Разные секции могут случайно называть поле одинаково —
            # в текущем наборе полей такого нет, но защититься дешевле,
            # чем потом ловить непонятный argparse-конфликт.
            raise ValueError(
                f"Конфликт имён флагов: '{flag}' уже добавлен другим полем "
                f"конфигурации. Переименуйте одно из полей."
            )
        seen_flags.add(flag)

        if tp is bool:
            group = parser.add_mutually_exclusive_group()
            group.add_argument(flag, dest=dotted, action="store_true", default=None)
            group.add_argument(
                flag.replace("--", "--no-"), dest=dotted, action="store_false", default=None
            )
            parser.set_defaults(**{dotted: default})
        else:
            arg_type = tp if tp in (str, int, float) else str
            parser.add_argument(flag, dest=dotted, type=arg_type, default=default)


def run_config_from_args(args: argparse.Namespace, dc_type: Type = RunConfig):
    """Собирает dataclass (обычно RunConfig) из argparse.Namespace,
    заполненного через add_dataclass_arguments(). Понимает dotted dest
    вида 'env.window_size', проставленный add_dataclass_arguments()."""
    values: dict = {}
    for dotted, _flag, _tp, _default, _opt in _iter_leaf_fields(dc_type):
        if not hasattr(args, dotted):
            continue
        value = getattr(args, dotted)
        _set_nested(values, dotted.split("."), value)
    return _build_from_nested(dc_type, values)


def _set_nested(d: dict, path: list, value: Any) -> None:
    cur = d
    for key in path[:-1]:
        cur = cur.setdefault(key, {})
    cur[path[-1]] = value


def _build_from_nested(dc_type: Type, values: dict):
    hints = get_type_hints(dc_type)
    kwargs = {}
    for f in fields(dc_type):
        if f.name.startswith("_"):
            continue
        tp = hints[f.name]
        base_tp, _ = _resolve_optional(tp)
        if is_dataclass_type(base_tp):
            kwargs[f.name] = _build_from_nested(base_tp, values.get(f.name, {}))
        elif f.name in values:
            kwargs[f.name] = values[f.name]
    return dc_type(**kwargs)


# ----------------------------------------------------------------------------
# Быстрая самопроверка при прямом запуске: печатает дефолтный RunConfig
# и список сгенерированных CLI-флагов — удобно при интеграции в новый
# скрипт, чтобы сразу увидеть, какие флаги появятся.
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    default_config = RunConfig()
    print("=== Дефолтный RunConfig ===")
    print(json.dumps(default_config.to_dict(), indent=2, ensure_ascii=False))

    print("\n=== CLI-флаги, которые сгенерирует add_dataclass_arguments(RunConfig) ===")
    parser = argparse.ArgumentParser()
    add_dataclass_arguments(parser, RunConfig)
    parser.print_help(sys.stdout)