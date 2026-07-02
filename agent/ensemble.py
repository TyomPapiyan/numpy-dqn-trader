"""
ensemble.py — ансамбль из нескольких обученных QNetwork (по одной на сид)
для финального инференса (v1).

Проблема, которую решает этот файл:
    training/train.py и gui/app.py обучают несколько сидов, но сейчас на
    диск/в инференс уходит только "лучший" по net_worth на train-данных.
    Это (а) выбрасывает информацию, которую дали остальные сиды, и
    (б) выбор "лучшего" сделан по train-метрике, что не гарантирует
    лучшее обобщение на test/боевых данных. Усреднение Q-значений по
    нескольким независимо обученным сидам — стандартный способ снизить
    дисперсию политики DQN, не трогая саму архитектуру сети.

Что делает EnsembleQNetwork:
    Держит список уже обученных QNetwork (загруженных с диска или
    переданных из памяти) и на forward() усредняет их Q-значения
    (равномерно или взвешенно), а не голосует по действиям — усреднение
    именно Q, а не argmax-действий, сохраняет относительную "уверенность"
    между действиями и совместимо с Double DQN-таргетами, на которых
    обучались исходные сети.

Совместимость по интерфейсу:
    EnsembleQNetwork.forward(x) имеет ту же сигнатуру и форму выхода
    (batch, n_actions), что и QNetwork.forward(x). Это значит, что его
    можно передавать напрямую туда, где сейчас ожидается QNetwork —
    например demo.backtest.run_backtest(env, net) — без изменения
    остального кода бэктеста.

Что этот файл НЕ делает (сознательно, отдельные шаги):
    - не меняет training/train.py и gui/app.py, чтобы сохранять веса
      всех сидов на диск (сейчас пишется только лучший) — это следующий
      шаг интеграции;
    - не добавляет CLI/GUI-переключатель "бэктест по ансамблю" —
      тоже отдельный шаг в demo/backtest.py и gui/app.py.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np

from agent.network import QNetwork


class EnsembleCompatibilityError(ValueError):
    """Кидается, когда переданные/загруженные сети нельзя честно усреднять
    (разная размерность входа/выхода, несовместимая архитектура)."""


@dataclass
class EnsembleMember:
    """Одна сеть в ансамбле + её вес усреднения и (опционально) метаданные
    обучения (тикер, seed, эпизоды и т.п.) — для логирования."""

    net: QNetwork
    weight: float
    source_path: Optional[str] = None
    meta: Optional[dict] = None

    @property
    def seed(self):
        if self.meta is not None:
            return self.meta.get("seed")
        return None


class EnsembleQNetwork:
    """
    Ансамбль QNetwork с усреднением Q-значений на инференсе.

    Параметры
    ---------
    members : list[EnsembleMember]
        Уже готовые члены ансамбля (сеть + вес + опциональные метаданные).
        Обычно не создаётся руками — см. classmethod'ы `from_networks` и
        `from_paths` ниже.

    Веса усреднения нормируются к сумме 1.0 при построении, так что и
    равномерный список [1, 1, 1], и произвольные "оценочные" веса (например
    net_worth каждого сида на train-данных) дают корректное взвешенное
    среднее.
    """

    def __init__(self, members: List[EnsembleMember]):
        if not members:
            raise ValueError("Ансамбль не может быть пустым — нужен хотя бы один член.")

        self._check_compatibility(members)

        weights = np.array([m.weight for m in members], dtype=np.float64)
        if np.any(weights < 0):
            raise ValueError("Веса членов ансамбля не могут быть отрицательными.")
        total = weights.sum()
        if total <= 1e-12:
            # Все веса нулевые (например передали net_worth<=0 у всех
            # сидов) — откатываемся на равномерное усреднение, чтобы не
            # делить на ноль и не терять сети молча.
            weights = np.ones_like(weights) / len(weights)
        else:
            weights = weights / total

        self.members = members
        self.weights = weights.astype(np.float32)

        first_net = members[0].net
        self.output_dim = first_net.output_dim
        self.input_dim = int(first_net.W1.shape[0])

    # ------------------------------------------------------------------
    # Построение ансамбля
    # ------------------------------------------------------------------

    @classmethod
    def from_networks(
        cls,
        nets: Sequence[QNetwork],
        weights: Optional[Sequence[float]] = None,
        metas: Optional[Sequence[Optional[dict]]] = None,
    ) -> "EnsembleQNetwork":
        """Строит ансамбль из уже загруженных/обученных в памяти сетей —
        например agents_by_seed.values() в gui/app.py или список
        (agent, net_worth) в training/train.py, без записи на диск."""
        nets = list(nets)
        if weights is None:
            weights = [1.0] * len(nets)
        if metas is None:
            metas = [None] * len(nets)
        if not (len(nets) == len(weights) == len(metas)):
            raise ValueError("nets, weights и metas должны быть одной длины.")

        members = [
            EnsembleMember(net=net, weight=float(w), meta=meta)
            for net, w, meta in zip(nets, weights, metas)
        ]
        return cls(members)

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[str],
        weights: Optional[Sequence[float]] = None,
        strict: bool = True,
    ) -> "EnsembleQNetwork":
        """
        Строит ансамбль, загружая по одному QNetwork с диска на каждый путь
        в `paths` (файлы .npz, сохранённые QNetwork.save() — рядом должен
        лежать <path>.meta.json, как это уже делает save()).

        weights=None означает равномерное усреднение. Если хочется
        взвешивать по качеству сида (например по final net_worth на
        train-данных из training_log.csv), передайте соответствующий
        список весов той же длины, что и paths.

        strict=True: несовместимая по архитектуре модель (другой
        input_dim/output_dim/architecture_version) кидает
        EnsembleCompatibilityError с понятным сообщением, а не тихо
        портит усреднение. strict=False пробрасывается в QNetwork.load()
        как есть — на свой риск.
        """
        if len(paths) == 0:
            raise ValueError("Список путей к моделям пуст — нечего усреднять.")
        if weights is not None and len(weights) != len(paths):
            raise ValueError("weights должен быть той же длины, что и paths.")

        members = []
        for i, path in enumerate(paths):
            net, meta = _load_network_with_meta(path, strict=strict)
            w = float(weights[i]) if weights is not None else 1.0
            members.append(EnsembleMember(net=net, weight=w, source_path=path, meta=meta))

        return cls(members)

    @classmethod
    def from_glob(
        cls,
        pattern: str,
        weights: Optional[Sequence[float]] = None,
        strict: bool = True,
    ) -> "EnsembleQNetwork":
        """Удобный вариант from_paths() для типового случая, когда веса
        сидов сохранены по маске вида 'models/dqn_agent_seed*.npz'."""
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise ValueError(f"По маске '{pattern}' не найдено ни одного файла модели.")
        return cls.from_paths(paths, weights=weights, strict=strict)

    # ------------------------------------------------------------------
    # Инференс
    # ------------------------------------------------------------------

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x : (batch, input_dim)
        returns усреднённые Q-значения : (batch, output_dim)

        Совместимо по форме с QNetwork.forward(), так что ансамбль можно
        передавать туда же, где сейчас используется одиночная сеть
        (например demo.backtest.run_backtest(env, ensemble)).
        """
        # (n_members, batch, output_dim)
        q_stack = np.stack([m.net.forward(x) for m in self.members], axis=0)
        weights = self.weights.reshape(-1, 1, 1)
        q_avg = (q_stack * weights).sum(axis=0)
        return q_avg.astype(np.float32)

    def q_disagreement(self, x: np.ndarray) -> np.ndarray:
        """
        Побочная, но полезная метрика: std Q-значений между членами
        ансамбля для каждого действия (batch, output_dim). Большой разброс
        по действию = сиды не сошлись во мнении — можно использовать как
        грубую меру эпистемической неуверенности, например для
        доп.логирования в бэктесте (не влияет на forward()).
        """
        q_stack = np.stack([m.net.forward(x) for m in self.members], axis=0)
        return q_stack.std(axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Служебное
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.members)

    def get_info(self) -> List[dict]:
        """Сводка по членам ансамбля для логирования (seed, путь, вес)."""
        return [
            {
                "index": i,
                "seed": m.seed,
                "weight": float(self.weights[i]),
                "source_path": m.source_path,
            }
            for i, m in enumerate(self.members)
        ]

    def save_manifest(self, path: str) -> None:
        """
        Сохраняет манифест ансамбля (JSON): пути к .npz-файлам членов и их
        веса усреднения. Не хранит сами веса сетей повторно — предполагает,
        что каждый member.source_path уже указывает на существующий
        QNetwork.save()-файл на диске. Требует, чтобы все члены были
        загружены с диска (через from_paths/from_glob), а не собраны из
        сетей в памяти.
        """
        for m in self.members:
            if m.source_path is None:
                raise ValueError(
                    "save_manifest() требует, чтобы у каждого члена ансамбля был "
                    "source_path (т.е. ансамбль собран через from_paths()/from_glob(), "
                    "а не from_networks() из объектов в памяти)."
                )
        manifest = {
            "members": [
                {"path": m.source_path, "weight": float(w)}
                for m, w in zip(self.members, self.weights)
            ]
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_manifest(cls, path: str, strict: bool = True) -> "EnsembleQNetwork":
        """Восстанавливает ансамбль из манифеста, сохранённого save_manifest()."""
        with open(path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        members_spec = manifest.get("members", [])
        if not members_spec:
            raise ValueError(f"Манифест '{path}' не содержит ни одного члена ансамбля.")
        paths = [m["path"] for m in members_spec]
        weights = [m["weight"] for m in members_spec]
        return cls.from_paths(paths, weights=weights, strict=strict)

    # ------------------------------------------------------------------
    # Проверка совместимости
    # ------------------------------------------------------------------

    @staticmethod
    def _check_compatibility(members: List[EnsembleMember]) -> None:
        """Все сети ансамбля должны иметь одинаковый input_dim и
        output_dim — иначе усреднение Q-значений математически бессмысленно
        (разное число/смысл действий или несовместимый вход env). Кидает
        EnsembleCompatibilityError с понятным сообщением вместо того, чтобы
        упасть на непонятном broadcast-ошибке numpy внутри forward()."""
        first = members[0].net
        first_input_dim = int(first.W1.shape[0])
        first_output_dim = first.output_dim

        problems = []
        for i, m in enumerate(members[1:], start=1):
            net = m.net
            input_dim = int(net.W1.shape[0])
            if input_dim != first_input_dim:
                problems.append(
                    f"член #{i} ({m.source_path or 'in-memory'}): input_dim={input_dim} "
                    f"!= input_dim первого члена ({first_input_dim}) — вероятно, разный "
                    f"window_size или набор признаков при обучении"
                )
            if net.output_dim != first_output_dim:
                problems.append(
                    f"член #{i} ({m.source_path or 'in-memory'}): output_dim={net.output_dim} "
                    f"!= output_dim первого члена ({first_output_dim}) — вероятно, разное "
                    f"число действий (POSITION_LEVELS) при обучении"
                )

        if problems:
            raise EnsembleCompatibilityError(
                "Члены ансамбля несовместимы по архитектуре, усреднять Q-значения "
                "нельзя:\n  - " + "\n  - ".join(problems) +
                "\nПереобучите несовместимые сиды с одинаковыми window_size/признаками/"
                "числом действий, либо исключите их из ансамбля."
            )


# ----------------------------------------------------------------------------
# Вспомогательная загрузка QNetwork с диска вместе с метаданными
# ----------------------------------------------------------------------------

def _load_network_with_meta(path: str, strict: bool = True):
    """
    Загружает QNetwork из <path>.npz, используя рядом лежащий
    <path>.meta.json (сохранённый QNetwork.save()) для того, чтобы
    правильно сконструировать сеть перед load() — input_dim/output_dim
    должны совпасть с тем, что реально записано в .npz, иначе
    QNetwork.load() сама кинет понятную ошибку несовместимости.

    Без .meta.json конструирование "вслепую" невозможно (input_dim/
    output_dim неизвестны заранее), поэтому в этом случае требуем
    strict=False явно и кидаем понятную ошибку, а не гадаем размеры.
    """
    meta_path = QNetwork._meta_path(path)
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        input_dim = meta["input_dim"]
        output_dim = meta["output_dim"]
        hidden_dims = tuple(meta.get("hidden_dims", (128, 64)))
    elif not strict:
        raise EnsembleCompatibilityError(
            f"Не могу собрать ансамбль: у модели '{path}' нет файла метаданных "
            f"'{meta_path}', поэтому неизвестны input_dim/output_dim для "
            f"конструирования сети. Загрузите модели, сохранённые актуальной "
            f"версией QNetwork.save() (с .meta.json)."
        )
    else:
        raise EnsembleCompatibilityError(
            f"Не могу собрать ансамбль: у модели '{path}' нет файла метаданных "
            f"'{meta_path}'. Модель, вероятно, сохранена старой версией кода. "
            f"Переобучите сид или пересохраните веса, либо вызовите с strict=False, "
            f"если готовы явно рискнуть (сейчас всё равно не хватает input_dim/"
            f"output_dim, так что это исключение поднимается в любом случае)."
        )

    net = QNetwork(input_dim=input_dim, hidden_dims=hidden_dims, output_dim=output_dim)
    net.load(path, strict=strict)
    return net, meta


__all__ = [
    "EnsembleQNetwork",
    "EnsembleMember",
    "EnsembleCompatibilityError",
]