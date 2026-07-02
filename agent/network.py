"""
network.py — полносвязная нейросеть на чистом Numpy (v3, Dueling + метаданные).

История изменений:
v2:
  - Dueling-архитектура: state -> Dense -> ReLU -> Dense -> ReLU ->
    (V-голова, A-голова) -> Q(s,a) = V(s) + A(s,a) - mean_a' A(s,a').
    Помогает в средах вроде трейдинга, где для многих состояний разные
    действия имеют похожую ценность.
  - Grad clipping по глобальной L2-норме — защита от взрывов градиента
    на шумных финансовых данных.

v3:
  - save()/load() теперь работают с метаданными: рядом с весами (.npz)
    сохраняется .meta.json с архитектурой сети и контекстом обучения.
    При загрузке несовместимая модель (другая архитектура, другой
    input_dim/output_dim) даёт понятную ошибку с инструкцией
    переобучить агента, а не невнятный KeyError при попытке
    распаковать .npz.
"""

import os
import json

import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(x.dtype)


class QNetwork:
    """
    Dueling MLP-сеть, предсказывающая Q-значения для каждого действия.

    Параметры
    ---------
    input_dim : int
        Размерность входного состояния.
    hidden_dims : tuple[int, int]
        Размеры двух общих (shared) скрытых слоёв.
    output_dim : int
        Количество действий.
    lr : float
        Скорость обучения для Adam.
    grad_clip_norm : float или None
        Максимальная глобальная L2-норма градиента (по всем параметрам
        сразу). Если норма больше — все градиенты масштабируются вниз
        пропорционально. None отключает клиппинг.
    """

    ARCHITECTURE_VERSION = "dueling_v1"  # меняйте при структурных изменениях сети

    def __init__(
        self,
        input_dim,
        hidden_dims=(128, 64),
        output_dim=3,
        lr=1e-3,
        seed=42,
        grad_clip_norm=5.0,
    ):
        rng = np.random.default_rng(seed)
        h1, h2 = hidden_dims

        # --- общие (shared) слои ---
        self.W1 = rng.normal(0, np.sqrt(2.0 / input_dim), size=(input_dim, h1)).astype(np.float32)
        self.b1 = np.zeros(h1, dtype=np.float32)

        self.W2 = rng.normal(0, np.sqrt(2.0 / h1), size=(h1, h2)).astype(np.float32)
        self.b2 = np.zeros(h2, dtype=np.float32)

        # --- dueling-головы ---
        self.Wv = rng.normal(0, np.sqrt(2.0 / h2), size=(h2, 1)).astype(np.float32)
        self.bv = np.zeros(1, dtype=np.float32)

        self.Wa = rng.normal(0, np.sqrt(2.0 / h2), size=(h2, output_dim)).astype(np.float32)
        self.ba = np.zeros(output_dim, dtype=np.float32)

        self.lr = lr
        self.grad_clip_norm = grad_clip_norm
        self.output_dim = output_dim

        # Adam: моменты для каждого параметра
        self.params = ["W1", "b1", "W2", "b2", "Wv", "bv", "Wa", "ba"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.beta1, self.beta2, self.eps = 0.9, 0.999, 1e-8
        self.t = 0

        self._cache = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x : (batch, input_dim)
        returns Q-values : (batch, output_dim)
        """
        z1 = x @ self.W1 + self.b1
        a1 = relu(z1)

        z2 = a1 @ self.W2 + self.b2
        a2 = relu(z2)

        V = a2 @ self.Wv + self.bv          # (batch, 1)
        A = a2 @ self.Wa + self.ba          # (batch, output_dim)
        A_mean = A.mean(axis=1, keepdims=True)

        Q = V + (A - A_mean)

        self._cache = {
            "x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2,
            "V": V, "A": A,
        }
        return Q

    def backward(self, grad_output: np.ndarray):
        """
        grad_output : (batch, output_dim) — градиент функции потерь по Q.
        Считает градиенты по всем весам (включая dueling-разложение)
        и применяет шаг Adam с клиппингом по глобальной норме.
        """
        cache = self._cache
        x, z1, a1, z2, a2 = cache["x"], cache["z1"], cache["a1"], cache["z2"], cache["a2"]
        batch_size = x.shape[0]

        # --- градиент через дуэльное разложение Q = V + (A - mean(A)) ---
        dV = grad_output.sum(axis=1, keepdims=True)
        dA = grad_output - grad_output.mean(axis=1, keepdims=True)

        # --- голова Advantage ---
        dWa = a2.T @ dA / batch_size
        dba = dA.mean(axis=0)
        da2_from_A = dA @ self.Wa.T

        # --- голова Value ---
        dWv = a2.T @ dV / batch_size
        dbv = dV.mean(axis=0)
        da2_from_V = dV @ self.Wv.T

        da2 = da2_from_A + da2_from_V

        # --- общий слой 2 ---
        dz2 = da2 * relu_grad(z2)
        dW2 = a1.T @ dz2 / batch_size
        db2 = dz2.mean(axis=0)
        da1 = dz2 @ self.W2.T

        # --- общий слой 1 ---
        dz1 = da1 * relu_grad(z1)
        dW1 = x.T @ dz1 / batch_size
        db1 = dz1.mean(axis=0)

        grads = {
            "W1": dW1, "b1": db1,
            "W2": dW2, "b2": db2,
            "Wv": dWv, "bv": dbv,
            "Wa": dWa, "ba": dba,
        }

        if self.grad_clip_norm is not None:
            grads = self._clip_grad_norm(grads, self.grad_clip_norm)

        self._adam_step(grads)

    @staticmethod
    def _clip_grad_norm(grads: dict, max_norm: float) -> dict:
        """Клиппинг по ГЛОБАЛЬНОЙ норме (как torch.nn.utils.clip_grad_norm_):
        считаем L2-норму по всем параметрам сразу и, если она превышает
        max_norm, масштабируем все градиенты одним общим коэффициентом —
        это сохраняет направление суммарного градиента."""
        total_sq = 0.0
        for g in grads.values():
            total_sq += float(np.sum(g.astype(np.float64) ** 2))
        total_norm = np.sqrt(total_sq)

        if total_norm > max_norm and total_norm > 1e-8:
            scale = max_norm / total_norm
            grads = {k: g * scale for k, g in grads.items()}
        return grads

    def _adam_step(self, grads):
        self.t += 1
        for p in self.params:
            g = grads[p]
            self.m[p] = self.beta1 * self.m[p] + (1 - self.beta1) * g
            self.v[p] = self.beta2 * self.v[p] + (1 - self.beta2) * (g ** 2)

            m_hat = self.m[p] / (1 - self.beta1 ** self.t)
            v_hat = self.v[p] / (1 - self.beta2 ** self.t)

            update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            setattr(self, p, getattr(self, p) - update)

    def copy_weights_from(self, other: "QNetwork"):
        """Используется для target-сети в DQN (жёсткое обновление)."""
        for p in self.params:
            setattr(self, p, getattr(other, p).copy())

    def soft_update_from(self, other: "QNetwork", tau: float = 0.005):
        """Мягкое (Polyak) обновление target-сети: θ_target = τθ_online + (1-τ)θ_target.
        Альтернатива жёсткому копированию каждые N шагов — даёт более
        плавные таргеты и часто стабилизирует обучение."""
        for p in self.params:
            new_val = tau * getattr(other, p) + (1 - tau) * getattr(self, p)
            setattr(self, p, new_val.astype(np.float32))

    # ------------------------------------------------------------------
    # Сохранение / загрузка с метаданными.
    #
    # save() пишет веса в <path>.npz и архитектуру/контекст обучения в
    # <path-без-.npz>.meta.json рядом. load() сначала сверяет метаданные
    # (если они есть) с текущей архитектурой сети и только потом
    # пытается присвоить веса — при несовместимости выдаётся понятная
    # ошибка с инструкцией переобучить агента, а не KeyError из недр
    # np.load().
    # ------------------------------------------------------------------

    def get_metadata(self, extra: dict = None) -> dict:
        meta = {
            "architecture_version": self.ARCHITECTURE_VERSION,
            "input_dim": int(self.W1.shape[0]),
            "hidden_dims": [int(self.W1.shape[1]), int(self.W2.shape[1])],
            "output_dim": int(self.output_dim),
            "params": list(self.params),
        }
        if extra:
            meta.update(extra)
        return meta

    def save(self, path: str, extra_meta: dict = None):
        """
        Сохраняет веса в <path>.npz и метаданные в <path>.meta.json рядом.
        extra_meta — произвольный словарь с контекстом обучения (тикер,
        даты, window_size и т.п.), полезный при отладке и для проверки
        совместимости при последующей загрузке.

        path может быть передан как с расширением .npz, так и без —
        np.savez сам допишет .npz, если его нет; .meta.json всегда
        кладётся рядом с тем же базовым именем.
        """
        np.savez(path, **{p: getattr(self, p) for p in self.params})

        meta_path = self._meta_path(path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.get_metadata(extra_meta), f, indent=2, ensure_ascii=False)

    def load(self, path: str, strict: bool = True):
        """
        Загружает веса из <path>.npz. Если рядом есть <path>.meta.json,
        проверяет совместимость архитектуры ДО присвоения весов.

        strict=True (по умолчанию): при несовпадении архитектуры или
        отсутствии .meta.json кидает понятную ошибку / печатает
        предупреждение, не позволяя получить загадочный KeyError.
        strict=False: пытается загрузить веса в любом случае (на свой
        риск — например, для ручной миграции).
        """
        npz_path = path if path.endswith(".npz") else path + ".npz"
        meta_path = self._meta_path(path)

        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            mismatches = []
            if meta.get("architecture_version") != self.ARCHITECTURE_VERSION:
                mismatches.append(
                    f"архитектура модели ({meta.get('architecture_version')}) "
                    f"не совпадает с текущей ({self.ARCHITECTURE_VERSION})"
                )
            if meta.get("input_dim") != self.W1.shape[0]:
                mismatches.append(
                    f"input_dim модели ({meta.get('input_dim')}) "
                    f"не совпадает с текущим ({self.W1.shape[0]}) — "
                    f"вероятно, изменился window_size или набор признаков"
                )
            if meta.get("output_dim") != self.output_dim:
                mismatches.append(
                    f"output_dim модели ({meta.get('output_dim')}) "
                    f"не совпадает с текущим ({self.output_dim}) — "
                    f"вероятно, изменилось число действий"
                )

            if mismatches and strict:
                raise ValueError(
                    f"Модель '{npz_path}' несовместима с текущей архитектурой сети:\n  - "
                    + "\n  - ".join(mismatches)
                    + "\nПереобучите агента: python -m training.train ..."
                )
            elif mismatches:
                print(f"⚠️  Несовпадения при загрузке '{npz_path}':")
                for m in mismatches:
                    print(f"   - {m}")
        elif strict:
            print(
                f"⚠️  Файл метаданных '{meta_path}' не найден — модель, возможно, "
                f"сохранена старой версией кода. Пытаюсь загрузить веса как есть."
            )

        data = np.load(npz_path)
        try:
            for p in self.params:
                setattr(self, p, data[p])
        except KeyError as e:
            raise ValueError(
                f"Не удалось загрузить веса из '{npz_path}': {e}. "
                f"Файл сохранён несовместимой версией архитектуры сети. "
                f"Переобучите агента: python -m training.train ..."
            ) from e

    @staticmethod
    def _meta_path(path: str) -> str:
        base = path[:-4] if path.endswith(".npz") else path
        return base + ".meta.json"