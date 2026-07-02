"""
qlearning.py — Double DQN с Dueling-сетью и Prioritized Experience Replay (v4).
Изменения относительно v3:
1-3. Double DQN + Dueling + PER, производные сиды, get_seed_info() —
     без изменений (см. v3 в истории).
4. Поддержка сборки ансамбля прямо из обученных в памяти агентов:
     - DQNAgent.get_ensemble_meta() — метаданные сети + подсиды агента,
       в том же формате, что кладётся в QNetwork.save()/.meta.json,
       чтобы у члена ансамбля, собранного из памяти (без сохранения на
       диск), тоже был доступен seed для логирования (EnsembleMember.seed).
     - DQNAgent.build_ensemble(agents, weights=None) — удобный шорткат
       поверх EnsembleQNetwork.from_networks(), чтобы не тащить импорт
       agent.ensemble и не собирать nets/metas вручную в вызывающем коде
       (training/train.py, gui/app.py) при мультисид-обучении.
   Импорт agent.ensemble сделан внутри метода (а не на уровне модуля),
   чтобы не создавать обязательную зависимость qlearning.py -> ensemble.py
   для кода, который ансамблем не пользуется (например тестов на PER-буфер).
"""
import numpy as np
from agent.network import QNetwork


class PrioritizedReplayBuffer:
    """
    Proportional Prioritized Experience Replay.

    Приоритет перехода p_i = (|TD-error_i| + eps)^alpha.
    Вероятность сэмплирования P(i) = p_i / sum(p).
    Importance-sampling вес w_i = (N * P(i))^(-beta), нормированный
    на максимум в батче (чтобы не раздувать lr).

    Реализация без sum-tree (для простоты): хранит приоритеты в обычном
    numpy-массиве и сэмплирует через np.random.choice с весами. Это
    O(buffer_size) на сэмпл вместо O(log n) у sum-tree — для буферов
    порядка десятков тысяч переходов вполне приемлемо.
    """

    def __init__(
        self,
        capacity: int = 50_000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100_000,
        eps: float = 1e-3,
        seed: int = 42,
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.eps = eps

        self.states = [None] * capacity
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = [None] * capacity
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.priorities = np.zeros(capacity, dtype=np.float64)

        self.pos = 0
        self.size = 0
        self.frame = 0
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.max_priority = 1.0  # новые переходы получают максимальный приоритет

    def push(self, state, action, reward, next_state, done):
        idx = self.pos
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done
        # новый переход ещё ни разу не был использован для обучения —
        # даём ему максимальный известный приоритет, чтобы он точно
        # был сэмплирован хотя бы раз
        self.priorities[idx] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _beta(self) -> float:
        """Линейный отжиг beta от beta_start до 1.0 за beta_frames вызовов sample()."""
        frac = min(1.0, self.frame / self.beta_frames)
        return self.beta_start + frac * (1.0 - self.beta_start)

    def sample(self, batch_size: int):
        self.frame += 1
        prios = self.priorities[: self.size] ** self.alpha
        probs = prios / prios.sum()
        indices = self.rng.choice(self.size, size=batch_size, p=probs, replace=False)

        beta = self._beta()
        weights = (self.size * probs[indices]) ** (-beta)
        weights /= weights.max() + 1e-8  # нормировка для стабильности lr

        states = np.array([self.states[i] for i in indices], dtype=np.float32)
        actions = self.actions[indices]
        rewards = self.rewards[indices]
        next_states = np.array([self.next_states[i] for i in indices], dtype=np.float32)
        dones = self.dones[indices]

        return states, actions, rewards, next_states, dones, indices, weights.astype(np.float32)

    def update_priorities(self, indices, td_errors):
        new_priorities = np.abs(td_errors) + self.eps
        self.priorities[indices] = new_priorities
        self.max_priority = max(self.max_priority, new_priorities.max())

    def __len__(self):
        return self.size


class DQNAgent:
    """
    Double DQN + Dueling-сеть + Prioritized Experience Replay.

    Выбирает действия по epsilon-greedy (или softmax) политике,
    обучается на приоритизированных батчах из PrioritizedReplayBuffer.

    Сиды и воспроизводимость
    -------------------------
    Параметр `seed` — это ЕДИНСТВЕННЫЙ внешний seed, который передаётся
    при создании агента (например, training/train.py --base-seed и
    demo/walk_forward.py --base-seed). Внутри он детерминированно
    разводится на три независимых подсида:
        seed     -> инициализация online_net
        seed + 1 -> инициализация target_net (сразу затирается
                     copy_weights_from(online_net), но детерминированный
                     подсид всё равно фиксируется для воспроизводимости)
        seed + 2 -> replay buffer (порядок сэмплирования, epsilon-greedy
                     шум выбора действий)
    Это гарантирует, что два агента с разными seed действительно дают
    разные, статистически независимые траектории обучения — что важно
    при мультисид-экспериментах (train.py --n-seeds, walk_forward.py
    --n-seeds), где по нескольким прогонам считается mean/std метрик, и
    при сборке ансамбля из этих же сидов (см. build_ensemble() ниже).
    """

    def __init__(
        self,
        state_dim,
        n_actions=3,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        buffer_capacity=50_000,
        batch_size=64,
        target_update_every=200,
        per_alpha=0.6,
        per_beta_start=0.4,
        per_beta_frames=100_000,
        grad_clip_norm=5.0,
        use_soft_update=False,
        soft_tau=0.005,
        exploration_mode="epsilon_greedy",  # "epsilon_greedy" | "softmax"
        softmax_temperature=1.0,
        seed=42,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.use_soft_update = use_soft_update
        self.soft_tau = soft_tau
        self.exploration_mode = exploration_mode
        self.softmax_temperature = softmax_temperature

        # --- разведение базового seed на независимые подсиды ---
        self.base_seed = seed
        self._net_seed = seed
        self._target_seed = seed + 1
        self._buffer_seed = seed + 2
        self._action_rng_seed = seed + 3

        self.online_net = QNetwork(
            state_dim, output_dim=n_actions, lr=lr, seed=self._net_seed, grad_clip_norm=grad_clip_norm
        )
        self.target_net = QNetwork(
            state_dim, output_dim=n_actions, lr=lr, seed=self._target_seed, grad_clip_norm=grad_clip_norm
        )
        # Несмотря на отдельный seed инициализации, target сразу
        # синхронизируется с online — это стандартное начальное условие
        # для DQN (target должен стартовать идентичным online).
        self.target_net.copy_weights_from(self.online_net)

        self.buffer = PrioritizedReplayBuffer(
            capacity=buffer_capacity,
            alpha=per_alpha,
            beta_start=per_beta_start,
            beta_frames=per_beta_frames,
            seed=self._buffer_seed,
        )

        # Отдельный RNG для epsilon-greedy / softmax выбора действий —
        # не делит состояние с буфером, чтобы порядок вызовов select_action
        # vs remember/learn не влиял на воспроизводимость друг друга.
        self.rng = np.random.default_rng(self._action_rng_seed)
        self.learn_step = 0

    def get_seed_info(self) -> dict:
        """Для логирования в мультисид-экспериментах: какие именно подсиды
        использовались при данном base_seed."""
        return {
            "base_seed": self.base_seed,
            "net_seed": self._net_seed,
            "target_seed": self._target_seed,
            "buffer_seed": self._buffer_seed,
            "action_rng_seed": self._action_rng_seed,
        }

    def get_ensemble_meta(self, extra: dict = None) -> dict:
        """
        Метаданные для использования этого агента как члена ансамбля
        (agent.ensemble.EnsembleQNetwork), в том же формате, что
        QNetwork.save() кладёт в .meta.json (architecture_version,
        input_dim, output_dim, ...) плюс seed-info этого агента
        (base_seed и производные подсиды).

        Нужен, когда ансамбль собирается из уже обученных в памяти
        агентов (build_ensemble() ниже) — без записи на диск и обратной
        загрузки .meta.json, но с тем же набором полей для логирования
        (EnsembleMember.seed берёт значение из meta["seed"]/meta["base_seed"]).
        """
        meta = self.online_net.get_metadata(extra)
        meta.update(self.get_seed_info())
        # EnsembleMember.seed читает meta["seed"] — синоним base_seed,
        # чтобы члены, собранные из памяти, и члены, загруженные с диска
        # (где extra_meta обычно содержит "seed": best_seed из train.py),
        # выглядели одинаково при логировании состава ансамбля.
        meta.setdefault("seed", self.base_seed)
        return meta

    @staticmethod
    def build_ensemble(agents, weights=None):
        """
        Шорткат для сборки EnsembleQNetwork напрямую из списка обученных
        DQNAgent (например agents_by_seed.values() в gui/app.py или
        [agent for _, agent, ... in results] в training/train.py), без
        необходимости сохранять каждый сид на диск и загружать обратно.

        weights=None — равномерное усреднение по всем переданным агентам.
        Иначе — список весов той же длины, что и agents (например
        final_net_worths по каждому сиду — тогда сиды с лучшим train
        net_worth будут сильнее влиять на усреднённые Q-значения).

        Импорт agent.ensemble сделан здесь, а не на уровне модуля, чтобы
        код, использующий только DQNAgent/PrioritizedReplayBuffer (обучение,
        тесты на PER), не тянул за собой EnsembleQNetwork как обязательную
        зависимость.
        """
        from agent.ensemble import EnsembleQNetwork

        agents = list(agents)
        if not agents:
            raise ValueError("Список агентов для сборки ансамбля пуст.")

        nets = [a.online_net for a in agents]
        metas = [a.get_ensemble_meta() for a in agents]
        return EnsembleQNetwork.from_networks(nets, weights=weights, metas=metas)

    def select_action(self, state, explore=True):
        """
        epsilon_greedy: со случайной вероятностью epsilon — случайное
        действие, иначе — argmax Q.
        softmax: действие сэмплируется из softmax(Q / T) — более плавное
        исследование, не "дёргается" между случайным и жадным режимом,
        полезно ближе к концу обучения, когда epsilon уже мал, но
        чисто жадная политика рано закрывает исследование.
        """
        q_values = self.online_net.forward(state[None, :])[0]  # (n_actions,)

        if not explore:
            return int(np.argmax(q_values))

        if self.exploration_mode == "softmax":
            logits = q_values / max(self.softmax_temperature, 1e-6)
            logits -= logits.max()  # численная стабильность
            probs = np.exp(logits)
            probs /= probs.sum()
            return int(self.rng.choice(self.n_actions, p=probs))

        # epsilon_greedy (по умолчанию)
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(q_values))

    def remember(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def learn(self):
        """Один шаг обучения на приоритизированном батче. Возвращает loss (или None)."""
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, indices, is_weights = self.buffer.sample(self.batch_size)

        # --- текущие Q-значения для выбранных действий ---
        q_values = self.online_net.forward(states)  # (batch, n_actions)
        q_selected = q_values[np.arange(self.batch_size), actions]

        # --- Double DQN таргет ---
        # 1) действие выбирает ОНЛАЙН-сеть (как если бы действовали жадно)
        next_q_online = self.online_net.forward(next_states)
        best_next_actions = np.argmax(next_q_online, axis=1)
        # 2) ценность этого действия оценивает TARGET-сеть
        next_q_target = self.target_net.forward(next_states)
        max_next_q = next_q_target[np.arange(self.batch_size), best_next_actions]

        targets = rewards + self.gamma * max_next_q * (1 - dones)
        td_errors = q_selected - targets
        loss = float(np.mean(is_weights * (td_errors ** 2)))

        # --- градиент MSE по выходу сети, с IS-весами и только по выбранным действиям ---
        grad_output = np.zeros_like(q_values)
        grad_output[np.arange(self.batch_size), actions] = 2 * is_weights * td_errors
        self.online_net.backward(grad_output)

        # --- обновление приоритетов по свежим TD-error ---
        self.buffer.update_priorities(indices, td_errors)

        self.learn_step += 1
        if self.use_soft_update:
            self.target_net.soft_update_from(self.online_net, tau=self.soft_tau)
        elif self.learn_step % self.target_update_every == 0:
            self.target_net.copy_weights_from(self.online_net)

        return loss