"""
gui/app.py — графический интерфейс (tkinter + ttkbootstrap) для торгового RL-агента (v7).

Запуск:
    python gui/app.py

Изменения относительно v6:
- Добавлена поддержка переключения языка интерфейса RU / EN.
  Переключатель — комбобокс в правом верхнем углу шапки ("RU"/"EN").
  При переключении:
    1. Обновляются все статические подписи (заголовки карточек, поля
       формы, кнопки, чекбоксы, подсказки, плашки результатов).
    2. Обновляются заголовки/подписи осей графиков и легенда кривых
       бэктеста (DQN-агент/DQN-ансамбль/Buy & Hold/Случайный агент/
       MA-crossover -> DQN Agent/DQN Ensemble/Buy & Hold/Random Agent/
       MA Crossover) — при следующей отрисовке графика.
    3. Обновляется статус-строка и текст прогресса.
  Реализовано через словарь TRANSLATIONS[lang][key] и метод self.T(key),
  а также список self._i18n_widgets с виджетами, зарегистрированными на
  автообновление текста при смене языка (self._i18n_register()).

  Внутренние идентификаторы (agent_label "DQN-агент"/"DQN-ансамбль",
  ключи стат-плашек, имена файлов и т.п.) НЕ переведены и остаются
  прежними — меняется только то, что видит пользователь. Подробные
  построчные сообщения в окне "Лог" (во время обучения/бэктеста)
  оставлены на русском языке — их перевод потребовал бы дублирования
  каждой f-строки в двух вариантах и выходит за рамки этой правки;
  вся остальная часть интерфейса переводится полностью.

Изменения относительно v5 (сохранены без изменений):
- Исправлена проблема с обрезанием/наездом длинных подписей в левой
  панели на график справа (левая панель — Canvas со Scrollbar,
  wraplength подсказок подстраивается под ширину панели).

Изменения относительно v4 (сохранены без изменений):
- Поддержка шортов и margin call (env/trading_env.py TradingEnv v4,
  config.py EnvConfig v3). Карточка "Шорты и риск".

Изменения относительно v3 (сохранены без изменений):
- Мультисид-обучение собирает ансамбль (agent/ensemble.py::EnsembleQNetwork).
  Бэктест по умолчанию использует ансамбль, если он собран/найден на диске.

Изменения относительно v2 (сохранены без изменений):
- Дефолты всех полей формы берутся из config.RunConfig().

Изменения относительно v1 (сохранены без изменений):
- Мультисид-обучение с графиком всех прогонов, бэктест против
  Buy & Hold / случайной политики / MA-crossover, карточка "Результаты".

============================================================================
Изменения относительно v7 — премиум-тема "Terminal" (Bloomberg/TradingView):
============================================================================
- Полностью переопределена цветовая палитра COLORS: почти чёрный графит
  фона вместо тёмно-синего, холодный сдержанный синий как основной
  интерфейсный акцент, один золотой акцент для CTA/ансамбля/busy-статуса.
- Палитра темы ttkbootstrap переопределяется программно сразу после
  super().__init__() (self.style.colors.*), поэтому все существующие
  bootstyle="success"/"info"/"secondary"/"danger" по всему файлу
  автоматически идут в новых цветах — сами вызовы кнопок/чекбоксов не
  трогались.
- Числовые значения (net worth, доходность и т.п.) в плашках результатов
  и в live-статистике прогресса теперь моноширинным шрифтом (FONT_MONO) —
  ключевой штрих "терминального" ощущения.
- Тонкая линия-разделитель под шапкой (Canvas 1px) вместо просто отступа.
- matplotlib: сетка/легенда/шрифты подписей переведены на новую палитру,
  тикеты и легенда — моноширинным шрифтом.
- Функционал, структура классов/методов, все обработчики и потоки
  обучения/бэктеста — без изменений.

============================================================================
Фикс (эта правка):
============================================================================
- self.option_add("*Font", f"{FONT_UI} 10") вызывал
  _tkinter.TclError: expected integer but got "UI".
  Причина: FONT_UI = "Segoe UI" содержит пробел, и Tcl-парсер строки
  шрифта разбивал "Segoe UI 10" на три отдельных слова (Segoe / UI / 10),
  трактуя "UI" как размер шрифта. Исправлено оборачиванием названия
  шрифта в фигурные скобки, чтобы Tcl видел его как один элемент списка:
  f"{{{FONT_UI}}} 10" -> "{Segoe UI} 10".

============================================================================
Фикс (эта правка №2):
============================================================================
- Вокруг почти всех подписей/подсказок/чекбоксов внутри карточек был
  виден серый прямоугольник фона. Причина: у ttk.Label/ttk.Checkbutton
  нет настоящей прозрачности — если стилю явно не задан background,
  ttk подставляет дефолтный фон текущей темы ("darkly"), который светлее
  фона карточки (COLORS["panel"]) и режет глаз на тёмной теме "Terminal".
  Стиль "Subtitle.TLabel" использовался и в шапке (фон COLORS["bg"]), и
  внутри карточек (фон COLORS["panel"]) без явного background — отсюда
  и серые прямоугольники.
  Исправлено:
    1. "Subtitle.TLabel"/"Title.TLabel"/"Status.TLabel" теперь получили
       явный background=COLORS["bg"] — используются только в шапке.
    2. Добавлен отдельный стиль "CardSubtitle.TLabel" с
       background=COLORS["panel"] — для всех подписей полей, подсказок
       и текстовых плашек ВНУТРИ карточек (Labelframe). Все места, где
       раньше использовался "Subtitle.TLabel" внутри карточек, переведены
       на "CardSubtitle.TLabel".
    3. "TCheckbutton" получил явный background=COLORS["panel"] (все
       чекбоксы в этом интерфейсе находятся внутри карточек).
  Результат: подписи сливаются с фоном панели/окна, серых рамок нет.
"""

import os
import sys
import threading
import queue
import traceback

import numpy as np
import tkinter as tk
from tkinter import filedialog

import ttkbootstrap as tb
from ttkbootstrap.constants import *
from ttkbootstrap.widgets.scrolled import ScrolledText

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import load_dataset
from env.trading_env import TradingEnv, ACTION_NAMES
from agent.qlearning import DQNAgent
from agent.network import QNetwork
from agent.ensemble import EnsembleQNetwork
from training.train import seed_model_path
from demo.backtest import (
    buy_and_hold_curve,
    run_backtest,
    run_random_baseline,
    run_ma_crossover_baseline,
    compute_risk_metrics,
)
from config import RunConfig


# ----------------------------------------------------------------------------
# Цветовая палитра "Terminal" — премиум, строгая, в духе Bloomberg/TradingView.
# Почти чёрный графит фона, холодный сдержанный синий как основной
# интерфейсный акцент, один золотой акцент только для CTA/ансамбля/busy.
# ----------------------------------------------------------------------------
COLORS = {
    "bg":       "#0a0c10",   # почти чёрный фон окна
    "panel":    "#12151b",   # карточки
    "panel2":   "#171b23",   # плашки/тайлы внутри карточек
    "border":   "#242833",   # тонкие разделители/бордеры карточек
    "accent":   "#4c8dff",   # основной холодный синий
    "accent2":  "#3ecf8e",   # приглушённый зелёный (прибыль)
    "gold":     "#c9a961",   # премиум-акцент (CTA, ансамбль, busy-статус)
    "danger":   "#e5484d",   # приглушённый красный (убыток)
    "warning":  "#d9a441",
    "muted":    "#7b8394",   # вторичный текст
    "grid":     "#1f2430",   # сетка графиков
    "text":     "#e9ebef",   # основной текст
    "text_dim": "#aab0bd",
}

# Шрифты: sans для интерфейса, моноширинный — для всех денежных/числовых
# значений (net worth, доходность, live-статистика) — это и даёт
# ощущение биржевого терминала.
FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"

# ----------------------------------------------------------------------------
# Ширина левой панели и перенос текста подсказок — единственный источник
# правды для геометрии GUI, чтобы не разъезжались минстрахи между окном,
# панелью и wraplength подсказок.
# ----------------------------------------------------------------------------
LEFT_PANEL_WIDTH = 400
SUBTITLE_WRAPLENGTH = 360
HEADER_SUBTITLE_WRAPLENGTH = 900
# Чекбоксы (особенно bootstyle="round-toggle") занимают часть ширины
# под сам переключатель ДО текста — если использовать тот же wraplength,
# что и для обычных подписей (SUBTITLE_WRAPLENGTH), первая строка текста
# всё равно может не влезть и обрезаться краем панели. Берём с запасом.
CHECKBOX_WRAPLENGTH = SUBTITLE_WRAPLENGTH - 40

# Внутренние (не переводимые) ключи серий на графике бэктеста — используются
# как ключи словарей curves/CURVE_STYLE и как agent_label, возвращаемый
# _resolve_backtest_net(). Их отображаемый (переведённый) текст берётся
# через self._curve_label(name) в местах вывода на экран/график.
CURVE_STYLE = {
    "DQN-агент":       dict(color=COLORS["accent"],  ls="-",  lw=2.2, alpha=1.0),
    "DQN-ансамбль":    dict(color=COLORS["gold"],    ls="-",  lw=2.2, alpha=1.0),
    "Buy & Hold":      dict(color=COLORS["muted"],   ls="--", lw=1.4, alpha=0.9),
    "Случайный агент": dict(color=COLORS["danger"],  ls=":",  lw=1.3, alpha=0.8),
    "MA-crossover":    dict(color=COLORS["accent2"], ls="-.", lw=1.4, alpha=0.85),
}

# Перевод отображаемых имён серий (внутренний ключ -> {lang: текст}).
CURVE_LABELS = {
    "DQN-агент":       {"ru": "DQN-агент",       "en": "DQN Agent"},
    "DQN-ансамбль":    {"ru": "DQN-ансамбль",    "en": "DQN Ensemble"},
    "Buy & Hold":      {"ru": "Buy & Hold",       "en": "Buy & Hold"},
    "Случайный агент": {"ru": "Случайный агент", "en": "Random Agent"},
    "MA-crossover":    {"ru": "MA-crossover",     "en": "MA Crossover"},
}


# ----------------------------------------------------------------------------
# Словарь переводов интерфейса. Ключи — смысловые идентификаторы, значения —
# тексты на русском ("ru") и английском ("en"). Форматные строки со
# вставками (например, "{n} / {m} эпизодов") оформлены как Python-шаблоны
# с именованными полями и подставляются через self.T(key).format(...).
# ----------------------------------------------------------------------------
TRANSLATIONS = {
    "ru": {
        "app_title": "📈 Торговый RL-агент",
        "app_subtitle": (
            "Numpy DQN  ·  Dueling + Double DQN + PER  ·  ансамбль сидов  ·  шорты  ·  "
            "бэктест против Buy & Hold / Random / MA"
        ),
        "status_ready": "Готов",
        "status_loading_data": "Загрузка данных для {ticker}...",
        "status_training": "Обучение...",
        "status_training_done": "Обучение завершено",
        "status_stopped": "Остановлено",
        "status_busy_backtest": "Бэктест...",
        "status_backtest_done": "Бэктест завершён",

        "card_params": "  ⚙  Параметры",
        "field_ticker": "Тикер",
        "field_start": "Дата начала (YYYY-MM-DD)",
        "field_end": "Дата конца (пусто = сегодня)",
        "field_episodes": "Эпизодов",
        "field_window": "Размер окна",
        "field_test_ratio": "Доля теста (0–1)",
        "field_model_path": "Файл модели",

        "card_advanced": "  🧪  Мультисид, ансамбль и данные",
        "field_n_seeds": "Сидов обучения",
        "field_base_seed": "Базовый сид",
        "advanced_note1": (
            "При нескольких сидах сохраняется лучшая по net worth модель\n"
            "и (опционально) ансамбль всех сидов; на графике видны все прогоны."
        ),
        "chk_build_ensemble": "Строить ансамбль сидов (усреднение Q-значений)",
        "chk_build_ensemble_note": (
            "При обучении с несколькими сидами: веса каждого сида\n"
            "сохраняются на диск и усредняются с весами по net worth\n"
            "(EnsembleQNetwork) — обычно устойчивее одного 'лучшего' сида."
        ),
        "chk_use_ensemble": "Использовать ансамбль для бэктеста (если доступен)",
        "chk_use_ensemble_note": (
            "Если снять галочку — бэктест всегда использует только\n"
            "одну (лучшую/загруженную) модель, даже если ансамбль собран."
        ),
        "ensemble_status_default": "Ансамбль ещё не собран.",
        "chk_use_cache": "Использовать локальный кэш данных",
        "chk_use_cache_note": (
            "Выключите, чтобы принудительно перезагрузить свежие\nцены с сервера, игнорируя data/raw/*.parquet."
        ),

        "card_shorts": "  🩳  Шорты и риск",
        "field_max_short": "Доля шорта (0 = выкл.)",
        "field_margin_call": "Порог margin call",
        "shorts_note": (
            "Доля шорта — максимальная доля net_worth в короткой\n"
            "позиции (0.0 — шорты полностью выключены, поведение как\n"
            "раньше). Margin call — доля initial_balance, при падении\n"
            "net_worth ниже которой позиция принудительно закрывается\n"
            "(защита от неограниченного риска шорта)."
        ),

        "card_actions": "  ▶  Действия",
        "btn_train": "▶  Обучить агента",
        "btn_stop": "■  Остановить",
        "btn_backtest": "📊  Бэктест на тестовых данных",
        "btn_load_model": "📂  Загрузить модель",
        "btn_load_ensemble": "📦  Загрузить ансамбль",
        "btn_close": "✕  Закрыть",

        "card_progress": "  ⏱  Прогресс",
        "progress_label_fmt": "{done} / {total} эпизодов",
        "live_seed": "Сид",
        "live_networth": "Net worth",
        "live_epsilon": "Epsilon",

        "card_log": "  🖥  Лог",
        "card_chart": "  📈  Графики",
        "card_stats": "  🧮  Результаты",

        "stat_networth": "💰 Net worth",
        "stat_return": "📈 Доходность",
        "stat_sharpe": "⚡ Sharpe",
        "stat_maxdd": "📉 Просадка",
        "stat_turnover": "🔁 Сделок/день",
        "stat_seeds_count": "⚡ Сидов",
        "stat_best_seed": "📉 Лучший сид",
        "stat_spread": "🎲 Разброс (std)",

        "compare_default": "Запустите обучение или бэктест, чтобы увидеть результаты.",

        "train_title_networth": "Net worth по эпизодам",
        "xlabel_episode": "Эпизод",
        "ylabel_networth": "Net worth",
        "train_title_reward": "Суммарная награда по эпизодам",
        "ylabel_reward": "Total reward",

        "backtest_title_curves": "Бэктест: агент vs baseline-стратегии",
        "xlabel_day": "Торговый день",
        "ylabel_value": "Стоимость портфеля",
        "backtest_title_actions_fmt": "Действия {agent_label}",
        "xlabel_action": "Действие",
        "ylabel_action_count": "Количество",
        "ylabel_action_count_days": "Количество дней",

        "seed_label_fmt": "сид {seed}",
        "seed_best_suffix": " (лучший)",

        "err_params_title": "Ошибка параметров",
        "err_generic_title": "Ошибка",
        "info_done_title": "Готово",
        "warn_no_model_title": "Нет модели",
        "warn_no_model_msg": "Сначала обучите агента, загрузите модель (.npz) или ансамбль.",
        "confirm_close_title": "Закрыть приложение",
        "confirm_close_msg": "Сейчас выполняется обучение или бэктест. Прервать и закрыть приложение?",
        "err_load_title": "Ошибка загрузки",
        "err_load_ensemble_title": "Ошибка загрузки ансамбля",
        "model_loaded_msg_fmt": "Модель загружена из {path}",
        "ensemble_loaded_msg_fmt": "Ансамбль из {n} сид(ов) загружен из {path}",

        "lang_label": "Язык",
    },
    "en": {
        "app_title": "📈 Trading RL Agent",
        "app_subtitle": (
            "Numpy DQN  ·  Dueling + Double DQN + PER  ·  seed ensemble  ·  shorts  ·  "
            "backtest vs Buy & Hold / Random / MA"
        ),
        "status_ready": "Ready",
        "status_loading_data": "Loading data for {ticker}...",
        "status_training": "Training...",
        "status_training_done": "Training finished",
        "status_stopped": "Stopped",
        "status_busy_backtest": "Backtesting...",
        "status_backtest_done": "Backtest finished",

        "card_params": "  ⚙  Parameters",
        "field_ticker": "Ticker",
        "field_start": "Start date (YYYY-MM-DD)",
        "field_end": "End date (empty = today)",
        "field_episodes": "Episodes",
        "field_window": "Window size",
        "field_test_ratio": "Test fraction (0–1)",
        "field_model_path": "Model file",

        "card_advanced": "  🧪  Multi-seed, ensemble & data",
        "field_n_seeds": "Training seeds",
        "field_base_seed": "Base seed",
        "advanced_note1": (
            "With multiple seeds, the model with the best net worth is saved\n"
            "and (optionally) an ensemble of all seeds; the chart shows all runs."
        ),
        "chk_build_ensemble": "Build seed ensemble (average Q-values)",
        "chk_build_ensemble_note": (
            "When training with multiple seeds: each seed's weights are\n"
            "saved to disk and averaged with net-worth-based weights\n"
            "(EnsembleQNetwork) — usually more robust than a single 'best' seed."
        ),
        "chk_use_ensemble": "Use ensemble for backtest (if available)",
        "chk_use_ensemble_note": (
            "If unchecked, the backtest always uses only a single\n"
            "(best/loaded) model, even if an ensemble was built."
        ),
        "ensemble_status_default": "No ensemble built yet.",
        "chk_use_cache": "Use local data cache",
        "chk_use_cache_note": (
            "Disable to force a fresh reload of prices from the\nserver, ignoring data/raw/*.parquet."
        ),

        "card_shorts": "  🩳  Shorts & risk",
        "field_max_short": "Short fraction (0 = off)",
        "field_margin_call": "Margin call threshold",
        "shorts_note": (
            "Short fraction — the maximum share of net_worth held in a\n"
            "short position (0.0 disables shorts entirely, same behavior\n"
            "as before). Margin call — the fraction of initial_balance\n"
            "below which net_worth triggers a forced position close\n"
            "(protection against unlimited short risk)."
        ),

        "card_actions": "  ▶  Actions",
        "btn_train": "▶  Train agent",
        "btn_stop": "■  Stop",
        "btn_backtest": "📊  Backtest on test data",
        "btn_load_model": "📂  Load model",
        "btn_load_ensemble": "📦  Load ensemble",
        "btn_close": "✕  Close",

        "card_progress": "  ⏱  Progress",
        "progress_label_fmt": "{done} / {total} episodes",
        "live_seed": "Seed",
        "live_networth": "Net worth",
        "live_epsilon": "Epsilon",

        "card_log": "  🖥  Log",
        "card_chart": "  📈  Charts",
        "card_stats": "  🧮  Results",

        "stat_networth": "💰 Net worth",
        "stat_return": "📈 Return",
        "stat_sharpe": "⚡ Sharpe",
        "stat_maxdd": "📉 Drawdown",
        "stat_turnover": "🔁 Trades/day",
        "stat_seeds_count": "⚡ Seeds",
        "stat_best_seed": "📉 Best seed",
        "stat_spread": "🎲 Spread (std)",

        "compare_default": "Run training or a backtest to see results.",

        "train_title_networth": "Net worth by episode",
        "xlabel_episode": "Episode",
        "ylabel_networth": "Net worth",
        "train_title_reward": "Total reward by episode",
        "ylabel_reward": "Total reward",

        "backtest_title_curves": "Backtest: agent vs baseline strategies",
        "xlabel_day": "Trading day",
        "ylabel_value": "Portfolio value",
        "backtest_title_actions_fmt": "{agent_label} actions",
        "xlabel_action": "Action",
        "ylabel_action_count": "Count",
        "ylabel_action_count_days": "Number of days",

        "seed_label_fmt": "seed {seed}",
        "seed_best_suffix": " (best)",

        "err_params_title": "Parameter error",
        "err_generic_title": "Error",
        "info_done_title": "Done",
        "warn_no_model_title": "No model",
        "warn_no_model_msg": "Train an agent first, or load a model (.npz) or ensemble.",
        "confirm_close_title": "Close application",
        "confirm_close_msg": "Training or a backtest is currently running. Interrupt and close the application?",
        "err_load_title": "Load error",
        "err_load_ensemble_title": "Ensemble load error",
        "model_loaded_msg_fmt": "Model loaded from {path}",
        "ensemble_loaded_msg_fmt": "Ensemble of {n} seed(s) loaded from {path}",

        "lang_label": "Language",
    },
}


class TradingAgentGUI(tb.Window):
    def __init__(self):
        super().__init__(themename="darkly")

        # --- премиум-переопределение палитры темы ttkbootstrap ---
        # Меняем цвета самой темы darkly ДО построения виджетов, чтобы
        # bootstyle="primary"/"success"/"info"/"secondary"/"danger",
        # расставленные по всему коду ниже, автоматически подхватили
        # новую палитру COLORS без переписывания каждого вызова.
        c = self.style.colors
        c.bg = COLORS["bg"]
        c.fg = COLORS["text"]
        c.selectbg = COLORS["accent"]
        c.selectfg = COLORS["text"]
        c.border = COLORS["border"]
        c.inputfg = COLORS["text"]
        c.inputbg = COLORS["panel2"]
        c.primary = COLORS["accent"]
        c.secondary = COLORS["muted"]
        c.success = COLORS["accent2"]
        c.info = COLORS["gold"]
        c.warning = COLORS["warning"]
        c.danger = COLORS["danger"]
        c.light = COLORS["panel2"]
        c.dark = COLORS["panel"]

        # ФИКС: ttkbootstrap строит стили/изображения виджетов текущей темы
        # ("darkly") в момент их первого использования, беря цвета из
        # self.style.colors. Простая мутация атрибутов Colors выше не
        # трогает уже собранные слои темы (в т.ч. внутреннюю подсветку
        # выделения текста Entry — по умолчанию используется светло-серый
        # системный цвет). theme_use() форсирует пересборку всех стилей
        # заново с уже обновлённой палитрой COLORS.
        self.style.theme_use(self.style.theme.name)

        self.configure(background=COLORS["bg"])

        self.lang = "ru"                # текущий язык интерфейса: "ru" | "en"
        self._i18n_widgets = []         # [(widget, key)] — простое .configure(text=...)
        self._i18n_titles = []          # [(labelframe, key)] — то же, для Labelframe.text
        self._i18n_dynamic = []         # [callable] — вызываются при смене языка (пересборка текста)

        self.title("Trading RL Agent")  # обновится в _apply_language()
        self.geometry("1560x900")
        self.minsize(1360, 800)

        # ФИКС: FONT_UI = "Segoe UI" содержит пробел. Строка шрифта Tcl
        # "Segoe UI 10", переданная как есть, разбивается на три слова
        # (Segoe / UI / 10), и Tk трактует "UI" как размер шрифта ->
        # _tkinter.TclError: expected integer but got "UI". Оборачиваем
        # название шрифта в {} — так Tcl видит его как один элемент.
        self.option_add("*Font", f"{{{FONT_UI}}} 10")

        # ФИКС: по умолчанию Tk подсвечивает выделенный текст в Entry/
        # Combobox/Text системным светло-серым цветом (-selectbackground),
        # который не задаётся через style.colors.* и режет глаз на тёмной
        # теме "Terminal" (виден как серый прямоугольник вокруг текста при
        # выделении/фокусе). Переопределяем глобально через option_add —
        # покрывает как ttk, так и классические Tk-виджеты (ScrolledText).
        self.option_add("*selectBackground", COLORS["accent"])
        self.option_add("*selectForeground", COLORS["text"])
        self.option_add("*inactiveSelectBackground", COLORS["panel2"])

        self.msg_queue = queue.Queue()
        self.worker_thread = None
        self.stop_flag = threading.Event()

        self.agent = None
        self.train_env = None
        self.loaded_net = None
        self.ensemble = None
        self.ensemble_manifest_path = None
        self.dataset_cache = None

        self.run_config = RunConfig()

        self._configure_styles()
        self._configure_matplotlib()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll_queue)
        self._apply_language()  # проставляет все зарегистрированные тексты + заголовок окна

    # ------------------------------------------------------------ i18n ----

    def T(self, key: str) -> str:
        """Возвращает текст для текущего языка по ключу словаря TRANSLATIONS."""
        return TRANSLATIONS[self.lang].get(key, TRANSLATIONS["ru"].get(key, key))

    def _curve_label(self, internal_name: str) -> str:
        """Отображаемое (переведённое) имя серии по внутреннему ключу
        (используется как ключ CURVE_STYLE/curves и не переводится)."""
        entry = CURVE_LABELS.get(internal_name)
        if entry is None:
            return internal_name
        return entry.get(self.lang, entry.get("ru", internal_name))

    def _i18n_register(self, widget, key: str):
        """Регистрирует Label/Button/Checkbutton для автообновления текста
        при смене языка и сразу проставляет текущий перевод."""
        self._i18n_widgets.append((widget, key))
        widget.configure(text=self.T(key))
        return widget

    def _register_title(self, labelframe, key: str):
        """То же самое, но для заголовка Labelframe (свойство text)."""
        self._i18n_titles.append((labelframe, key))
        labelframe.configure(text=self.T(key))
        return labelframe

    def _register_dynamic(self, fn):
        """Регистрирует функцию без аргументов, которая пересобирает
        какой-то динамический текст (например, плашки статистики) при
        смене языка. Вызывается сразу и при каждом _apply_language()."""
        self._i18n_dynamic.append(fn)
        fn()

    def _set_language(self, lang: str):
        if lang not in TRANSLATIONS or lang == self.lang:
            return
        self.lang = lang
        self._apply_language()

    def _apply_language(self):
        self.title("📈 Trading RL Agent · Numpy DQN" if self.lang == "en" else "Торговый RL-агент  ·  Numpy DQN")
        for widget, key in self._i18n_widgets:
            try:
                widget.configure(text=self.T(key))
            except tk.TclError:
                pass
        for labelframe, key in self._i18n_titles:
            try:
                labelframe.configure(text=self.T(key))
            except tk.TclError:
                pass
        for fn in self._i18n_dynamic:
            fn()
        # Динамические строки, которые были проставлены во время работы
        # (статус, прогресс, плашка результатов) — переустанавливаем на
        # разумные дефолты текущего состояния, если явно не идёт фоновая
        # задача (иначе можно затереть содержательный текст на середине
        # прогресса — воркер сам обновит его на следующем шаге).
        if not self._is_worker_running():
            self.status_var.set(self.T("status_ready"))
            self._draw_status_dot("muted")
        if self.ensemble is None:
            self.ensemble_status_var.set(self.T("ensemble_status_default"))
        if not hasattr(self, "_has_results") or not self._has_results:
            self.compare_var.set(self.T("compare_default"))

    # ----------------------------------------------------------- стили ----

    def _configure_styles(self):
        style = self.style
        style.configure("TLabelframe", borderwidth=1, relief="flat")
        style.configure(
            "Card.TLabelframe",
            background=COLORS["panel"], borderwidth=1, relief="solid",
            bordercolor=COLORS["border"], lightcolor=COLORS["border"], darkcolor=COLORS["border"],
        )
        style.configure(
            "Card.TLabelframe.Label",
            background=COLORS["panel"], foreground=COLORS["text_dim"],
            font=(FONT_UI, 9, "bold"),
        )
        style.configure("Card.TFrame", background=COLORS["panel"])
        style.configure("Tile.TFrame", background=COLORS["panel2"])

        # --- стили шапки (фон окна COLORS["bg"]) ---
        style.configure("Title.TLabel", font=(FONT_UI, 19, "bold"),
                         foreground=COLORS["text"], background=COLORS["bg"])
        style.configure(
            "Subtitle.TLabel", font=(FONT_UI, 10), foreground=COLORS["muted"],
            wraplength=SUBTITLE_WRAPLENGTH, background=COLORS["bg"],
        )
        style.configure("Status.TLabel", font=(FONT_UI, 10, "bold"),
                         foreground=COLORS["text_dim"], background=COLORS["bg"])

        # --- стиль подписей ВНУТРИ карточек (фон панели COLORS["panel"]) ---
        # ФИКС: ttk.Label без явного background наследует дефолтный фон
        # темы "darkly", который светлее фона карточки — это и давало
        # видимый серый прямоугольник вокруг текста подсказок/подписей
        # полей внутри Card.TLabelframe. Используем отдельный стиль с
        # правильным фоном для всего, что живёт внутри карточек.
        style.configure(
            "CardSubtitle.TLabel", font=(FONT_UI, 10), foreground=COLORS["muted"],
            wraplength=SUBTITLE_WRAPLENGTH, background=COLORS["panel"],
        )

        style.configure("Big.TButton", font=(FONT_UI, 10, "bold"), padding=(14, 11), borderwidth=1)
        style.configure(
            "TCheckbutton", font=(FONT_UI, 10), foreground=COLORS["text"],
            wraplength=SUBTITLE_WRAPLENGTH, background=COLORS["panel"],
        )
        style.configure(
            "TEntry", padding=7, fieldbackground=COLORS["panel2"], bordercolor=COLORS["border"],
            selectbackground=COLORS["accent"], selectforeground=COLORS["text"],
        )
        style.configure(
            "TCombobox", fieldbackground=COLORS["panel2"], bordercolor=COLORS["border"],
            selectbackground=COLORS["accent"], selectforeground=COLORS["text"],
            arrowcolor=COLORS["text_dim"],
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["panel2"])],
            selectbackground=[("readonly", COLORS["accent"])],
            selectforeground=[("readonly", COLORS["text"])],
        )
        style.configure("TProgressbar", thickness=6)

        style.configure(
            "TileTitle.TLabel", background=COLORS["panel2"],
            foreground=COLORS["muted"], font=(FONT_UI, 8, "bold"),
        )
        # Числовые значения (net worth, доходность и т.п.) — моноширинным
        # шрифтом: ключевой штрих "терминального" премиум-ощущения.
        style.configure(
            "TileValueNeutral.TLabel", background=COLORS["panel2"],
            foreground=COLORS["text"], font=(FONT_MONO, 16, "bold"),
        )
        style.configure(
            "TileValuePos.TLabel", background=COLORS["panel2"],
            foreground=COLORS["accent2"], font=(FONT_MONO, 16, "bold"),
        )
        style.configure(
            "TileValueNeg.TLabel", background=COLORS["panel2"],
            foreground=COLORS["danger"], font=(FONT_MONO, 16, "bold"),
        )

    def _fix_checkbutton_wrap(self, checkbutton, wraplength=None):
        """Заставляет длинный текст чекбокса переноситься на новую строку,
        а не обрезаться краем панели.

        ФИКС: в отличие от ttk.Label, виджет ttk::checkbutton НЕ имеет
        валидной widget-опции "-wraplength" — попытка сделать
        checkbutton.configure(wraplength=...) падает с
        _tkinter.TclError: unknown option "-wraplength". wraplength для
        checkbutton можно задать только на уровне СТИЛЯ (через
        style.configure(style_name, wraplength=...)), а не на уровне
        экземпляра виджета. Плюс bootstyle="round-toggle" генерирует
        свой отдельный именованный стиль (например
        "round-toggle.TCheckbutton" или с цветовым префиксом), который
        не наследует wraplength, заданный на базовом "TCheckbutton".
        Поэтому здесь мы читаем реальное имя стиля, присвоенное
        виджету (cget("style")), и настраиваем wraplength именно на нём.
        """
        wraplength = wraplength if wraplength is not None else CHECKBOX_WRAPLENGTH
        style_name = checkbutton.cget("style")
        if not style_name:
            style_name = "TCheckbutton"
        self.style.configure(style_name, wraplength=wraplength, justify="left")
        return checkbutton

    def _configure_matplotlib(self):
        plt.rcParams.update({
            "figure.facecolor": COLORS["panel"],
            "axes.facecolor": COLORS["panel"],
            "axes.edgecolor": COLORS["border"],
            "axes.labelcolor": COLORS["text_dim"],
            "axes.titlecolor": COLORS["text"],
            "axes.titleweight": "bold",
            "axes.linewidth": 0.8,
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "text.color": COLORS["text"],
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.6,
            "font.family": "monospace",
            "font.monospace": ["Consolas", "DejaVu Sans Mono"],
            "axes.grid": True,
            "grid.alpha": 0.35,
            "legend.facecolor": COLORS["panel2"],
            "legend.edgecolor": COLORS["border"],
            "legend.labelcolor": COLORS["text"],
            "legend.fontsize": 8.5,
            "legend.framealpha": 0.92,
        })

    # ---------------------------------------------------------------- UI ----

    def _build_ui(self):
        outer = tb.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)

        self._build_header(outer)

        divider = tk.Canvas(outer, height=1, highlightthickness=0, bg=COLORS["bg"])
        divider.pack(fill="x", pady=(0, 14))
        divider.bind("<Configure>", lambda e: (divider.delete("all"), divider.create_line(
            0, 0, e.width, 0, fill=COLORS["border"]
        )))

        body = tb.Frame(outer)
        body.pack(fill="both", expand=True)

        left_container = tb.Frame(body, width=LEFT_PANEL_WIDTH)
        left_container.pack(side="left", fill="y", padx=(0, 16))
        left_container.pack_propagate(False)

        left_canvas = tk.Canvas(
            left_container, width=LEFT_PANEL_WIDTH, highlightthickness=0,
            bg=COLORS["bg"], bd=0,
        )
        left_scrollbar = tb.Scrollbar(
            left_container, orient="vertical", command=left_canvas.yview, bootstyle="round"
        )
        left_canvas.configure(yscrollcommand=left_scrollbar.set)
        left_canvas.pack(side="left", fill="both", expand=True)
        left_scrollbar.pack(side="right", fill="y")

        left = tb.Frame(left_canvas)
        left_window_id = left_canvas.create_window((0, 0), window=left, anchor="nw")

        def _on_left_configure(_event):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))

        def _on_canvas_configure(event):
            left_canvas.itemconfig(left_window_id, width=event.width)

        left.bind("<Configure>", _on_left_configure)
        left_canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event):
            if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
                left_canvas.yview_scroll(-3, "units")
            elif getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0:
                left_canvas.yview_scroll(3, "units")

        def _bind_wheel(_event):
            left_canvas.bind_all("<MouseWheel>", _on_mousewheel)
            left_canvas.bind_all("<Button-4>", _on_mousewheel)
            left_canvas.bind_all("<Button-5>", _on_mousewheel)

        def _unbind_wheel(_event):
            left_canvas.unbind_all("<MouseWheel>")
            left_canvas.unbind_all("<Button-4>")
            left_canvas.unbind_all("<Button-5>")

        left_canvas.bind("<Enter>", _bind_wheel)
        left_canvas.bind("<Leave>", _unbind_wheel)

        self._build_params_card(left)
        self._build_advanced_card(left)
        self._build_shorts_card(left)
        self._build_actions_card(left)
        self._build_progress_card(left)
        self._build_log_card(left)

        right = tb.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        self._build_chart_card(right)
        self._build_stats_card(right)

        self._reset_plots(mode="train")

    def _build_header(self, outer):
        header = tb.Frame(outer)
        header.pack(fill="x", pady=(0, 14))

        title_box = tb.Frame(header)
        title_box.pack(side="left")
        self.title_label = tb.Label(title_box, style="Title.TLabel")
        self.title_label.pack(anchor="w")
        self._i18n_register(self.title_label, "app_title")

        self.subtitle_label = tb.Label(
            title_box, style="Subtitle.TLabel", wraplength=HEADER_SUBTITLE_WRAPLENGTH,
        )
        self.subtitle_label.pack(anchor="w")
        self._i18n_register(self.subtitle_label, "app_subtitle")

        status_box = tb.Frame(header)
        status_box.pack(side="right")

        # --- переключатель языка ---
        lang_box = tb.Frame(status_box)
        lang_box.pack(side="right", padx=(16, 0))
        self.lang_var = tk.StringVar(value="RU")
        lang_combo = tb.Combobox(
            lang_box, textvariable=self.lang_var, values=["RU", "EN"],
            state="readonly", width=5, bootstyle="secondary",
        )
        lang_combo.pack(side="right")
        lang_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._set_language(self.lang_var.get().lower()),
        )

        self.status_dot = tk.Canvas(status_box, width=12, height=12, highlightthickness=0, bg=self.cget("background"))
        self.status_dot.pack(side="left", padx=(0, 8))
        self._draw_status_dot("muted")
        self.status_var = tk.StringVar(value="Готов")
        tb.Label(status_box, textvariable=self.status_var, style="Status.TLabel").pack(side="left")

    def _draw_status_dot(self, kind):
        color_map = {
            "muted": COLORS["muted"], "running": COLORS["accent2"],
            "error": COLORS["danger"], "busy": COLORS["gold"],
        }
        self.status_dot.delete("all")
        self.status_dot.create_oval(1, 1, 11, 11, fill=color_map.get(kind, COLORS["muted"]), outline="")

    # --------------------------------------------------------- параметры --

    def _build_params_card(self, parent):
        card = tb.Labelframe(parent, padding=14, style="Card.TLabelframe")
        card.pack(fill="x", pady=(0, 10))
        self._register_title(card, "card_params")

        cfg = self.run_config
        self.ticker_var = tk.StringVar(value=cfg.data.ticker)
        self.start_var = tk.StringVar(value=cfg.data.start)
        self.end_var = tk.StringVar(value=cfg.data.end or "")
        self.episodes_var = tk.StringVar(value=str(cfg.train.episodes))
        self.window_var = tk.StringVar(value=str(cfg.env.window_size))
        self.test_ratio_var = tk.StringVar(value=str(cfg.data.test_ratio))
        self.model_path_var = tk.StringVar(value=cfg.train.save_path)

        self._add_field(card, "field_ticker", self.ticker_var)
        self._add_field(card, "field_start", self.start_var)
        self._add_field(card, "field_end", self.end_var)
        self._add_field_pair(card, "field_episodes", self.episodes_var, "field_window", self.window_var)
        self._add_field(card, "field_test_ratio", self.test_ratio_var)

        model_label = tb.Label(card, style="CardSubtitle.TLabel")
        model_label.pack(anchor="w", pady=(6, 2))
        self._i18n_register(model_label, "field_model_path")

        path_row = tb.Frame(card)
        path_row.pack(fill="x")
        self._make_entry(path_row, self.model_path_var).pack(side="left", fill="x", expand=True)
        tb.Button(
            path_row, text="…", width=3, bootstyle="secondary-outline",
            command=self._choose_model_path,
        ).pack(side="left", padx=(6, 0))

    def _build_advanced_card(self, parent):
        card = tb.Labelframe(parent, padding=14, style="Card.TLabelframe")
        card.pack(fill="x", pady=(0, 10))
        self._register_title(card, "card_advanced")

        cfg = self.run_config
        self.n_seeds_var = tk.StringVar(value=str(cfg.train.n_seeds))
        self.base_seed_var = tk.StringVar(value=str(cfg.train.base_seed))
        self._add_field_pair(card, "field_n_seeds", self.n_seeds_var, "field_base_seed", self.base_seed_var)

        note1 = tb.Label(card, style="CardSubtitle.TLabel", justify="left", wraplength=SUBTITLE_WRAPLENGTH)
        note1.pack(anchor="w", pady=(2, 8))
        self._i18n_register(note1, "advanced_note1")

        self.build_ensemble_var = tk.BooleanVar(value=True)
        chk1 = tb.Checkbutton(card, variable=self.build_ensemble_var, bootstyle="round-toggle")
        # ФИКС: bootstyle="round-toggle" создаёт отдельный именованный
        # стиль ("round-toggle.TCheckbutton"), который НЕ наследует
        # wraplength, заданный через style.configure("TCheckbutton", ...).
        # Из-за этого длинный текст не переносился на новую строку, а
        # обрезался краем панели. Проставляем wraplength явно на каждом
        # инстансе виджета — это гарантированно работает независимо от
        # bootstyle.
        self._fix_checkbutton_wrap(chk1)
        chk1.pack(anchor="w", fill="x")
        self._i18n_register(chk1, "chk_build_ensemble")

        note2 = tb.Label(card, style="CardSubtitle.TLabel", justify="left", wraplength=SUBTITLE_WRAPLENGTH)
        note2.pack(anchor="w", pady=(2, 8))
        self._i18n_register(note2, "chk_build_ensemble_note")

        self.use_ensemble_var = tk.BooleanVar(value=True)
        chk2 = tb.Checkbutton(card, variable=self.use_ensemble_var, bootstyle="round-toggle")
        self._fix_checkbutton_wrap(chk2)
        chk2.pack(anchor="w", fill="x")
        self._i18n_register(chk2, "chk_use_ensemble")

        note3 = tb.Label(card, style="CardSubtitle.TLabel", justify="left", wraplength=SUBTITLE_WRAPLENGTH)
        note3.pack(anchor="w", pady=(2, 8))
        self._i18n_register(note3, "chk_use_ensemble_note")

        self.ensemble_status_var = tk.StringVar(value=self.T("ensemble_status_default"))
        tb.Label(
            card, textvariable=self.ensemble_status_var, style="CardSubtitle.TLabel",
            justify="left", wraplength=SUBTITLE_WRAPLENGTH,
        ).pack(anchor="w", pady=(0, 8))

        self.use_cache_var = tk.BooleanVar(value=cfg.data.use_cache)
        chk3 = tb.Checkbutton(card, variable=self.use_cache_var, bootstyle="round-toggle")
        self._fix_checkbutton_wrap(chk3)
        chk3.pack(anchor="w", fill="x")
        self._i18n_register(chk3, "chk_use_cache")

        note4 = tb.Label(card, style="CardSubtitle.TLabel", justify="left", wraplength=SUBTITLE_WRAPLENGTH)
        note4.pack(anchor="w", pady=(2, 0))
        self._i18n_register(note4, "chk_use_cache_note")

    def _build_shorts_card(self, parent):
        card = tb.Labelframe(parent, padding=14, style="Card.TLabelframe")
        card.pack(fill="x", pady=(0, 10))
        self._register_title(card, "card_shorts")

        cfg = self.run_config
        self.max_short_frac_var = tk.StringVar(value=str(cfg.env.max_short_frac))
        self.margin_call_frac_var = tk.StringVar(value=str(cfg.env.margin_call_frac))

        self._add_field_pair(
            card, "field_max_short", self.max_short_frac_var,
            "field_margin_call", self.margin_call_frac_var,
        )
        note = tb.Label(card, style="CardSubtitle.TLabel", justify="left", wraplength=SUBTITLE_WRAPLENGTH)
        note.pack(anchor="w", pady=(2, 0))
        self._i18n_register(note, "shorts_note")

    def _build_actions_card(self, parent):
        card = tb.Labelframe(parent, padding=14, style="Card.TLabelframe")
        card.pack(fill="x", pady=(0, 10))
        self._register_title(card, "card_actions")

        self.train_btn = tb.Button(
            card, style="Big.TButton", bootstyle="success", command=self._start_training,
        )
        self.train_btn.pack(fill="x", pady=4)
        self._i18n_register(self.train_btn, "btn_train")

        self.stop_btn = tb.Button(
            card, style="Big.TButton", bootstyle="danger-outline",
            command=self._stop_training, state="disabled",
        )
        self.stop_btn.pack(fill="x", pady=4)
        self._i18n_register(self.stop_btn, "btn_stop")

        self.backtest_btn = tb.Button(
            card, style="Big.TButton", bootstyle="info", command=self._start_backtest,
        )
        self.backtest_btn.pack(fill="x", pady=4)
        self._i18n_register(self.backtest_btn, "btn_backtest")

        self.load_btn = tb.Button(
            card, style="Big.TButton", bootstyle="secondary-outline", command=self._load_model,
        )
        self.load_btn.pack(fill="x", pady=4)
        self._i18n_register(self.load_btn, "btn_load_model")

        self.load_ensemble_btn = tb.Button(
            card, style="Big.TButton", bootstyle="secondary-outline", command=self._load_ensemble,
        )
        self.load_ensemble_btn.pack(fill="x", pady=4)
        self._i18n_register(self.load_ensemble_btn, "btn_load_ensemble")

        self.close_btn = tb.Button(
            card, style="Big.TButton", bootstyle="secondary", command=self._on_close,
        )
        self.close_btn.pack(fill="x", pady=(12, 4))
        self._i18n_register(self.close_btn, "btn_close")

    def _build_progress_card(self, parent):
        card = tb.Labelframe(parent, padding=14, style="Card.TLabelframe")
        card.pack(fill="x", pady=(0, 10))
        self._register_title(card, "card_progress")

        self.progress = tb.Progressbar(card, mode="determinate", bootstyle="success-striped")
        self.progress.pack(fill="x")

        self.progress_label_var = tk.StringVar(value=self.T("progress_label_fmt").format(done=0, total=0))
        tb.Label(card, textvariable=self.progress_label_var, style="CardSubtitle.TLabel").pack(anchor="w", pady=(6, 0))

        live_row = tb.Frame(card)
        live_row.pack(fill="x", pady=(8, 0))
        self.live_seed_var = tk.StringVar(value="—")
        self.live_nw_var = tk.StringVar(value="—")
        self.live_eps_var = tk.StringVar(value="—")
        self.live_seed_label = self._add_live_stat(live_row, "live_seed", self.live_seed_var)
        self.live_nw_label = self._add_live_stat(live_row, "live_networth", self.live_nw_var)
        self.live_eps_label = self._add_live_stat(live_row, "live_epsilon", self.live_eps_var)

    def _add_live_stat(self, parent, title_key, var):
        box = tb.Frame(parent)
        box.pack(side="left", expand=True, fill="x")
        title_label = tb.Label(box, style="CardSubtitle.TLabel")
        title_label.pack(anchor="w")
        self._i18n_register(title_label, title_key)
        tb.Label(box, textvariable=var, font=(FONT_MONO, 10, "bold"), foreground=COLORS["text"],
                 background=COLORS["panel"]).pack(anchor="w")
        return title_label

    def _build_log_card(self, parent):
        card = tb.Labelframe(parent, padding=8, style="Card.TLabelframe")
        card.pack(fill="both", expand=True)
        self._register_title(card, "card_log")

        self.log_text = ScrolledText(card, height=12, autohide=True, wrap="word", font=(FONT_MONO, 9))
        self.log_text.pack(fill="both", expand=True)
        self.log_text.text.configure(
            state="disabled", background=COLORS["bg"], foreground=COLORS["text"],
            insertbackground=COLORS["text"], relief="flat", padx=8, pady=8,
            selectbackground=COLORS["accent"], selectforeground=COLORS["text"],
        )

    def _build_chart_card(self, parent):
        card = tb.Labelframe(parent, padding=12, style="Card.TLabelframe")
        card.pack(fill="both", expand=True, pady=(0, 10))
        self._register_title(card, "card_chart")

        self.fig = Figure(figsize=(7, 5.4), dpi=100, facecolor=COLORS["panel"])
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212)
        self.fig.tight_layout(pad=3)

        self.canvas = FigureCanvasTkAgg(self.fig, master=card)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.get_tk_widget().configure(background=COLORS["panel"], highlightthickness=0)

    def _build_stats_card(self, parent):
        card = tb.Labelframe(parent, padding=14, style="Card.TLabelframe")
        card.pack(fill="x")
        self._register_title(card, "card_stats")

        self.stats_row = tb.Frame(card, style="Card.TFrame")
        self.stats_row.pack(fill="x")

        self.stat_tiles = {}
        self._current_stat_specs = [
            ("net_worth", "stat_networth"), ("return", "stat_return"),
            ("sharpe", "stat_sharpe"), ("max_dd", "stat_maxdd"), ("turnover", "stat_turnover"),
        ]
        self._register_dynamic(lambda: self._set_stat_tiles(self._current_stat_specs))

        self.compare_var = tk.StringVar(value=self.T("compare_default"))
        self._has_results = False
        tb.Label(card, textvariable=self.compare_var, style="CardSubtitle.TLabel", justify="left").pack(
            anchor="w", pady=(10, 0)
        )

    def _set_stat_tiles(self, specs):
        """specs: список (key, title_key)."""
        self._current_stat_specs = specs
        for child in self.stats_row.winfo_children():
            child.destroy()
        self.stat_tiles = {}
        for key, title_key in specs:
            tile = tb.Frame(self.stats_row, style="Tile.TFrame", padding=(12, 10))
            tile.pack(side="left", expand=True, fill="x", padx=4)
            tb.Label(tile, text=self.T(title_key), style="TileTitle.TLabel").pack(anchor="w")
            value_var = tk.StringVar(value="—")
            value_label = tb.Label(tile, textvariable=value_var, style="TileValueNeutral.TLabel")
            value_label.pack(anchor="w", pady=(2, 0))
            self.stat_tiles[key] = (value_var, value_label)

    def _update_stat_tile(self, key, text, sign=0):
        if key not in self.stat_tiles:
            return
        value_var, value_label = self.stat_tiles[key]
        value_var.set(text)
        style = "TileValueNeutral.TLabel"
        if sign > 0:
            style = "TileValuePos.TLabel"
        elif sign < 0:
            style = "TileValueNeg.TLabel"
        value_label.configure(style=style)

    # ----------------------------------------------------- общие виджеты --

    def _add_field(self, parent, label_key, var):
        row = tb.Frame(parent)
        row.pack(fill="x", pady=3)
        label = tb.Label(row, style="CardSubtitle.TLabel")
        label.pack(anchor="w")
        self._i18n_register(label, label_key)
        self._make_entry(row, var).pack(fill="x")

    def _add_field_pair(self, parent, label_key_a, var_a, label_key_b, var_b):
        row = tb.Frame(parent)
        row.pack(fill="x", pady=3)
        col_a = tb.Frame(row)
        col_a.pack(side="left", fill="x", expand=True, padx=(0, 6))
        label_a = tb.Label(col_a, style="CardSubtitle.TLabel")
        label_a.pack(anchor="w")
        self._i18n_register(label_a, label_key_a)
        self._make_entry(col_a, var_a).pack(fill="x")
        col_b = tb.Frame(row)
        col_b.pack(side="left", fill="x", expand=True)
        label_b = tb.Label(col_b, style="CardSubtitle.TLabel")
        label_b.pack(anchor="w")
        self._i18n_register(label_b, label_key_b)
        self._make_entry(col_b, var_b).pack(fill="x")

    def _make_entry(self, parent, textvariable, **kwargs):
        """Создаёт tb.Entry и сразу же явно прописывает цвет выделения
        текста (selectbackground/selectforeground) прямо на виджете.

        ФИКС: для ttk::entry цвет подсветки выделенного текста — это
        виджет-опция, а не элемент стиля темы, поэтому style.configure(
        "TEntry", selectbackground=...) не всегда надёжно применяется ко
        всем инстансам. Установка через .configure() прямо на созданном
        виджете гарантированно перекрывает системный светло-серый цвет
        подсветки, из-за которого поля выглядели "серыми и грязными"."""
        entry = tb.Entry(parent, textvariable=textvariable, **kwargs)
        try:
            entry.configure(
                selectbackground=COLORS["accent"],
                selectforeground=COLORS["text"],
            )
        except tk.TclError:
            pass
        return entry

    def _choose_model_path(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".npz", initialdir="models", filetypes=[("Numpy weights", "*.npz")],
        )
        if path:
            self.model_path_var.set(path)

    # ----------------------------------------------------------- логирование --

    def _log(self, text):
        self.msg_queue.put(("log", text))

    def _set_status(self, text, kind="busy"):
        self.msg_queue.put(("status", (text, kind)))

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    self.log_text.text.configure(state="normal")
                    self.log_text.text.insert("end", payload + "\n")
                    self.log_text.text.see("end")
                    self.log_text.text.configure(state="disabled")
                elif kind == "status":
                    text, dot_kind = payload
                    self.status_var.set(text)
                    self._draw_status_dot(dot_kind)
                elif kind == "progress":
                    self.progress["value"] = payload
                    maximum = self.progress["maximum"] or 1
                    self.progress_label_var.set(
                        self.T("progress_label_fmt").format(done=payload, total=int(maximum))
                    )
                elif kind == "progress_max":
                    self.progress["maximum"] = payload
                    self.progress_label_var.set(self.T("progress_label_fmt").format(done=0, total=payload))
                elif kind == "live_stat":
                    seed_text, nw_text, eps_text = payload
                    self.live_seed_var.set(seed_text)
                    self.live_nw_var.set(nw_text)
                    self.live_eps_var.set(eps_text)
                elif kind == "ensemble_status":
                    self.ensemble_status_var.set(payload)
                elif kind == "train_plot":
                    self._update_train_plot(*payload)
                elif kind == "train_stats":
                    self._update_train_stats(*payload)
                elif kind == "backtest_plot":
                    self._update_backtest_plot(*payload)
                elif kind == "backtest_stats":
                    self._update_backtest_stats(*payload)
                elif kind == "done_train":
                    self.train_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                    self.backtest_btn.configure(state="normal")
                elif kind == "done_backtest":
                    self.backtest_btn.configure(state="normal")
                    self.train_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                elif kind == "error":
                    self._draw_status_dot("error")
                    tb.dialogs.Messagebox.show_error(payload, self.T("err_generic_title"))
                    self.train_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                    self.backtest_btn.configure(state="normal")
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    # ------------------------------------------------------------- графики --

    def _style_axes(self, ax, title, xlabel, ylabel):
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(COLORS["grid"])
        ax.grid(True, alpha=0.25, linestyle="--")

    def _reset_plots(self, mode="train"):
        self.ax1.clear()
        self.ax2.clear()
        if mode == "train":
            self._style_axes(self.ax1, self.T("train_title_networth"), self.T("xlabel_episode"), self.T("ylabel_networth"))
            self._style_axes(self.ax2, self.T("train_title_reward"), self.T("xlabel_episode"), self.T("ylabel_reward"))
            self._set_stat_tiles([
                ("net_worth", "stat_networth"), ("return", "stat_return"),
                ("sharpe", "stat_seeds_count"), ("max_dd", "stat_best_seed"), ("turnover", "stat_spread"),
            ])
        else:
            self._style_axes(self.ax1, self.T("backtest_title_curves"), self.T("xlabel_day"), self.T("ylabel_value"))
            self._style_axes(
                self.ax2,
                self.T("backtest_title_actions_fmt").format(agent_label=self._curve_label("DQN-агент")),
                self.T("xlabel_action"), self.T("ylabel_action_count"),
            )
            self._set_stat_tiles([
                ("net_worth", "stat_networth"), ("return", "stat_return"),
                ("sharpe", "stat_sharpe"), ("max_dd", "stat_maxdd"), ("turnover", "stat_turnover"),
            ])
        self.fig.tight_layout(pad=3)
        self.canvas.draw()

    @staticmethod
    def _smooth(data, min_window=3, max_window=15, frac=0.12):
        """Скользящее среднее для сглаживания шумной 'горной' линии
        net worth/reward по эпизодам. Окно берётся пропорционально длине
        ряда (frac), но зажато в [min_window, max_window], чтобы на
        коротких прогонах сглаживание не съедало весь сигнал, а на
        длинных — не оставалось шумным. Края дополняются по методу
        'edge', чтобы сглаженная линия не проседала на концах
        относительно сырых данных."""
        arr = np.asarray(data, dtype=float)
        n = len(arr)
        if n < 2:
            return arr
        window = int(np.clip(round(n * frac), min_window, max_window))
        window = min(window, n)
        if window <= 1:
            return arr
        pad_left = window // 2
        pad_right = window - 1 - pad_left
        padded = np.pad(arr, (pad_left, pad_right), mode="edge")
        kernel = np.ones(window) / window
        return np.convolve(padded, kernel, mode="valid")

    def _plot_smoothed_series(self, ax, data, baseline, up_color, down_color, raw_color):
        """Рисует на ax: тонкую полупрозрачную сырую линию (сами
        'горы' — сохранены как есть, ничего не теряется) + жирную
        сглаженную линию поверх + мягкую двухцветную заливку между
        сглаженной линией и baseline (зелёная зона выше baseline,
        красная — ниже), чтобы тренд обучения читался с первого
        взгляда, а не терялся в шуме отдельных эпизодов."""
        x = np.arange(len(data))
        arr = np.asarray(data, dtype=float)
        smoothed = self._smooth(arr)

        ax.plot(x, arr, color=raw_color, alpha=0.22, linewidth=1.0, zorder=1)
        ax.fill_between(
            x, smoothed, baseline, where=(smoothed >= baseline),
            interpolate=True, color=up_color, alpha=0.14, zorder=2, linewidth=0,
        )
        ax.fill_between(
            x, smoothed, baseline, where=(smoothed <= baseline),
            interpolate=True, color=down_color, alpha=0.14, zorder=2, linewidth=0,
        )
        ax.plot(x, smoothed, color=up_color, linewidth=2.6, zorder=3, solid_capstyle="round")

    def _update_train_plot(self, seed_histories, best_seed, initial_balance):
        self.ax1.clear()
        self.ax2.clear()

        multi_seed = len(seed_histories) > 1

        # Прочие (не лучшие) сиды — тонким полупрозрачным фоном, для
        # сравнения общей картины по всем прогонам мультисид-обучения.
        if multi_seed:
            for seed, (nw_hist, rw_hist) in seed_histories.items():
                if seed == best_seed:
                    continue
                label = self.T("seed_label_fmt").format(seed=seed)
                self.ax1.plot(nw_hist, color=COLORS["muted"], alpha=0.30, linewidth=1.1, label=label, zorder=1)
                self.ax2.plot(rw_hist, color=COLORS["muted"], alpha=0.30, linewidth=1.1, label=label, zorder=1)

        # Лучший сид — сглаженная линия с заливкой (см. _plot_smoothed_series).
        best_nw_hist, best_rw_hist = seed_histories[best_seed]
        self._plot_smoothed_series(
            self.ax1, best_nw_hist, baseline=initial_balance,
            up_color=COLORS["accent2"], down_color=COLORS["danger"], raw_color=COLORS["accent"],
        )
        self._plot_smoothed_series(
            self.ax2, best_rw_hist, baseline=0.0,
            up_color=COLORS["accent2"], down_color=COLORS["danger"], raw_color=COLORS["accent2"],
        )
        best_label = self.T("seed_label_fmt").format(seed=best_seed) + self.T("seed_best_suffix")
        if multi_seed:
            # Прокси-линия только для легенды (двухцветная заливка сама
            # по себе не даёт единую подпись в легенде).
            self.ax1.plot([], [], color=COLORS["accent2"], linewidth=2.6, label=best_label)
            self.ax2.plot([], [], color=COLORS["accent2"], linewidth=2.6, label=best_label)

        self.ax1.axhline(initial_balance, color=COLORS["muted"], linestyle="--", linewidth=1, alpha=0.6, zorder=1)
        self._style_axes(self.ax1, self.T("train_title_networth"), self.T("xlabel_episode"), self.T("ylabel_networth"))
        if multi_seed:
            self.ax1.legend(fontsize=8, frameon=True)

        self._style_axes(self.ax2, self.T("train_title_reward"), self.T("xlabel_episode"), self.T("ylabel_reward"))
        if multi_seed:
            self.ax2.legend(fontsize=8, frameon=True)

        self.fig.tight_layout(pad=3)
        self.canvas.draw()

    def _update_train_stats(self, final_net_worths, best_seed, best_net_worth, initial_balance):
        self._has_results = True
        mean_nw = float(np.mean(final_net_worths))
        std_nw = float(np.std(final_net_worths))
        ret_pct = (best_net_worth / initial_balance - 1) * 100

        self._update_stat_tile("net_worth", f"{best_net_worth:,.0f}", sign=0)
        self._update_stat_tile("return", f"{ret_pct:+.2f}%", sign=(1 if ret_pct > 0 else -1 if ret_pct < 0 else 0))
        self._update_stat_tile("sharpe", f"{len(final_net_worths)}", sign=0)
        self._update_stat_tile("max_dd", f"seed {best_seed}", sign=0)
        self._update_stat_tile("turnover", f"±{std_nw:,.0f}", sign=0)

        if self.lang == "en":
            if len(final_net_worths) > 1:
                self.compare_var.set(
                    f"Trained {len(final_net_worths)} seed(s). "
                    f"Net worth: mean={mean_nw:,.0f}, std={std_nw:,.0f}. "
                    f"Best seed ({best_seed}) with net worth {best_net_worth:,.0f}. "
                    f"If an ensemble was built, the backtest uses it by default."
                )
            else:
                self.compare_var.set(f"Training finished. Final net worth: {best_net_worth:,.0f} ({ret_pct:+.2f}%).")
        else:
            if len(final_net_worths) > 1:
                self.compare_var.set(
                    f"Обучено {len(final_net_worths)} сид(ов). "
                    f"Net worth: mean={mean_nw:,.0f}, std={std_nw:,.0f}. "
                    f"Лучший сид ({best_seed}) с net worth {best_net_worth:,.0f}. "
                    f"Если ансамбль собран — бэктест по умолчанию использует его."
                )
            else:
                self.compare_var.set(f"Обучение завершено. Финальный net worth: {best_net_worth:,.0f} ({ret_pct:+.2f}%).")

    def _update_backtest_plot(self, curves: dict, actions_taken, agent_label: str, action_names: dict = None):
        names = action_names if action_names is not None else ACTION_NAMES

        self.ax1.clear()
        for name, curve in curves.items():
            style = CURVE_STYLE.get(name, dict(color=COLORS["text"], ls="-", lw=1.2, alpha=0.8))
            ret = (curve[-1] / curve[0] - 1) * 100
            self.ax1.plot(
                curve, label=f"{self._curve_label(name)} ({ret:+.1f}%)",
                color=style["color"], linestyle=style["ls"], linewidth=style["lw"], alpha=style["alpha"],
            )
        if agent_label in curves:
            agent_curve = curves[agent_label]
            self.ax1.fill_between(
                range(len(agent_curve)), agent_curve, agent_curve[0],
                color=COLORS["accent"], alpha=0.06,
            )
        self._style_axes(self.ax1, self.T("backtest_title_curves"), self.T("xlabel_day"), self.T("ylabel_value"))
        legend = self.ax1.legend(frameon=True, fontsize=8)
        legend.get_frame().set_alpha(0.9)

        self.ax2.clear()
        unique, counts = np.unique(actions_taken, return_counts=True)
        labels = [names[a] for a in unique]
        palette = [COLORS["muted"], "#60a5fa", COLORS["accent"], "#1d4ed8", COLORS["accent2"]]
        bar_colors = [palette[i % len(palette)] for i in range(len(labels))]
        bars = self.ax2.bar(labels, counts, color=bar_colors, width=0.55)
        for bar, count in zip(bars, counts):
            self.ax2.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                str(count), ha="center", va="bottom", fontsize=9, color=COLORS["text"],
            )
        self._style_axes(
            self.ax2,
            self.T("backtest_title_actions_fmt").format(agent_label=self._curve_label(agent_label)),
            self.T("xlabel_action"), self.T("ylabel_action_count_days"),
        )

        self.fig.tight_layout(pad=3)
        self.canvas.draw()

    def _update_backtest_stats(self, agent_metrics, agent_curve, comparison_lines, sanity_warning):
        self._has_results = True
        ret_pct = agent_metrics["annualized_return"] * 100
        sharpe = agent_metrics["sharpe_ratio"]
        max_dd = agent_metrics["max_drawdown"] * 100
        turnover = agent_metrics.get("turnover", float("nan"))

        self._update_stat_tile("net_worth", f"{agent_curve[-1]:,.0f}", sign=0)
        self._update_stat_tile("return", f"{ret_pct:+.2f}%", sign=(1 if ret_pct > 0 else -1 if ret_pct < 0 else 0))
        self._update_stat_tile("sharpe", f"{sharpe:.2f}", sign=(1 if sharpe > 0 else -1 if sharpe < 0 else 0))
        self._update_stat_tile("max_dd", f"{max_dd:.1f}%", sign=(-1 if max_dd < -1e-6 else 0))
        turnover_text = f"{turnover:.2f}" if not np.isnan(turnover) else "—"
        self._update_stat_tile("turnover", turnover_text, sign=0)

        text = "  •  ".join(comparison_lines)
        if sanity_warning:
            text += f"\n⚠️  {sanity_warning}"
        self.compare_var.set(text)

    # -------------------------------------------------------- запуск задач --

    def _read_params(self):
        ticker = self.ticker_var.get().strip().upper()
        start = self.start_var.get().strip()
        end = self.end_var.get().strip() or None
        episodes = int(self.episodes_var.get())
        window_size = int(self.window_var.get())
        test_ratio = float(self.test_ratio_var.get())
        model_path = self.model_path_var.get().strip()
        n_seeds = max(1, int(self.n_seeds_var.get()))
        base_seed = int(self.base_seed_var.get())
        use_cache = bool(self.use_cache_var.get())

        max_short_frac = float(self.max_short_frac_var.get())
        margin_call_frac = float(self.margin_call_frac_var.get())
        if max_short_frac < 0:
            raise ValueError(
                "Short fraction cannot be negative" if self.lang == "en" else "Доля шорта не может быть отрицательной"
            )
        if not (0.0 <= margin_call_frac < 1.0):
            raise ValueError(
                "Margin call threshold must be in [0, 1)" if self.lang == "en"
                else "Порог margin call должен быть в диапазоне [0, 1)"
            )

        if not ticker or not start:
            raise ValueError(
                "Specify ticker and start date" if self.lang == "en" else "Укажите тикер и дату начала"
            )
        return (
            ticker, start, end, episodes, window_size, test_ratio, model_path,
            n_seeds, base_seed, use_cache, max_short_frac, margin_call_frac,
        )

    def _build_env_kwargs(self, window_size: int, max_short_frac: float, margin_call_frac: float) -> dict:
        kwargs = dict(self.run_config.env.to_env_kwargs())
        kwargs["window_size"] = window_size
        kwargs["max_short_frac"] = max_short_frac
        kwargs["margin_call_frac"] = margin_call_frac
        return kwargs

    def _ensemble_manifest_path_for(self, model_path: str) -> str:
        base, _ext = os.path.splitext(model_path)
        return f"{base}_ensemble.json"

    def _start_training(self):
        try:
            params = self._read_params()
        except Exception as e:
            tb.dialogs.Messagebox.show_error(str(e), self.T("err_params_title"))
            return

        self.train_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.backtest_btn.configure(state="disabled")
        self.stop_flag.clear()
        self._reset_plots(mode="train")
        self._draw_status_dot("running")
        self.ensemble = None
        self.ensemble_manifest_path = None
        self.msg_queue.put(("ensemble_status", self.T("ensemble_status_default")))

        self.worker_thread = threading.Thread(target=self._train_worker, args=params, daemon=True)
        self.worker_thread.start()

    def _stop_training(self):
        self.stop_flag.set()
        self._log("⏹  Остановка запрошена пользователем..." if self.lang == "ru" else "⏹  Stop requested by user...")

    def _is_worker_running(self) -> bool:
        return self.worker_thread is not None and self.worker_thread.is_alive()

    def _on_close(self):
        if not self._is_worker_running():
            self.destroy()
            return

        confirmed = tb.dialogs.Messagebox.yesno(
            self.T("confirm_close_msg"), self.T("confirm_close_title"),
        )
        if confirmed != "Yes":
            return

        self._log(
            "⏹  Закрытие приложения: останавливаю фоновую задачу..." if self.lang == "ru"
            else "⏹  Closing application: stopping background task..."
        )
        self.stop_flag.set()
        self.close_btn.configure(state="disabled")
        self.train_btn.configure(state="disabled")
        self.backtest_btn.configure(state="disabled")
        self.stop_btn.configure(state="disabled")
        self._wait_worker_then_close()

    def _wait_worker_then_close(self, attempts_left: int = 50):
        if not self._is_worker_running() or attempts_left <= 0:
            self.destroy()
            return
        self.after(100, lambda: self._wait_worker_then_close(attempts_left - 1))

    def _start_backtest(self):
        try:
            params = self._read_params()
        except Exception as e:
            tb.dialogs.Messagebox.show_error(str(e), self.T("err_params_title"))
            return

        model_path = params[6]
        has_ensemble = self.ensemble is not None or os.path.exists(
            self._ensemble_manifest_path_for(model_path)
        )
        if self.agent is None and self.loaded_net is None and not has_ensemble and not os.path.exists(model_path):
            tb.dialogs.Messagebox.show_warning(
                self.T("warn_no_model_msg"), self.T("warn_no_model_title"),
            )
            return

        self.backtest_btn.configure(state="disabled")
        self.train_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.stop_flag.clear()
        self._reset_plots(mode="backtest")
        self._draw_status_dot("busy")

        self.worker_thread = threading.Thread(target=self._backtest_worker, args=params, daemon=True)
        self.worker_thread.start()

    def _load_model(self):
        path = filedialog.askopenfilename(initialdir="models", filetypes=[("Numpy weights", "*.npz")])
        if not path:
            return
        try:
            window_size = int(self.window_var.get())
            test_ratio = float(self.test_ratio_var.get())
            use_cache = bool(self.use_cache_var.get())
            max_short_frac = float(self.max_short_frac_var.get())
            margin_call_frac = float(self.margin_call_frac_var.get())

            train_data, test_data, ticker = self._get_dataset_cached(
                self.ticker_var.get().strip().upper(),
                self.start_var.get().strip(),
                self.end_var.get().strip() or None,
                test_ratio=test_ratio, use_cache=use_cache,
            )
            features, prices, dates = test_data
            env = TradingEnv(
                features, prices,
                **self._build_env_kwargs(window_size, max_short_frac, margin_call_frac),
            )
            net = QNetwork(input_dim=env.state_dim, output_dim=env.n_actions)
            net.load(path)
            self.loaded_net = net
            self.ensemble = None
            self.ensemble_manifest_path = None
            self.msg_queue.put(("ensemble_status", self.T("ensemble_status_default")))
            self.model_path_var.set(path)
            tb.dialogs.Messagebox.show_info(self.T("model_loaded_msg_fmt").format(path=path), self.T("info_done_title"))
            self._log(f"📂  {self.T('model_loaded_msg_fmt').format(path=path)}")
        except Exception as e:
            tb.dialogs.Messagebox.show_error(str(e), self.T("err_load_title"))

    def _load_ensemble(self):
        path = filedialog.askopenfilename(
            initialdir="models", filetypes=[("Манифест ансамбля", "*_ensemble.json *.json")],
        )
        if not path:
            return
        try:
            ensemble = EnsembleQNetwork.load_manifest(path)
            self.ensemble = ensemble
            self.ensemble_manifest_path = path
            info_lines = ", ".join(
                f"{self.T('seed_label_fmt').format(seed=m['seed'])} ({'weight' if self.lang == 'en' else 'вес'} {m['weight']:.2f})"
                for m in ensemble.get_info()
            )
            status_text = (
                f"Loaded ensemble of {len(ensemble)} seed(s): {info_lines}" if self.lang == "en"
                else f"Загружен ансамбль из {len(ensemble)} сид(ов): {info_lines}"
            )
            self.ensemble_status_var.set(status_text)
            self.use_ensemble_var.set(True)
            tb.dialogs.Messagebox.show_info(
                self.T("ensemble_loaded_msg_fmt").format(n=len(ensemble), path=path), self.T("info_done_title"),
            )
            self._log(f"📦  {self.T('ensemble_loaded_msg_fmt').format(n=len(ensemble), path=path)}")
        except Exception as e:
            tb.dialogs.Messagebox.show_error(str(e), self.T("err_load_ensemble_title"))

    def _get_dataset_cached(self, ticker, start, end, test_ratio=0.2, use_cache=True):
        cache_key = (ticker, start, end, test_ratio, use_cache)
        if self.dataset_cache is not None and self.dataset_cache[0] == cache_key:
            _, train_data, test_data = self.dataset_cache
            return train_data, test_data, ticker

        train_f, train_p, train_d, test_f, test_p, test_d = load_dataset(
            ticker, start, end, test_ratio=test_ratio, use_cache=use_cache
        )
        train_data = (train_f, train_p, train_d)
        test_data = (test_f, test_p, test_d)
        self.dataset_cache = (cache_key, train_data, test_data)
        return train_data, test_data, ticker

    # ------------------------------------------------------------ воркеры --
    # Примечание: подробные построчные сообщения в self._log(...) во время
    # обучения/бэктеста оставлены на русском языке независимо от self.lang —
    # их перевод не входит в эту правку (см. changelog в начале файла).
    # Заголовок статус-бара (self._set_status) переводится.

    def _train_worker(self, ticker, start, end, episodes, window_size, test_ratio, model_path,
                       n_seeds, base_seed, use_cache, max_short_frac, margin_call_frac):
        try:
            self._set_status(self.T("status_loading_data").format(ticker=ticker), "busy")
            self._log(f"⏳  Загружаю данные для {ticker} ({start} — {end or 'сегодня'})"
                       + (" [кэш выключен]" if not use_cache else "") + "...")
            (train_feat, train_prices, train_dates), (test_feat, test_prices, test_dates), _ = (
                self._get_dataset_cached(ticker, start, end, test_ratio=test_ratio, use_cache=use_cache)
            )
            self._log(f"📦  Train: {len(train_feat)} дней | Test: {len(test_feat)} дней")
            self._log(f"🧪  Сидов к обучению: {n_seeds} (базовый сид {base_seed})")
            if max_short_frac > 0:
                self._log(f"🩳  Шорты включены: доля шорта до {max_short_frac*100:.0f}%, "
                           f"margin call при net worth < {margin_call_frac*100:.0f}% от старта")

            if self.stop_flag.is_set():
                self._log("⏹  Остановлено во время загрузки данных — обучение не запущено.")
                self._set_status(self.T("status_stopped"), "muted")
                self.msg_queue.put(("done_train", None))
                return

            env_kwargs = self._build_env_kwargs(window_size, max_short_frac, margin_call_frac)
            train_env = TradingEnv(train_feat, train_prices, **env_kwargs)
            self.msg_queue.put(("progress_max", episodes * n_seeds))

            seed_histories = {}
            final_net_worths = {}
            agents_by_seed = {}
            global_step = 0

            self._set_status(self.T("status_training"), "running")
            for s in range(n_seeds):
                seed = base_seed + s
                agent = DQNAgent(state_dim=train_env.state_dim, n_actions=train_env.n_actions, seed=seed)
                nw_hist, rw_hist = [], []

                self._log(f"\n=== Сид {seed} ({s + 1}/{n_seeds}) ===")
                for episode in range(1, episodes + 1):
                    if self.stop_flag.is_set():
                        self._log("⏹  Обучение остановлено пользователем.")
                        break

                    state = train_env.reset()
                    done = False
                    total_reward = 0.0
                    losses = []

                    while not done:
                        if self.stop_flag.is_set():
                            break
                        action = agent.select_action(state, explore=True)
                        next_state, reward, done, info = train_env.step(action)
                        agent.remember(state, action, reward, next_state if next_state is not None else state, done)
                        loss = agent.learn()
                        if loss is not None:
                            losses.append(loss)
                        total_reward += reward
                        state = next_state if next_state is not None else state

                    agent.decay_epsilon()
                    nw_hist.append(train_env.net_worth)
                    rw_hist.append(total_reward)

                    profit_pct = (train_env.net_worth / train_env.initial_balance - 1) * 100
                    avg_loss = float(np.mean(losses)) if losses else None
                    loss_str = f"{avg_loss:.5f}" if avg_loss is not None else "—"

                    self._log(
                        f"[сид {seed}] Эпизод {episode:3d}/{episodes} | "
                        f"Net worth: {train_env.net_worth:10.2f} ({profit_pct:+6.2f}%) | "
                        f"Epsilon: {agent.epsilon:.3f} | Loss: {loss_str}"
                    )
                    global_step += 1
                    self.msg_queue.put(("progress", global_step))
                    self.msg_queue.put((
                        "live_stat",
                        (f"{seed} ({s + 1}/{n_seeds})", f"{train_env.net_worth:,.0f}", f"{agent.epsilon:.3f}"),
                    ))
                    seed_histories[seed] = (list(nw_hist), list(rw_hist))
                    current_best = max(final_net_worths.items(), key=lambda kv: kv[1])[0] if final_net_worths else seed
                    self.msg_queue.put((
                        "train_plot",
                        (dict(seed_histories), current_best, train_env.initial_balance),
                    ))

                final_net_worths[seed] = nw_hist[-1] if nw_hist else train_env.initial_balance
                agents_by_seed[seed] = agent

                if self.stop_flag.is_set():
                    break

            if not final_net_worths:
                raise RuntimeError("Обучение не выполнило ни одного эпизода (остановлено слишком рано).")

            best_seed = max(final_net_worths.items(), key=lambda kv: kv[1])[0]
            best_agent = agents_by_seed[best_seed]
            best_net_worth = final_net_worths[best_seed]

            self._log(f"\n🏆  Лучший сид: {best_seed} (net worth {best_net_worth:,.2f})")
            if len(final_net_worths) > 1:
                values = list(final_net_worths.values())
                self._log(f"📊  Net worth по сидам: mean={np.mean(values):,.2f}  std={np.std(values):,.2f}")

            os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
            common_meta = {
                "ticker": ticker, "start": start, "end": end,
                "window_size": window_size, "test_ratio": test_ratio,
                "episodes_trained": episodes, "n_seeds_tried": n_seeds,
                "max_short_frac": max_short_frac, "margin_call_frac": margin_call_frac,
            }
            best_agent.online_net.save(
                model_path,
                extra_meta={**common_meta, "seed": best_seed},
            )
            self._log(f"💾  Веса лучшего сида сохранены в {model_path}")

            self.agent = best_agent
            self.train_env = train_env

            if n_seeds > 1 and self.build_ensemble_var.get() and not self.stop_flag.is_set():
                self._log(f"\n🧩  Собираю ансамбль из {len(agents_by_seed)} сид(ов)...")
                seed_paths = []
                for seed, agent_s in agents_by_seed.items():
                    path = seed_model_path(model_path, seed)
                    agent_s.online_net.save(path, extra_meta={**common_meta, "seed": seed})
                    seed_paths.append(path)
                    self._log(f"  💾  Сид {seed}: веса сохранены в {path}")

                weights = [final_net_worths[seed] for seed in agents_by_seed.keys()]
                try:
                    ensemble = EnsembleQNetwork.from_paths(seed_paths, weights=weights)
                    manifest_path = self._ensemble_manifest_path_for(model_path)
                    ensemble.save_manifest(manifest_path)

                    self.ensemble = ensemble
                    self.ensemble_manifest_path = manifest_path

                    info_lines = ", ".join(
                        f"сид {m['seed']} (вес {m['weight']:.2f})" for m in ensemble.get_info()
                    )
                    self._log(f"🧩  Ансамбль из {len(ensemble)} сид(ов) собран и сохранён в {manifest_path}")
                    self.msg_queue.put((
                        "ensemble_status",
                        (f"Ensemble of {len(ensemble)} seed(s) ready: {info_lines}" if self.lang == "en"
                         else f"Ансамбль из {len(ensemble)} сид(ов) готов: {info_lines}"),
                    ))
                except Exception as e:
                    self._log(f"⚠️  Не удалось собрать ансамбль: {e}")
                    self.msg_queue.put(("ensemble_status", f"Не удалось собрать ансамбль: {e}"))
            elif n_seeds > 1:
                self._log("\nℹ️  Сборка ансамбля пропущена (чекбокс выключен или обучение остановлено).")

            self.msg_queue.put((
                "train_plot",
                (dict(seed_histories), best_seed, train_env.initial_balance),
            ))
            self.msg_queue.put((
                "train_stats",
                (list(final_net_worths.values()), best_seed, best_net_worth, train_env.initial_balance),
            ))

            self._set_status(self.T("status_training_done"), "muted")
            self.msg_queue.put(("done_train", None))

        except Exception as e:
            self._log("❌  ОШИБКА:\n" + traceback.format_exc())
            self.msg_queue.put(("error", str(e)))

    def _resolve_backtest_net(self, env: TradingEnv, model_path: str):
        use_ensemble = bool(self.use_ensemble_var.get())

        if use_ensemble and self.ensemble is not None:
            return self.ensemble, "DQN-ансамбль"

        if use_ensemble:
            manifest_path = self._ensemble_manifest_path_for(model_path)
            if os.path.exists(manifest_path):
                ensemble = EnsembleQNetwork.load_manifest(manifest_path)
                self.ensemble = ensemble
                self.ensemble_manifest_path = manifest_path
                self._log(f"📦  Найден и загружен ансамбль на диске: {manifest_path}")
                return ensemble, "DQN-ансамбль"

        if self.agent is not None:
            return self.agent.online_net, "DQN-агент"
        if self.loaded_net is not None:
            return self.loaded_net, "DQN-агент"

        net = QNetwork(input_dim=env.state_dim, output_dim=env.n_actions)
        net.load(model_path)
        self._log(f"📂  Модель загружена из {model_path}")
        return net, "DQN-агент"

    def _backtest_worker(self, ticker, start, end, episodes, window_size, test_ratio, model_path,
                          n_seeds, base_seed, use_cache, max_short_frac, margin_call_frac):
        try:
            self._set_status(self.T("status_loading_data").format(ticker=ticker), "busy")
            self._log(f"⏳  Запускаю бэктест для {ticker}...")
            _, (test_feat, test_prices, test_dates), _ = self._get_dataset_cached(
                ticker, start, end, test_ratio=test_ratio, use_cache=use_cache
            )

            env_kwargs = self._build_env_kwargs(window_size, max_short_frac, margin_call_frac)
            env = TradingEnv(test_feat, test_prices, **env_kwargs)

            if self.stop_flag.is_set():
                self._log("⏹  Остановлено во время загрузки данных — бэктест не запущен.")
                self._set_status(self.T("status_stopped"), "muted")
                self.msg_queue.put(("done_backtest", None))
                return

            net, agent_label = self._resolve_backtest_net(env, model_path)
            self._log(f"🎯  Бэктест использует: {self._curve_label(agent_label)}"
                       + (f" ({len(net)} сид(ов))" if isinstance(net, EnsembleQNetwork) else ""))

            agent_curve, agent_actions = run_backtest(env, net)
            agent_n_rebalances = env.n_rebalances

            if self.stop_flag.is_set():
                self._log("⏹  Бэктест остановлен пользователем (после расчёта кривой агента).")
                self._set_status(self.T("status_stopped"), "muted")
                self.msg_queue.put(("done_backtest", None))
                return

            hold_curve = buy_and_hold_curve(
                test_prices[window_size: window_size + len(agent_curve)], env.initial_balance
            )
            random_curve, _ = run_random_baseline(env, seed=0)
            ma_curve, _ = run_ma_crossover_baseline(env, test_prices)

            curves = {
                agent_label: agent_curve,
                "Buy & Hold": hold_curve,
                "Случайный агент": random_curve,
                "MA-crossover": ma_curve,
            }

            agent_metrics = compute_risk_metrics(agent_curve, n_rebalances=agent_n_rebalances)
            hold_metrics = compute_risk_metrics(hold_curve)
            random_metrics = compute_risk_metrics(random_curve)
            ma_metrics = compute_risk_metrics(ma_curve)
            all_metrics = {
                agent_label: agent_metrics, "Buy & Hold": hold_metrics,
                "Случайный агент": random_metrics, "MA-crossover": ma_metrics,
            }

            self._log(f"📅  Период теста: {test_dates[window_size].date()} — {test_dates[-1].date()}")
            for name, curve in curves.items():
                ret = (curve[-1] / env.initial_balance - 1) * 100
                self._log(f"  {self._curve_label(name):18s}: {curve[-1]:10.2f}  ({ret:+6.2f}%)  "
                          f"Sharpe={all_metrics[name]['sharpe_ratio']:.2f}")

            unique, counts = np.unique(agent_actions, return_counts=True)
            for a, c in zip(unique, counts):
                self._log(f"  {env.action_names[a]:6s}: {c} ({c / len(agent_actions) * 100:.1f}%)")

            sanity_warning = None
            if agent_metrics["sharpe_ratio"] <= random_metrics["sharpe_ratio"]:
                label_disp = self._curve_label(agent_label)
                sanity_warning = (
                    f"{label_disp} did not beat the random policy on Sharpe ratio — "
                    "training may not have converged or there isn't enough signal in the data."
                    if self.lang == "en" else
                    f"{label_disp} не превзошёл случайную политику по Sharpe ratio — "
                    "возможно, обучение не сошлось или сигнала в данных недостаточно."
                )
                self._log(f"⚠️  {sanity_warning}")

            comparison_lines = [
                f"{self._curve_label('Buy & Hold')} {hold_metrics['annualized_return']*100:+.1f}% (Sharpe {hold_metrics['sharpe_ratio']:.2f})",
                f"{self._curve_label('Случайный агент')} {random_metrics['annualized_return']*100:+.1f}% (Sharpe {random_metrics['sharpe_ratio']:.2f})",
                f"{self._curve_label('MA-crossover')} {ma_metrics['annualized_return']*100:+.1f}% (Sharpe {ma_metrics['sharpe_ratio']:.2f})",
            ]

            self.msg_queue.put(("backtest_plot", (curves, agent_actions, agent_label, env.action_names)))
            self.msg_queue.put(("backtest_stats", (agent_metrics, agent_curve, comparison_lines, sanity_warning)))
            self._set_status(self.T("status_backtest_done"), "muted")
            self.msg_queue.put(("done_backtest", None))

        except Exception as e:
            self._log("❌  ОШИБКА:\n" + traceback.format_exc())
            self.msg_queue.put(("error", str(e)))


def main():
    app = TradingAgentGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
