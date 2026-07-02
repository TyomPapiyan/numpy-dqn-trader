"""
loader.py — загрузка исторических данных и подготовка признаков (v4).
История изменений:
v3: см. предыдущую версию (контекст рынка SPY/VIX, get_feature_column_index).
v4:
  6. Фикс под новые версии yfinance: df.columns иногда приходит как
     MultiIndex (Ticker, Field) даже для одного тикера — приводим к
     плоскому Index сразу после загрузки, иначе df["Close"] падает или
     возвращает не то, что ожидается.
  7. Локальный кэш сырых цен на диске (data/raw/*.parquet), чтобы не
     дёргать yfinance на каждый запуск train.py/backtest.py/GUI — это
     быстрее и не упирается в rate limit при экспериментах. Кэш
     инвалидируется, если запрошенный диапазон дат выходит за пределы
     закэшированного, либо если файлу больше cache_max_age_days дней.
"""
import os
import time
import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")


# ----------------------------------------------------------------------------
# Загрузка сырых цен
# ----------------------------------------------------------------------------
def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance иногда возвращает MultiIndex колонки (Ticker, Field) даже
    для одного тикера (зависит от версии библиотеки). Приводим к плоским
    именам колонок ('Close', 'Volume', ...), чтобы остальной код не падал."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def _cache_path(ticker: str) -> str:
    safe_ticker = ticker.replace("/", "_").replace("^", "_")
    return os.path.join(CACHE_DIR, f"{safe_ticker}.parquet")


def _load_from_cache(ticker: str, start: str, end: str, max_age_days: float):
    path = _cache_path(ticker)
    if not os.path.exists(path):
        return None
    age_days = (time.time() - os.path.getmtime(path)) / 86400.0
    if age_days > max_age_days:
        return None
    try:
        cached = pd.read_parquet(path)
    except Exception:
        return None
    if cached.empty:
        return None
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else cached.index.max()
    # Кэш валиден, только если полностью покрывает запрошенный диапазон.
    if cached.index.min() > start_ts or cached.index.max() < end_ts:
        return None
    return cached.loc[(cached.index >= start_ts) & (cached.index <= end_ts)]


def download_prices(
    ticker: str,
    start: str,
    end: str = None,
    use_cache: bool = True,
    cache_max_age_days: float = 1.0,
) -> pd.DataFrame:
    """
    Грузит OHLCV для тикера. По умолчанию использует локальный parquet-кэш
    (data/raw/<ticker>.parquet), чтобы не дёргать yfinance повторно при
    каждом запуске обучения/бэктеста/GUI в рамках одного дня.
    use_cache=False форсирует свежую загрузку (например, для финального
    прогона перед публикацией результатов).
    """
    if use_cache:
        cached = _load_from_cache(ticker, start, end, cache_max_age_days)
        if cached is not None:
            return cached

    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    df = _normalize_columns(df)
    if df.empty:
        raise ValueError(f"Не удалось загрузить данные для тикера '{ticker}'")
    df = df.dropna()

    if use_cache:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            df.to_parquet(_cache_path(ticker))
        except Exception as e:
            print(f"⚠️  Не удалось закэшировать {ticker}: {e}")

    return df


# ----------------------------------------------------------------------------
# Индикаторы
# ----------------------------------------------------------------------------
def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi / 100.0


def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line / close, signal_line / close, hist / close


def _bollinger(close: pd.Series, window=20, n_std=2):
    ma = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = ma + n_std * std
    lower = ma - n_std * std
    percent_b = (close - lower) / (upper - lower + 1e-8)
    bandwidth = (upper - lower) / (ma + 1e-8)
    return percent_b, bandwidth


def _obv_momentum(close: pd.Series, volume: pd.Series, window=10) -> pd.Series:
    direction = np.sign(close.diff().fillna(0))
    obv = (direction * volume).cumsum()
    obv_change = obv.diff(window)
    avg_volume = volume.rolling(window).mean()
    return obv_change / (avg_volume * window + 1e-8)


def compute_features(df: pd.DataFrame, ma_windows=(5, 10, 20), vol_window=10) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["Close"]
    volume = df["Volume"]

    out["return"] = close.pct_change()
    for w in ma_windows:
        out[f"ma_{w}"] = close.rolling(w).mean() / close - 1.0
    out["volatility"] = out["return"].rolling(vol_window).std()
    out["volume_change"] = volume.pct_change()

    out["rsi_14"] = _rsi(close, period=14)
    macd_line, signal_line, hist = _macd(close)
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = hist

    percent_b, bandwidth = _bollinger(close, window=20, n_std=2)
    out["bb_percent_b"] = percent_b
    out["bb_bandwidth"] = bandwidth

    out["volume_rel"] = volume / (volume.rolling(20).mean() + 1e-8) - 1.0
    out["obv_momentum"] = _obv_momentum(close, volume, window=vol_window)

    out["close"] = close  # хранится отдельно, в признаки не идёт
    out = out.dropna()
    return out


# ----------------------------------------------------------------------------
# Рыночный контекст: индекс (SPY) + VIX
# ----------------------------------------------------------------------------
def _load_market_context(start: str, end: str = None, index_ticker: str = "SPY",
                          vix_ticker: str = "^VIX") -> pd.DataFrame:
    ctx = pd.DataFrame()
    index_df = download_prices(index_ticker, start, end)
    ctx["mkt_return"] = index_df["Close"].pct_change()
    ctx["mkt_ma_10"] = index_df["Close"].rolling(10).mean() / index_df["Close"] - 1.0
    try:
        vix_df = download_prices(vix_ticker, start, end)
        ctx["vix_level"] = vix_df["Close"] / 100.0
        ctx["vix_change"] = vix_df["Close"].pct_change()
    except Exception as e:
        print(f"⚠️  VIX недоступен ({e}), заполняю нулями")
        ctx["vix_level"] = 0.0
        ctx["vix_change"] = 0.0
    return ctx.dropna()


def compute_features_with_context(df: pd.DataFrame, start: str, end: str = None,
                                   ma_windows=(5, 10, 20), vol_window=10) -> pd.DataFrame:
    out = compute_features(df, ma_windows=ma_windows, vol_window=vol_window)
    ctx = _load_market_context(start, end)
    merged = out.join(ctx, how="inner")
    return merged.dropna()


# ----------------------------------------------------------------------------
# Нормализация без утечки
# ----------------------------------------------------------------------------
def fit_normalization_stats(train_feat_df: pd.DataFrame, exclude=("close",)) -> dict:
    cols = [c for c in train_feat_df.columns if c not in exclude]
    stats = {}
    for c in cols:
        mean, std = train_feat_df[c].mean(), train_feat_df[c].std()
        stats[c] = (mean, std if std > 1e-8 else 1.0)
    return stats


def apply_normalization(feat_df: pd.DataFrame, stats: dict, exclude=("close",)) -> pd.DataFrame:
    norm_df = feat_df.copy()
    for c, (mean, std) in stats.items():
        if c in norm_df.columns:
            norm_df[c] = (norm_df[c] - mean) / std
    return norm_df


# ----------------------------------------------------------------------------
# Train/test split + сборка датасета без утечки
# ----------------------------------------------------------------------------
def split_train_test(feat_df: pd.DataFrame, test_ratio: float = 0.2):
    split_idx = int(len(feat_df) * (1 - test_ratio))
    return feat_df.iloc[:split_idx], feat_df.iloc[split_idx:]


def _df_to_arrays(feat_df: pd.DataFrame):
    feature_cols = [c for c in feat_df.columns if c != "close"]
    features = feat_df[feature_cols].to_numpy(dtype=np.float32)
    prices = feat_df["close"].to_numpy(dtype=np.float32)
    dates = feat_df.index
    return features, prices, dates


def get_feature_column_index(feat_df: pd.DataFrame, column_name: str) -> int:
    feature_cols = [c for c in feat_df.columns if c != "close"]
    if column_name not in feature_cols:
        raise ValueError(f"Колонка '{column_name}' не найдена среди признаков: {feature_cols}")
    return feature_cols.index(column_name)


def load_dataset(ticker: str, start: str, end: str = None, test_ratio: float = 0.2,
                  use_cache: bool = True):
    raw = download_prices(ticker, start, end, use_cache=use_cache)
    feat_df = compute_features(raw)
    train_df, test_df = split_train_test(feat_df, test_ratio=test_ratio)
    stats = fit_normalization_stats(train_df)
    train_norm = apply_normalization(train_df, stats)
    test_norm = apply_normalization(test_df, stats)
    train_features, train_prices, train_dates = _df_to_arrays(train_norm)
    test_features, test_prices, test_dates = _df_to_arrays(test_norm)
    return train_features, train_prices, train_dates, test_features, test_prices, test_dates


def load_dataset_with_context(ticker: str, start: str, end: str = None, test_ratio: float = 0.2,
                               use_cache: bool = True):
    raw = download_prices(ticker, start, end, use_cache=use_cache)
    feat_df = compute_features_with_context(raw, start, end)
    train_df, test_df = split_train_test(feat_df, test_ratio=test_ratio)
    stats = fit_normalization_stats(train_df)
    train_norm = apply_normalization(train_df, stats)
    test_norm = apply_normalization(test_df, stats)
    train_features, train_prices, train_dates = _df_to_arrays(train_norm)
    test_features, test_prices, test_dates = _df_to_arrays(test_norm)
    return train_features, train_prices, train_dates, test_features, test_prices, test_dates


# ----------------------------------------------------------------------------
# Мультитикерная загрузка
# ----------------------------------------------------------------------------
def load_multi_ticker_datasets(tickers, start: str, end: str = None, test_ratio: float = 0.2,
                                with_context: bool = False, use_cache: bool = True):
    loader_fn = load_dataset_with_context if with_context else load_dataset
    datasets = {}
    for ticker in tickers:
        try:
            train_f, train_p, train_d, test_f, test_p, test_d = loader_fn(
                ticker, start, end, test_ratio=test_ratio, use_cache=use_cache
            )
            datasets[ticker] = {
                "train": (train_f, train_p, train_d),
                "test": (test_f, test_p, test_d),
            }
        except Exception as e:
            print(f"⚠️  Пропускаю {ticker}: {e}")
    if not datasets:
        raise ValueError("Не удалось загрузить ни один тикер из списка")
    return datasets


class MultiTickerSampler:
    def __init__(self, datasets: dict, seed: int = 42):
        self.datasets = datasets
        self.tickers = list(datasets.keys())
        self.rng = np.random.default_rng(seed)

    def sample_train(self):
        ticker = self.rng.choice(self.tickers)
        return ticker, self.datasets[ticker]["train"]

    def get_test(self, ticker: str):
        return self.datasets[ticker]["test"]


if __name__ == "__main__":
    train_f, train_p, train_d, test_f, test_p, test_d = load_dataset("AAPL", start="2018-01-01")
    print(f"Train: {len(train_f)} дней, {train_f.shape[1]} признаков ({train_d[0].date()} — {train_d[-1].date()})")
    print(f"Test:  {len(test_f)} дней ({test_d[0].date()} — {test_d[-1].date()})")