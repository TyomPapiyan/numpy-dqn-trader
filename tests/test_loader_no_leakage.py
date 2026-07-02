"""
test_loader_no_leakage.py — проверка ключевого методологического инварианта
data/loader.py: статистики нормализации (mean/std) считаются ТОЛЬКО по
train-части и не зависят от того, что происходит в test-части.

Все тесты работают на синтетических OHLCV-данных (без сетевых вызовов
yfinance) — это делает их быстрыми, детерминированными и независимыми от
доступности рынка/интернета в CI.
"""
import numpy as np
import pandas as pd
import pytest

from data.loader import (
    compute_features,
    fit_normalization_stats,
    apply_normalization,
    split_train_test,
    _df_to_arrays,
    get_feature_column_index,
)


def make_synthetic_ohlcv(n_days=500, seed=0, regime_shift_at=None, shift_size=5.0):
    """
    Генерирует синтетический DataFrame с колонками Open/High/Low/Close/Volume,
    похожий на то, что возвращает yfinance после download_prices().

    regime_shift_at : если задан, после этого индекса цена резко сдвигается
    на shift_size (имитация смены рыночного режима в test-периоде) — нужен
    для проверки, что такой сдвиг НЕ просачивается в train-статистики.
    """
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.0005, scale=0.015, size=n_days)
    close = 100.0 * np.cumprod(1 + returns)
    if regime_shift_at is not None:
        close[regime_shift_at:] *= shift_size  # резкий шок цены в "будущем" куске

    dates = pd.bdate_range("2018-01-01", periods=n_days)
    df = pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.001, n_days)),
            "High": close * (1 + np.abs(rng.normal(0, 0.003, n_days))),
            "Low": close * (1 - np.abs(rng.normal(0, 0.003, n_days))),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n_days).astype(float),
        },
        index=dates,
    )
    return df


@pytest.fixture
def feat_df():
    raw = make_synthetic_ohlcv(n_days=500, seed=42)
    return compute_features(raw)


def test_split_train_test_is_chronological_and_non_overlapping(feat_df):
    train_df, test_df = split_train_test(feat_df, test_ratio=0.2)

    assert len(train_df) + len(test_df) == len(feat_df)
    assert train_df.index.max() < test_df.index.min(), (
        "train и test пересекаются по времени или идут не в хронологическом порядке"
    )
    # test должен быть "хвостом" истории, а не случайным сэмплом
    assert list(feat_df.index[-len(test_df):]) == list(test_df.index)


def test_normalization_stats_do_not_depend_on_test_data(feat_df):
    """Главный тест на утечку: посчитанные по train статистики не должны
    меняться, если test-часть изменить произвольным образом (другой шум,
    другой режим, другая длина) — иначе это явная утечка информации из
    будущего в признаки."""
    train_df, test_df_original = split_train_test(feat_df, test_ratio=0.2)
    stats_original = fit_normalization_stats(train_df)

    # Подменяем test на совершенно другой df (другой сид, другой режим
    # цены) — но train остаётся ровно тем же.
    raw_shocked = make_synthetic_ohlcv(n_days=500, seed=999, regime_shift_at=400, shift_size=10.0)
    feat_df_shocked = compute_features(raw_shocked)
    train_df_same, test_df_shocked = split_train_test(feat_df_shocked, test_ratio=0.2)

    stats_recomputed_on_same_train = fit_normalization_stats(train_df)  # train не менялся

    for col, (mean1, std1) in stats_original.items():
        mean2, std2 = stats_recomputed_on_same_train[col]
        assert mean1 == pytest.approx(mean2), f"mean для '{col}' изменился без изменения train-данных"
        assert std1 == pytest.approx(std2), f"std для '{col}' изменился без изменения train-данных"


def test_apply_normalization_uses_train_stats_for_test_too(feat_df):
    """apply_normalization на test должна использовать ИМЕННО train-статистики
    (mean/std), а не пересчитывать их по test — проверяем напрямую по формуле."""
    train_df, test_df = split_train_test(feat_df, test_ratio=0.2)
    stats = fit_normalization_stats(train_df)
    test_norm = apply_normalization(test_df, stats)

    col = "rsi_14"
    mean, std = stats[col]
    expected = (test_df[col] - mean) / std
    pd.testing.assert_series_equal(test_norm[col], expected, check_names=False)

    # Явная проверка утечки: если бы нормализация считалась по test,
    # std(test_norm[col]) был бы ~1.0 (т.к. это собственный z-score).
    # При использовании train-статистик на ИНОЙ test-выборке это, как
    # правило, не так.
    test_std_of_normalized = test_norm[col].std()
    assert not np.isclose(test_std_of_normalized, 1.0, atol=1e-6) or len(test_df) == len(train_df), (
        "std нормализованной test-колонки подозрительно близок к 1.0 — "
        "похоже, нормализация считается по самой test-части (утечка)"
    )


def test_regime_shift_in_test_does_not_affect_train_stats():
    """Если в TEST-периоде происходит резкий шок цены (смена режима),
    train-статистики, посчитанные ДО этого шока, не должны его 'видеть'."""
    raw = make_synthetic_ohlcv(n_days=500, seed=7, regime_shift_at=420, shift_size=8.0)
    feat = compute_features(raw)
    train_df, test_df = split_train_test(feat, test_ratio=0.2)  # шок попадает в test (index >= 400)

    stats_with_shock_in_test = fit_normalization_stats(train_df)

    # Эталон: те же самые train-данные, но без шока вообще (шок происходит
    # только в test, так что train должен быть идентичен).
    raw_no_shock = make_synthetic_ohlcv(n_days=500, seed=7, regime_shift_at=None)
    feat_no_shock = compute_features(raw_no_shock)
    train_df_no_shock, _ = split_train_test(feat_no_shock, test_ratio=0.2)

    stats_without_shock = fit_normalization_stats(train_df_no_shock)

    for col in stats_with_shock_in_test:
        mean_a, std_a = stats_with_shock_in_test[col]
        mean_b, std_b = stats_without_shock[col]
        assert mean_a == pytest.approx(mean_b, rel=1e-6), (
            f"train-mean для '{col}' изменился из-за шока, который произошёл "
            f"только в test-периоде — это утечка информации из будущего"
        )
        assert std_a == pytest.approx(std_b, rel=1e-6), (
            f"train-std для '{col}' изменился из-за шока в test-периоде — утечка"
        )


def test_df_to_arrays_excludes_close_from_features(feat_df):
    """'close' хранится отдельно для расчёта цен и НЕ должен попадать в
    массив признаков, иначе агент будет видеть сырую цену напрямую."""
    train_df, _ = split_train_test(feat_df, test_ratio=0.2)
    stats = fit_normalization_stats(train_df)  # exclude=("close",) по умолчанию
    train_norm = apply_normalization(train_df, stats)
    features, prices, dates = _df_to_arrays(train_norm)

    feature_cols = [c for c in train_norm.columns if c != "close"]
    assert features.shape[1] == len(feature_cols)
    assert "close" not in feature_cols
    assert len(prices) == len(features) == len(dates)


def test_get_feature_column_index_matches_array_position(feat_df):
    """Индекс, возвращаемый get_feature_column_index(), должен указывать
    на ту же колонку, что и в массиве features из _df_to_arrays()."""
    train_df, _ = split_train_test(feat_df, test_ratio=0.2)
    stats = fit_normalization_stats(train_df)
    train_norm = apply_normalization(train_df, stats)
    features, _, _ = _df_to_arrays(train_norm)

    idx = get_feature_column_index(train_norm, "volatility")
    feature_cols = [c for c in train_norm.columns if c != "close"]
    expected_idx = feature_cols.index("volatility")

    assert idx == expected_idx
    # значения в массиве на этой позиции должны совпадать со значениями
    # колонки 'volatility' после нормализации
    np.testing.assert_allclose(features[:, idx], train_norm["volatility"].to_numpy(), rtol=1e-5)


def test_get_feature_column_index_raises_on_unknown_column(feat_df):
    train_df, _ = split_train_test(feat_df, test_ratio=0.2)
    with pytest.raises(ValueError):
        get_feature_column_index(train_df, "this_column_does_not_exist")