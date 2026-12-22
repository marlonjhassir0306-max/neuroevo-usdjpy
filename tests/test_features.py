"""Tests de las entradas de la red (Fase 3.1)."""

import numpy as np
import pandas as pd
import pytest

from neuroevo.features import (
    LIMIT, N_INPUTS, PRICE_INPUTS, WARMUP, ema, price_features, rma, rsi, state_features,
    true_range,
)

HALF_SPREAD = 0.0015
COUNT = WARMUP + 300


def make_candles(count: int = COUNT, seed: int = 0) -> pd.DataFrame:
    """Caminata aleatoria con OHLC coherente y spread fijo."""
    rng = np.random.default_rng(seed)
    close = 150 + np.cumsum(rng.normal(0, 0.05, count))
    open_ = np.concatenate([[150.0], close[:-1]]) + rng.normal(0, 0.005, count)
    high = np.maximum(open_, close) + rng.exponential(0.02, count)
    low = np.minimum(open_, close) - rng.exponential(0.02, count)
    index = pd.date_range("2015-01-05", periods=count, freq="30min", tz="UTC")
    prices = {"open": open_, "high": high, "low": low, "close": close}
    return pd.DataFrame(
        {f"{side}_{name}": values + shift
         for side, shift in (("bid", -HALF_SPREAD), ("ask", HALF_SPREAD))
         for name, values in prices.items()},
        index=index)


def column(features, name: str) -> np.ndarray:
    return features.values[:, PRICE_INPUTS.index(name)]


# --- Indicadores, a mano ---

def test_ema_by_hand() -> None:
    # Con span 3 el peso es 0.5: 10 → (10 + 14)/2 = 12 → (12 + 20)/2 = 16.
    assert ema(pd.Series([10.0, 14.0, 20.0]), 3).tolist() == [10.0, 12.0, 16.0]


def test_rma_by_hand() -> None:
    # Con length 4 el peso es 0.25: 10 → 10 + 0.25·4 = 11 → 11 + 0.25·8 = 13.
    assert rma(pd.Series([10.0, 14.0, 19.0]), 4).tolist() == [10.0, 11.0, 13.0]


def test_true_range_counts_the_gap() -> None:
    high, low = pd.Series([10.0, 15.0, 9.0]), pd.Series([8.0, 14.0, 8.0])
    close = pd.Series([9.0, 14.5, 8.5])
    # 10−8; salto hacia arriba: 15−9; salto hacia abajo: 14.5−8.
    assert true_range(high, low, close).tolist() == [2.0, 6.0, 6.5]


def test_rsi_by_hand() -> None:
    # Cambios 0, +4, −2 con length 2. Subidas: 0, 2, 1. Bajadas: 0, 0, 1.
    assert rsi(pd.Series([10.0, 14.0, 12.0]), 2).tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert rsi(pd.Series([10.0, 9.0, 8.0]), 2).iloc[-1] == -1.0
    assert (rsi(pd.Series([10.0] * 5), 2) == 0).all()


# --- Entradas 1–14 ---

def pine_style(candles: pd.DataFrame) -> dict[str, float]:
    """Entradas de la última vela, vela a vela y arrancando con medias simples.

    Es una segunda implementación, escrita como se haría en Pine, con otro arranque.
    """
    mid = {n: ((candles[f"bid_{n}"] + candles[f"ask_{n}"]) / 2).tolist()
           for n in ("high", "low", "close")}
    high, low, close = mid["high"], mid["low"], mid["close"]
    ranges = [high[0] - low[0]] + [
        max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        for i in range(1, len(close))]
    ups = [max(b - a, 0.0) for a, b in zip(close, close[1:])]
    downs = [max(a - b, 0.0) for a, b in zip(close, close[1:])]

    def smooth(data: list[float], length: int, weight: float) -> float:
        value = sum(data[:length]) / length
        for x in data[length:]:
            value = weight * x + (1 - weight) * value
        return value

    atr = smooth(ranges, 14, 1 / 14)
    up, down = smooth(ups, 14, 1 / 14), smooth(downs, 14, 1 / 14)
    expected = {f"change_{k}": (close[-1 - k] - close[-2 - k]) / atr * 1.5 for k in range(8)}
    expected["ema20_distance"] = (close[-1] - smooth(close, 20, 2 / 21)) / atr / 1.5
    expected["ema50_distance"] = (close[-1] - smooth(close, 50, 2 / 51)) / atr / 2.5
    expected["atr_ratio"] = (atr / smooth(ranges, 100, 1 / 100) - 1) * 5
    expected["rsi"] = (100 - 100 / (1 + up / down) - 50) / 50 * 4
    return expected


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_a_candle_by_candle_implementation(seed: int) -> None:
    candles = make_candles(WARMUP + 1, seed)
    features = price_features(candles, 30)
    for name, value in pine_style(candles).items():
        assert column(features, name)[-1] == pytest.approx(value, abs=0.01), name


def test_change_by_hand() -> None:
    # La vela sube 0.06 con un ATR de 0.11: medio ATR (0.55), por el factor 1.5.
    candles = make_candles()
    features = price_features(candles, 30)
    change = candles["bid_close"].iloc[-1] - candles["bid_close"].iloc[-2]
    expected = change / (features.atr_pips[-1] * 0.01) * 1.5
    assert column(features, "change_0")[-1] == pytest.approx(expected)
    assert column(features, "change_3")[-1] == pytest.approx(
        column(features, "change_0")[-4] * features.atr_pips[-4] / features.atr_pips[-1])


def test_future_candles_do_not_change_the_past() -> None:
    candles, cut = make_candles(), WARMUP + 150
    changed = candles.copy()
    changed.iloc[cut:] += np.random.default_rng(9).normal(3, 1, (COUNT - cut, 1))
    before, after = price_features(candles, 30), price_features(changed, 30)
    assert np.array_equal(before.values[:cut], after.values[:cut], equal_nan=True)
    assert (before.atr_pips[:cut] == after.atr_pips[:cut]).all()
    assert (before.values[cut:, :12] != after.values[cut:, :12]).any()


def test_features_do_not_depend_on_the_price_level() -> None:
    candles = make_candles()
    original, doubled = price_features(candles, 30), price_features(candles * 2, 30)
    assert doubled.values[WARMUP:] == pytest.approx(original.values[WARMUP:], abs=1e-9)
    assert doubled.atr_pips == pytest.approx(2 * original.atr_pips)


def test_history_gives_the_same_as_the_whole_series() -> None:
    candles, cut = make_candles(), WARMUP + 50
    whole = price_features(candles, 30)
    part = price_features(candles[cut:], 30, history=candles[:cut])
    assert (part.values == whole.values[cut:]).all()
    assert (part.atr_pips == whole.atr_pips[cut:]).all()
    with pytest.raises(ValueError, match="historia"):
        price_features(candles[cut:], 30, history=candles)


def test_warmup_has_no_values() -> None:
    features = price_features(make_candles(), 30)
    assert np.isnan(features.values[:WARMUP]).all()
    assert np.isfinite(features.values[WARMUP:]).all()


@pytest.mark.parametrize("day", ["2015-02-04", "2015-07-08"])
def test_hour_is_new_york_at_the_close(day: str) -> None:
    candles = make_candles(WARMUP + 200)
    # La última vela empieza a las 11:30 de Nueva York y cierra a las 12:00.
    end = pd.Timestamp(f"{day} 11:30", tz="America/New_York").tz_convert("UTC")
    candles.index = pd.date_range(end=end, periods=len(candles), freq="30min")
    features = price_features(candles, 30)
    assert column(features, "hour_sin")[-1] == pytest.approx(0.0, abs=1e-12)
    assert column(features, "hour_cos")[-1] == pytest.approx(-1.0)
    # Seis horas antes: 6:00 → un cuarto de vuelta.
    assert column(features, "hour_sin")[-13] == pytest.approx(1.0)


def test_extreme_move_is_limited() -> None:
    candles = make_candles()
    candles.iloc[-1] -= 30.0
    features = price_features(candles, 30)
    assert column(features, "change_0")[-1] == -LIMIT
    assert np.abs(features.values[WARMUP:]).max() <= LIMIT


# --- Entradas 15–16 ---

def test_state_features_by_hand() -> None:
    # +33 pips con ATR de 11: 3 ATR, que tras dividir por 3 es 1.
    table = state_features(np.array([1, 0, -1]), np.array([33.0, 0.0, -1000.0]), 11.0)
    assert table.tolist() == [[1, pytest.approx(1.0)], [0, 0], [-1, -LIMIT]]
    assert len(PRICE_INPUTS) + table.shape[1] == N_INPUTS == 16
