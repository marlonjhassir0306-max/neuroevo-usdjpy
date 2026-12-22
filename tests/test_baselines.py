"""Tests de las referencias (Fase 2.3)."""

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import fixed_decisions, run_backtest
from neuroevo.baselines import buy_and_hold, ema, ema_cross, random_agents


def make_candles(mids) -> pd.DataFrame:
    index = pd.date_range("2015-01-05 10:00", periods=len(mids), freq="30min", tz="UTC")
    bid = np.asarray(mids, dtype=float) - 0.0015
    return pd.DataFrame({"bid_open": bid, "ask_open": bid + 0.003,
                         "bid_close": bid, "ask_close": bid + 0.003}, index=index)


def walk(count: int, seed: int = 0) -> np.ndarray:
    return 150 + np.cumsum(np.random.default_rng(seed).normal(0, 0.05, count))


def test_buy_and_hold_trades_once() -> None:
    candles = make_candles([150.0, 150.0, 151.0, 152.0])
    trades = run_backtest(candles, fixed_decisions(buy_and_hold(4))).trades
    assert trades["side"].tolist() == [1]
    assert trades["pips"].tolist() == pytest.approx([200 - 0.7])


def test_ema_by_hand() -> None:
    # Con span 3 el peso es 0.5: 10 → (10 + 14)/2 = 12 → (12 + 20)/2 = 16.
    assert ema(pd.Series([10.0, 14.0, 20.0]), 3).tolist() == [10.0, 12.0, 16.0]


def test_ema_cross_follows_the_trend() -> None:
    path = np.concatenate([np.linspace(150, 160, 100), np.linspace(160, 150, 100)])
    targets = ema_cross(make_candles(path), 5, 20)
    assert (targets[:19] == 0).all()  # aún no hay media lenta
    assert (targets[19:100] == 1).all()
    assert (targets[-60:] == -1).all()


def test_ema_cross_does_not_use_the_future() -> None:
    path, cut = walk(300), 200
    changed = path.copy()
    changed[cut:] += 5.0
    before, after = (ema_cross(make_candles(p), 5, 20) for p in (path, changed))
    assert (before[:cut] == after[:cut]).all()
    assert (before[cut:] != after[cut:]).any()


def test_ema_cross_continues_from_history() -> None:
    candles = make_candles(walk(300))
    whole = ema_cross(candles, 5, 20)
    second_half = ema_cross(candles[150:], 5, 20, history=candles[:150])
    assert (whole[150:] == second_half).all()
    with pytest.raises(ValueError, match="historia"):
        ema_cross(candles[150:], 5, 20, history=candles)


def test_random_agents_are_reproducible_and_independent() -> None:
    group = random_agents(500, range(0, 10), 48, seed=42)
    assert (group == random_agents(500, range(0, 10), 48, seed=42)).all()
    assert (group[:, 7] == random_agents(500, range(7, 8), 48, seed=42)[:, 0]).all()
    assert (group != random_agents(500, range(0, 10), 48, seed=43)).any()
    assert (group[:, 0] != group[:, 1]).any()


@pytest.mark.parametrize("hold", [1, 48])
def test_random_agents_hold_as_long_as_asked(hold: int) -> None:
    targets = random_agents(20_000, range(20), hold, seed=0)
    # Un sorteo cambia la posición 2 de cada 3 veces.
    changes = (np.diff(targets, axis=0) != 0).mean()
    assert changes == pytest.approx(2 / 3 / hold, rel=0.05)
    for side in (-1, 0, 1):
        assert (targets == side).mean() == pytest.approx(1 / 3, abs=0.03)
