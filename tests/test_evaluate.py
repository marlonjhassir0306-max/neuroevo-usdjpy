"""Tests de las métricas (Fase 2.3)."""

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import fixed_decisions, run_backtest
from neuroevo.evaluate import (
    daily_returns, gate, market_return, max_drawdown, percentile_rank, sharpe, shifted_decisions,
    summarize, tide_and_skill, trading_day,
)


def make_candles(mids, freq: str = "30min", spread: float = 0.0) -> pd.DataFrame:
    """Velas que abren y cierran en el mismo precio; la siguiente abre donde toque."""
    index = pd.date_range("2015-01-05 10:00", periods=len(mids), freq=freq, tz="UTC")
    bid = np.asarray(mids, dtype=float)
    return pd.DataFrame({"bid_open": bid, "ask_open": bid + spread,
                         "bid_close": bid, "ask_close": bid + spread}, index=index)


def test_max_drawdown_by_hand() -> None:
    equity = np.array([[1.00, 0.98], [1.06, 0.95], [1.01, 0.97], [1.08, 0.99]])
    # El segundo agente nunca superó el capital inicial: se mide desde 1.
    assert max_drawdown(equity) == pytest.approx([0.05, 0.05])


def test_sharpe_by_hand() -> None:
    returns = np.array([[0.01], [0.03], [-0.01], [0.01]])  # media 0.01, σ 0.01633
    value, error = sharpe(returns)
    assert value[0] == pytest.approx(0.01 / np.sqrt(0.0008 / 3) * np.sqrt(252))
    assert error[0] == pytest.approx(np.sqrt((1 + 0.375 / 2) / 4) * np.sqrt(252))


def test_sharpe_error_matches_simulation() -> None:
    # 2000 estrategias sin ventaja durante 2 años: el Sharpe se dispersa ±0.7.
    returns = np.random.default_rng(0).normal(0, 0.006, (504, 2000))
    value, error = sharpe(returns)
    assert value.std() == pytest.approx(error.mean(), rel=0.05)
    assert error.mean() == pytest.approx(0.71, abs=0.01)
    assert (value > 0.5).mean() == pytest.approx(0.24, abs=0.03)


@pytest.mark.parametrize("sunday", ["2015-01-11", "2015-07-12"])
def test_day_changes_at_five_pm_new_york(sunday: str) -> None:
    start = pd.Timestamp(sunday, tz="America/New_York")
    times = [start + pd.DateOffset(hours=17), start + pd.DateOffset(days=1, hours=16, minutes=30),
             start + pd.DateOffset(days=1, hours=17)]
    days = trading_day(pd.DatetimeIndex(times).tz_convert("UTC"))
    assert days.day_name().tolist() == ["Monday", "Monday", "Tuesday"]


def test_daily_returns_add_up_to_the_total() -> None:
    index = pd.date_range("2015-01-05 10:00", periods=5, freq="12h", tz="UTC")
    # Días de mercado: lunes, lunes 22:00 UTC = martes, martes, miércoles, miércoles.
    equity = np.array([[1.01], [1.03], [1.02], [1.02], [1.05]])
    assert daily_returns(equity, index)[:, 0] == pytest.approx([0.01, 0.01, 0.03])


def test_summary_by_hand() -> None:
    # Con deslizamiento de 0.2 por lado: +9.6 pips y luego −5.4 pips.
    candles = make_candles([100.0, 100.0, 100.1, 100.1, 100.05, 100.05])
    result = run_backtest(candles, fixed_decisions([1, 0, 1, 0, 0, 0]))
    row = summarize(result, candles.index).iloc[0]
    assert row["net_pips"] == pytest.approx(4.2)
    assert row["net_return"] == pytest.approx(0.096 / 100.002 - 0.054 / 100.102)
    assert row["profit_factor"] == pytest.approx((0.096 / 100.002) / (0.054 / 100.102))
    assert row["win_rate"] == 0.5
    assert row["trades"] == 2
    assert row["pips_per_trade"] == pytest.approx(2.1)
    assert row["exposure"] == pytest.approx(2 / 6)
    assert not row["ruined"]


def test_agent_that_never_trades() -> None:
    candles = make_candles([100.0] * 5)
    row = summarize(run_backtest(candles, fixed_decisions(np.zeros(5))), candles.index).iloc[0]
    assert (row["net_return"], row["trades"], row["max_drawdown"]) == (0, 0, 0)
    assert np.isnan([row["sharpe"], row["profit_factor"], row["win_rate"]]).all()


def test_agent_without_losses_has_infinite_profit_factor() -> None:
    candles = make_candles([100.0, 100.0, 101.0, 101.0])
    row = summarize(run_backtest(candles, fixed_decisions([1, 0, 0, 0])), candles.index).iloc[0]
    assert row["profit_factor"] == np.inf


def test_ruined_agent_is_marked_and_keeps_its_loss() -> None:
    # Corto mientras el precio pasa de 100 a 250: pierde más que todo el capital.
    candles = make_candles([100.0, 100.0, 250.0, 250.0])
    table = summarize(run_backtest(candles, fixed_decisions(
        np.array([[-1, 1], [0, 0], [0, 0], [0, 0]])), n_agents=2), candles.index)
    assert table["ruined"].tolist() == [True, False]
    assert table["net_return"].iloc[0] == pytest.approx(-1.5, abs=0.001)


# --- Marea y habilidad ---

def test_tide_and_skill_by_hand() -> None:
    # El mercado sube 10 %. El primero está largo las 4 velas en que se puede; el
    # segundo, 2 de 4, y justo mientras sube; el tercero no opera.
    candles = make_candles([100.0, 100.0, 100.0, 110.0, 110.0])
    targets = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]])
    result = run_backtest(candles, fixed_decisions(targets), n_agents=3)
    tide, skill = tide_and_skill(result, candles)
    assert market_return(candles) == pytest.approx(0.10)
    assert tide == pytest.approx([0.10, 0.05, 0.0])
    assert skill == pytest.approx([0.0, 0.05, 0.0], abs=1e-4)  # salvo los costos
    assert tide + skill == pytest.approx(result.equity[-1] - 1)


# --- Prueba contra el azar ---

def test_percentile_by_hand() -> None:
    rivals = np.array([1.0, 2.0, 3.0, 4.0])
    assert percentile_rank(3.5, rivals) == 75
    assert percentile_rank(3.0, rivals) == 62.5  # dos por debajo y un empate
    assert (percentile_rank(0.0, rivals), percentile_rank(9.0, rivals)) == (0, 100)


def test_shift_moves_decisions_and_wraps_around() -> None:
    position = np.array([0, 1, 1, 0, -1])
    copies = shifted_decisions(position, np.array([0, 2]))
    assert copies[:, 0].tolist() == [1, 1, 0, -1, 0]  # decidido una vela antes
    assert copies[:, 1].tolist() == [-1, 0, 1, 1, 0]
    for side in (-1, 0, 1):
        assert ((copies == side).sum(axis=0) == (position == side).sum()).all()


def shift_test(targets: np.ndarray, mids: np.ndarray) -> float:
    """Percentil de unas decisiones frente a 200 copias corridas en el tiempo."""
    candles = make_candles(mids, spread=0.003)
    own = run_backtest(candles, fixed_decisions(targets))
    shifts = np.random.default_rng(1).integers(48, len(mids) - 48, 200)
    copies = run_backtest(
        candles, fixed_decisions(shifted_decisions(own.position[:, 0], shifts)), 200)
    return percentile_rank(own.equity[-1, 0], copies.equity[-1])


def test_zero_shift_reproduces_the_agent() -> None:
    mids = 150 + np.cumsum(np.random.default_rng(0).normal(0, 0.05, 500))
    targets = np.random.default_rng(2).integers(-1, 2, 500)
    candles = make_candles(mids, spread=0.003)
    own = run_backtest(candles, fixed_decisions(targets))
    copy = run_backtest(
        candles, fixed_decisions(shifted_decisions(own.position[:, 0], np.array([0]))))
    assert (copy.equity == own.equity).all()


def test_shift_test_detects_skill_only_when_it_exists() -> None:
    count, percentiles = 1000, []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        mids = 150 + np.cumsum(rng.normal(0, 0.05, count))
        percentiles.append(shift_test(rng.integers(-1, 2, count), mids))
    # Al azar, el percentil puede caer en cualquier parte: en promedio, cerca de 50.
    assert np.mean(percentiles) == pytest.approx(50, abs=20)
    assert np.mean(np.array(percentiles) > 95) <= 0.2
    # Quien conoce el movimiento de la próxima vela debe quedar arriba.
    move = np.append(mids[2:] - mids[1:-1], [0, 0])
    assert shift_test(np.sign(move).astype(int), mids) > 99


GOOD = {"net_return": 0.20, "sharpe": 0.9, "trades": 300}
LIMITS = {"min_sharpe": 0.5, "min_trades": 100}


def test_gate_requires_every_criterion() -> None:
    hold, ema = {"net_return": 0.10}, {"net_return": 0.05}
    assert gate(GOOD, hold, ema, 0.0, LIMITS)["passes"]
    failures = {
        "net_return_positive": ({**GOOD, "net_return": -0.01}, hold, ema, 0.0),
        "sharpe": ({**GOOD, "sharpe": 0.5}, hold, ema, 0.0),  # debe superarlo, no igualarlo
        "beats_buy_and_hold": (GOOD, {"net_return": 0.21}, ema, 0.0),
        "beats_ema_cross": (GOOD, hold, {"net_return": 0.21}, 0.0),
        "beats_random_p95": (GOOD, hold, ema, 0.21),
        "enough_trades": ({**GOOD, "trades": 99}, hold, ema, 0.0),
    }
    for name, case in failures.items():
        result = gate(*case, LIMITS)
        assert not result[name] and not result["passes"]


def test_gate_rejects_a_network_that_never_trades() -> None:
    idle = {"net_return": 0.0, "sharpe": None, "trades": 0}
    assert not gate(idle, GOOD, GOOD, 0.0, LIMITS)["sharpe"]
