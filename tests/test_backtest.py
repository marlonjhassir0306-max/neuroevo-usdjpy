"""Tests del motor del backtester (Fase 2.1)."""

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import Costs, fixed_decisions, run_backtest

COLUMNS = ["bid_open", "ask_open", "bid_close", "ask_close"]


def make_candles(rows) -> pd.DataFrame:
    index = pd.date_range("2015-01-05 10:00", periods=len(rows), freq="30min", tz="UTC")
    return pd.DataFrame(rows, columns=COLUMNS, index=index, dtype=float)


def random_candles(count: int, seed: int = 0) -> pd.DataFrame:
    """Caminata aleatoria con spread variable y saltos entre velas."""
    rng = np.random.default_rng(seed)
    path = 150 + np.cumsum(rng.normal(0, 0.05, 2 * count)).reshape(count, 2)
    spread = rng.uniform(0.002, 0.03, (count, 2))
    return make_candles(
        np.column_stack([path[:, 0], path[:, 0] + spread[:, 0],
                         path[:, 1], path[:, 1] + spread[:, 1]]))


def random_targets(count: int, n_agents: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).integers(-1, 2, (count, n_agents))


# 10 velas calculadas a mano, con deslizamiento de 0.2 pips (0.002 yenes) por lado.
#     bid_open ask_open bid_close ask_close
HAND_CANDLES = [
    (150.00, 150.01, 150.05, 150.06),  # 0: decide largo
    (150.05, 150.06, 150.10, 150.11),  # 1: compra a 150.062
    (150.10, 150.11, 150.20, 150.21),  # 2: sigue largo, sin costo; decide salir
    (150.20, 150.21, 150.15, 150.16),  # 3: vende a 150.198 → +13.6; decide corto
    (150.15, 150.17, 150.05, 150.06),  # 4: vende a 150.148; decide largo
    (150.05, 150.06, 149.95, 149.96),  # 5: compra dos veces a 150.062 → +8.6 y abre largo
    (149.80, 149.83, 149.85, 149.86),  # 6: salto en contra; decide salir
    (149.85, 149.86, 149.90, 149.91),  # 7: vende a 149.848 → −21.4; decide corto
    (149.90, 149.91, 149.80, 149.81),  # 8: vende a 149.898
    (149.80, 149.81, 149.75, 149.76),  # 9: fin de los datos, compra a 149.762 → +13.6
]
HAND_TARGETS = [1, 1, 0, -1, 1, 1, 0, -1, -1, 1]  # la última se ignora


def test_ten_candles_by_hand() -> None:
    result = run_backtest(make_candles(HAND_CANDLES), fixed_decisions(HAND_TARGETS))

    assert result.position[:, 0].tolist() == [0, 1, 1, 0, -1, 1, 1, 0, -1, -1]
    assert result.trades["side"].tolist() == [1, -1, 1, -1]
    assert result.trades["entry_price"].tolist() == pytest.approx(
        [150.062, 150.148, 150.062, 149.898])
    assert result.trades["exit_price"].tolist() == pytest.approx(
        [150.198, 150.062, 149.848, 149.762])
    assert result.trades["pips"].tolist() == pytest.approx([13.6, 8.6, -21.4, 13.6])
    assert result.pnl_pips[:, 0].tolist() == pytest.approx(
        [0, 3.8, 13.8, 13.6, 22.4, 11.0, 1.0, 0.8, 9.6, 14.4])
    expected = 1 + 0.136 / 150.062 + 0.086 / 150.148 - 0.214 / 150.062 + 0.136 / 149.898
    assert result.equity[-1, 0] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("side", [1, -1])
def test_still_market_loses_exactly_the_costs(side: int) -> None:
    # Spread de 0.3 pips + 0.2 por lado = 0.7, igual para largo y corto.
    candles = make_candles([(150.0, 150.003, 150.0, 150.003)] * 4)
    result = run_backtest(candles, fixed_decisions([side, 0, 0, 0]))
    assert result.trades["pips"].tolist() == pytest.approx([-0.7])


def test_commission_is_charged_on_both_sides() -> None:
    candles = make_candles([(150.0, 150.003, 150.0, 150.003)] * 4)
    costs = Costs(slippage_pips=0.0, commission_pips=0.5)
    result = run_backtest(candles, fixed_decisions([1, 0, 0, 0]), costs=costs)
    assert result.trades["pips"].tolist() == pytest.approx([-1.3])


def test_doing_nothing_gives_exactly_zero() -> None:
    result = run_backtest(random_candles(50), fixed_decisions(np.zeros(50)))
    assert (result.pnl_pips == 0).all()
    assert (result.equity == 1).all()
    assert result.trades.empty


def test_future_prices_do_not_change_the_past() -> None:
    candles, cut = random_candles(200), 120

    def run(data: pd.DataFrame):
        close = data["bid_close"].to_numpy()

        def decide(t, position, unrealized):
            if unrealized[0] < -5:
                return np.array([0])
            return np.array([1 if close[t] > close[max(t - 3, 0)] else -1])

        return run_backtest(data, decide)

    changed = candles.copy()
    changed.iloc[cut + 1:] += 7.0
    original, modified = run(candles), run(changed)
    assert (original.position[:cut + 1] == modified.position[:cut + 1]).all()
    assert (original.equity[:cut + 1] == modified.equity[:cut + 1]).all()
    assert (original.equity[cut + 1:] != modified.equity[cut + 1:]).any()


def test_decision_waits_for_the_next_open() -> None:
    # Todo el salto ocurre dentro de la vela 0: quien decide a su cierre no lo gana.
    candles = make_candles([(150.0, 150.003, 151.0, 151.003)]
                           + [(151.0, 151.003, 151.0, 151.003)] * 3)
    result = run_backtest(candles, fixed_decisions([1, 0, 0, 0]))
    assert result.trades["entry_time"].tolist() == [candles.index[1]]
    assert result.trades["pips"].tolist() == pytest.approx([-0.7])


def test_agents_together_match_each_one_alone() -> None:
    candles, targets = random_candles(300), random_targets(300, 5)
    together = run_backtest(candles, fixed_decisions(targets), n_agents=5)
    for agent in range(5):
        alone = run_backtest(candles, fixed_decisions(targets[:, agent]))
        assert (together.equity[:, agent] == alone.equity[:, 0]).all()
        assert (together.pnl_pips[:, agent] == alone.pnl_pips[:, 0]).all()
        own = together.trades[together.trades["agent"] == agent]
        assert own["pips"].tolist() == alone.trades["pips"].tolist()


def test_matches_independent_cash_accounting() -> None:
    # Otra forma de calcularlo: anotar el dinero que entra y sale en cada orden.
    candles, targets = random_candles(500), random_targets(500, 1)
    result = run_backtest(candles, fixed_decisions(targets))
    held = np.concatenate([[0], targets[:-1, 0]])
    orders = np.diff(held, prepend=0)
    price = np.where(orders > 0, candles["ask_open"] + 0.002, candles["bid_open"] - 0.002)
    cash = np.cumsum(-orders * price)
    value = held * np.where(held > 0, candles["bid_close"], candles["ask_close"])
    expected = (cash + value) / 0.01
    assert result.pnl_pips[:-1, 0] == pytest.approx(expected[:-1], abs=1e-6)
    # Al final se cierra lo abierto, con un deslizamiento más.
    final = expected[-1] - 0.2 * abs(held[-1])
    assert result.pnl_pips[-1, 0] == pytest.approx(final, abs=1e-6)
    assert result.trades["pips"].sum() == pytest.approx(final, abs=1e-6)


def test_agent_sees_its_position_and_open_profit() -> None:
    seen = []

    def decide(t, position, unrealized):
        seen.append((int(position[0]), round(float(unrealized[0]), 6)))
        return np.array([HAND_TARGETS[t]])

    run_backtest(make_candles(HAND_CANDLES), decide)
    assert seen[:5] == [(0, 0.0), (1, 3.8), (1, 13.8), (0, 0.0), (-1, 8.8)]
    assert len(seen) == 9  # en la última vela ya no se decide


def test_invalid_inputs_are_rejected() -> None:
    candles = random_candles(10)
    with pytest.raises(ValueError, match="1, 0 o -1"):
        run_backtest(candles, fixed_decisions(np.full(10, 0.5)))
    with pytest.raises(ValueError, match="decisiones"):
        run_backtest(candles, fixed_decisions(np.zeros((10, 2))), n_agents=3)
    with pytest.raises(ValueError, match="orden"):
        run_backtest(candles.iloc[::-1], fixed_decisions(np.zeros(10)))
    broken = candles.copy()
    broken.iloc[4, 0] = np.nan
    with pytest.raises(ValueError, match="vacíos"):
        run_backtest(broken, fixed_decisions(np.zeros(10)))
