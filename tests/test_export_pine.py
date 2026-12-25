"""Tests de la exportación a Pine Script (Fase 6.1)."""

import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroevo.backtest import run_backtest
from neuroevo.export_pine import PineConfig, close_time_mask, pine_script, single_price_market
from neuroevo.features import WARMUP, ema, price_features, rma, true_range
from neuroevo.fitness import Market
from neuroevo.ledger import ledger_block
from neuroevo.network import network_policy, random_population
from neuroevo.rules import execution_mask, load_rules

ROOT = Path(__file__).resolve().parents[1]
RULES = load_rules(ROOT / "configs" / "session_rules.yaml")
CONFIG = PineConfig("prueba", minutes=60, half_spread_pips=0.3, cost_pips=0.6)
GENOME = random_population(1, np.random.default_rng(3))[0]


def make_candles(weeks: int, seed: int = 0) -> pd.DataFrame:
    """Velas H1 al azar, solo con el mercado abierto."""
    index = pd.date_range("2024-01-07 17:00", periods=weeks * 7 * 24, freq="60min",
                          tz="America/New_York")
    day, hour = index.day_of_week, index.hour
    index = index[~((day == 5) | ((day == 4) & (hour >= 17)) | ((day == 6) & (hour < 17)))]
    rng = np.random.default_rng(seed)
    close = 150 + np.cumsum(rng.normal(0, 0.12, len(index)))
    open_ = np.concatenate([[150.0], close[:-1]]) + rng.normal(0, 0.01, len(index))
    prices = {"open": open_, "high": np.maximum(open_, close) + 0.03,
              "low": np.minimum(open_, close) - 0.03, "close": close}
    return pd.DataFrame({f"{side}_{name}": values + shift
                         for side, shift in (("bid", -0.004), ("ask", 0.004))
                         for name, values in prices.items()}, index=index.tz_convert("UTC"))


# --- Un intérprete mínimo de las líneas que genera el exportador ---

class Series(float):
    """Un número que recuerda su historia: `close[2]` es el cierre de hace 2 velas."""

    past: np.ndarray

    def __getitem__(self, back: int) -> float:
        return float(self.past[-1 - back]) if back < len(self.past) else math.nan  # na


def to_python(expression: str) -> str:
    """Convierte `a ? b : c` de Pine en `(b if a else c)` de Python."""
    condition, mark, rest = expression.partition(" ? ")
    if not mark:
        return expression
    yes, _, no = rest.partition(" : ")
    return f"(({yes}) if ({condition}) else ({to_python(no)}))"


def parse(script: str) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Asignaciones de una línea, en orden, y las dos matrices de pesos."""
    joined = re.sub(r"\n     (?=\S)", " ", script)  # líneas partidas: sangría de 5
    found = re.findall(r"^(?:const )?(?:float|int|bool) (\w+) = (.+?)(?:  //.*)?$", joined, re.M)
    rows = re.findall(r"matrix\.add_row\((\w+), (\d+), array\.from\((.+?)\)\)", joined)
    weights: dict[str, list] = {}
    for name, number, values in rows:
        assert int(number) == len(weights.setdefault(name, []))
        weights[name].append([float(v) for v in values.split(", ")])
    return dict(found), {name: np.array(table) for name, table in weights.items()}


def run_pine(script: str, candles: pd.DataFrame, ticks: int) -> np.ndarray:
    """Ejecuta el script vela por vela, como TradingView, y devuelve las posiciones."""
    lines, weights = parse(script)
    middle = {name: ((candles[f"bid_{name}"] + candles[f"ask_{name}"]) / 2).to_numpy()
              for name in ("open", "high", "low", "close")}
    high, low, close = (pd.Series(middle[name]) for name in ("high", "low", "close"))
    ranges, moves = true_range(high, low, close), close.diff().fillna(0)
    ready_made = {  # las funciones ta.* recorren toda la serie: se dan ya calculadas
        "atr": rma(ranges, 14), "atrSlow": rma(ranges, 100),
        "up": rma(moves.clip(lower=0), 14), "down": rma((-moves).clip(lower=0), 14),
        "ema20": ema(close, 20), "ema50": ema(close, 50)}
    for name, call in (("atr", "ta.rma(range1, 14)"), ("atrSlow", "ta.rma(range1, 100)"),
                       ("ema20", "ta.ema(close, 20)"), ("ema50", "ta.ema(close, 50)")):
        assert lines[name] == call
    steps = {name: compile(to_python(text), name, "eval") for name, text in lines.items()
             if "ta." not in text and name != "move" and text not in ("na", "NY")
             and not name.startswith("score")}
    closing = (candles.index + pd.Timedelta(minutes=60)).tz_convert("America/New_York")

    position, average, target, history = 0, float("nan"), 0, []
    for t in range(len(candles)):
        if target != position:  # la orden de la vela anterior se llena en esta apertura
            average = middle["open"][t] + target * ticks * 0.001
            position = target
        history.append(position)
        now = Series(middle["close"][t])
        now.past = middle["close"][: t + 1]

        class strategy:  # noqa: N801 - imita el nombre de Pine
            position_size, position_avg_price = position, average

        class dayofweek:  # noqa: N801
            friday = 6  # en Pine el domingo es 1

            def __new__(cls, *_: object) -> int:
                return (closing[t].day_of_week + 1) % 7 + 1

        class pine_math:  # noqa: N801
            max, min, sin, cos, pi = max, min, math.sin, math.cos, math.pi

        scope = {"close": now, "strategy": strategy, "dayofweek": dayofweek, "math": pine_math,
                 "hour": lambda *_: closing[t].hour, "minute": lambda *_: closing[t].minute,
                 "time_close": None, "NY": None, "true": True, "false": False, "bar_index": t,
                 "clip": lambda x: max(-5.0, min(5.0, x)),
                 **{name: series[t] for name, series in ready_made.items()}}
        for name, code in steps.items():
            if name == "decision":  # antes se evalúa la red, que en Pine es un bloque
                inputs = np.array([scope[f"x{k}"] for k in range(1, 17)] + [1.0])
                hidden = 1 - 2 / (1 + np.exp(2 * (weights["hiddenLayer"] @ inputs)))
                scores = weights["outputLayer"] @ np.append(hidden, 1.0)
                scope |= dict(zip(("scoreLong", "scoreFlat", "scoreShort"), scores))
            scope[name] = eval(code, scope)  # noqa: S307 - texto generado por nosotros
        target = scope["target"]
    return np.array(history)


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_generated_script_decides_like_the_simulator(seed: int) -> None:
    genome = random_population(1, np.random.default_rng(seed))[0]
    candles = make_candles(12)
    script = pine_script(genome, RULES, CONFIG)
    in_pine = run_pine(script, candles, CONFIG.ticks)[WARMUP + 1:]

    window = candles[WARMUP:]
    market = Market(window, price_features(window, 60, candles[:WARMUP]),
                    execution_mask(window, 60, replace(RULES, r2_enabled=False)))
    twin, costs = single_price_market(market, RULES, CONFIG)
    in_python = run_backtest(
        twin.candles, network_policy(genome[None], twin.features), 1, costs, twin.mask)
    assert len(np.unique(in_pine)) > 1 and (np.diff(in_pine) != 0).sum() > 20
    assert (in_pine == in_python.position[1:, 0]).all()


def test_weights_keep_every_digit() -> None:
    _, weights = parse(pine_script(GENOME, RULES, CONFIG))
    hidden, output = weights["hiddenLayer"], weights["outputLayer"]
    assert hidden.shape == (12, 17) and output.shape == (3, 13)
    again = np.concatenate([hidden[:, :16].ravel(), hidden[:, 16],
                            output[:, :12].ravel(), output[:, 12]])
    assert (again == GENOME).all()


def test_tiny_weights_are_written_without_exponent() -> None:
    genome = GENOME.copy()
    genome[0] = 1.234e-7
    script = pine_script(genome, RULES, CONFIG)
    assert "0.0000001234," in script


def test_rules_come_from_the_file() -> None:
    script = pine_script(GENOME, replace(RULES, r1_start=600, r1_end=660, r3_time=900), CONFIG)
    assert "nextClock >= 600 and nextClock < 660" in script
    assert "nextClock + 60 >= 900" in script
    off = pine_script(GENOME, replace(RULES, r1_enabled=False, r3_enabled=False), CONFIG)
    assert "bool entryBlocked = false" in off and "bool mustClose = false" in off


def test_mask_equals_the_original_without_gaps() -> None:
    candles = make_candles(3)
    expected = execution_mask(candles, 60, replace(RULES, r2_enabled=False))
    mask = close_time_mask(candles.index, 60, RULES)
    # Tras el fin de semana Pine ve las 17:00 del viernes, no las del domingo, y también
    # bloquea; `must_close` solo difiere ahí, cuando ya no hay posición.
    sunday = np.asarray(candles.index.tz_convert("America/New_York").day_of_week == 6)
    assert (mask.can_enter[1:] == expected.can_enter[1:]).all()
    assert (mask.must_close == expected.must_close)[1:][~sunday[1:]].all()


def test_saved_script_is_up_to_date() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_pine import load_export, load_periods
    genome, settings, config = load_export(ROOT / "configs" / "pine.yaml")
    rules = load_rules(ROOT / config["session_rules"])
    saved = (ROOT / config["output"]).read_text(encoding="utf-8")
    months, weeks = load_periods(config)
    assert saved == pine_script(genome, rules, settings, extra=ledger_block(months + weeks))


def test_bad_costs_are_rejected() -> None:
    with pytest.raises(ValueError, match="0.1 pips"):
        replace(CONFIG, cost_pips=0.65)
    with pytest.raises(ValueError, match="medio spread"):
        replace(CONFIG, cost_pips=0.2)
    with pytest.raises(ValueError, match="sola red"):
        pine_script(np.stack([GENOME, GENOME]), RULES, CONFIG)
