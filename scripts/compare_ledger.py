"""Cuentas de Python para compararlas con la tabla de TradingView (Fase 7.1).

Primero mide en validación cuánta diferencia es normal y luego suma los meses que
muestra TradingView. Esos meses son del test ya abierto: solo se revisan las cuentas.

Ejemplo:
    python scripts/compare_ledger.py --config configs/exp015.yaml
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from export_pine import load_export, load_periods
from neuroevo.backtest import BacktestResult
from neuroevo.evaluate import json_number
from neuroevo.export_pine import PineConfig, single_price_market
from neuroevo.features import price_features
from neuroevo.fitness import Market
from neuroevo.ledger import ledger, month_periods, total_range, week_periods
from neuroevo.network import network_policy
from neuroevo.rules import SessionRules, load_rules
from neuroevo.spread import PIP
from neuroevo.training import load_history, load_market

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def move_prices(candles: pd.DataFrame, noise_pips: float, rng: np.random.Generator) -> pd.DataFrame:
    """Las mismas velas con cada precio movido un poco al azar; BID y ASK se mueven igual."""
    moved = candles.copy()
    shift = {name: rng.normal(0, noise_pips * PIP, len(candles))
             for name in ("open", "high", "low", "close")}
    for side in ("bid", "ask"):
        for name, values in shift.items():
            moved[f"{side}_{name}"] += values
        prices = moved[[f"{side}_{name}" for name in shift]]
        moved[f"{side}_high"], moved[f"{side}_low"] = prices.max(axis=1), prices.min(axis=1)
    return moved


def run(market: Market, genome: np.ndarray, rules: SessionRules,
        settings: PineConfig) -> BacktestResult:
    """La red congelada, simulada como la ve Pine."""
    twin, costs = single_price_market(market, rules, settings)
    return twin.run(network_policy(genome[None], twin.features), 1, costs)


def run_moved(seed: np.random.SeedSequence, market: Market, history: pd.DataFrame,
              noise_pips: float, genome: np.ndarray, rules: SessionRules,
              settings: PineConfig) -> BacktestResult:
    """Una repetición con los precios movidos."""
    candles = move_prices(market.candles, noise_pips, np.random.default_rng(seed))
    features = price_features(candles, settings.minutes, history)
    return run(Market(candles, features, market.mask), genome, rules, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    genome, settings, pine = load_export(ROOT / config["pine"])
    rules = load_rules(ROOT / pine["session_rules"])
    months, weeks = load_periods(pine)

    def load(partition: str) -> Market:
        return load_market(PROCESSED, config["pair"], pine["timeframe"], partition,
                           replace(rules, r2_enabled=False), unlock_sealed=partition == "test")

    # 1. Validación: cuánto cambian las cuentas si los precios difieren un poco.
    val = load("val")
    base = run(val, genome, rules, settings)
    history = load_history(PROCESSED, config["pair"], pine["timeframe"], "val")
    span = len(months) - 1  # el último periodo es el total
    all_months = pd.period_range("2023-01", "2024-12", freq="M").astype(str).tolist()
    windows = [month_periods(all_months[k], all_months[k + span - 1])
               for k in range(len(all_months) - span + 1)]
    noise = config["tolerance"]
    expected = [ledger(base.trades, w, settings.capital) for w in windows]
    same, month_gaps, total_gaps, trade_gaps = [], [], [], []
    repeat = partial(run_moved, market=val, history=history, noise_pips=noise["noise_pips"],
                     genome=genome, rules=rules, settings=settings)
    seeds = np.random.SeedSequence(noise["seed"]).spawn(noise["repeats"])
    with ProcessPoolExecutor(noise["workers"]) as pool:
        moved = list(pool.map(repeat, seeds, chunksize=5))
    for result in moved:
        same.append((result.position == base.position).mean())
        for window, table in zip(windows, expected):
            gap = (ledger(result.trades, window, settings.capital) - table).abs()
            month_gaps += gap["pips"].iloc[:-1].tolist()
            total_gaps.append(gap["pips"].iloc[-1])
            trade_gaps.append(gap["trades"].iloc[-1])

    def limit(gaps: list[float]) -> float | None:
        return json_number(np.quantile(gaps, noise["level"]))

    # 2. Validación: qué resultado de la prueba en vivo sería normal.
    chosen = config["forward_range"]
    all_weeks = week_periods("2023-01-01", 104)[:-1]
    per_week = ledger(base.trades, all_weeks, settings.capital)
    n_weeks = len(weeks) - 1
    normal = {name: [json_number(v) for v in total_range(
        per_week[name].to_numpy(), n_weeks, chosen["draws"], chosen["level"],
        np.random.default_rng(chosen["seed"]))] for name in ("trades", "pips", "usd")}

    # 3. Los meses que muestra TradingView, con los precios de Dukascopy.
    table = ledger(run(load("test"), genome, rules, settings).trades, months, settings.capital)
    results = {
        "tolerance": {"same_position_mean": json_number(np.mean(same)),
                      "month_pips": limit(month_gaps), "total_pips": limit(total_gaps),
                      "total_trades": limit(trade_gaps)},
        "forward_normal_range": {"weeks": n_weeks, "level": chosen["level"], **normal},
        "python": {name: {"trades": int(row["trades"]), "wins": int(row["wins"]),
                          "pips": round(row["pips"], 1), "usd": round(row["usd"], 2)}
                   for name, row in table.iterrows()},
    }
    folder = ROOT / "experiments" / config["experiment"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, folder / "config.yaml")
    shutil.copyfile(ROOT / config["pine"], folder / "pine.yaml")
    shutil.copyfile(ROOT / pine["session_rules"], folder / "session_rules.yaml")
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
