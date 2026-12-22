"""Mide las referencias en desarrollo y validación y guarda el experimento.

Ejemplo:
    python scripts/run_baselines.py --config configs/baselines.yaml
"""

import argparse
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from neuroevo.backtest import Costs, fixed_decisions, run_backtest
from neuroevo.baselines import buy_and_hold, ema_cross, random_agents
from neuroevo.data import AGGREGATED_MINUTES, load_candles
from neuroevo.evaluate import summarize
from neuroevo.rules import ExecutionMask, execution_mask, load_rules

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CHUNK = 50  # agentes por tanda: limita la memoria
WORKERS = 4


def simulate_random(
    candles: pd.DataFrame, mask: ExecutionMask, costs: Costs, agents: range, hold: int, seed: int
) -> pd.DataFrame:
    """Métricas de una tanda de agentes al azar."""
    targets = random_agents(len(candles), agents, hold, seed)
    result = run_backtest(candles, fixed_decisions(targets), len(agents), costs, mask)
    return summarize(result, candles.index)


def clean(value: float) -> float | None:
    """JSON no admite NaN ni infinito."""
    return round(float(value), 6) if math.isfinite(value) else None


def one_agent(table: pd.DataFrame) -> dict:
    return {name: clean(value) for name, value in table.iloc[0].astype(float).items()}


def many_agents(table: pd.DataFrame) -> dict:
    """Percentiles 5, 50 y 95 de cada métrica, y la fracción de quebrados."""
    numbers = table.drop(columns=["ruined", "sharpe_error"]).astype(float)
    summary = {
        name: {f"p{q:02d}": clean(np.nanpercentile(values, q)) for q in (5, 50, 95)}
        for name, values in numbers.items()
    }
    return {"agents": len(table), "ruined_share": clean(table["ruined"].mean()), **summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "baselines.yaml")
    config_path = parser.parse_args().config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    pair, timeframe = config["pair"], config["timeframe"]
    rules_path = ROOT / config["session_rules"]
    rules, costs = load_rules(rules_path), Costs(**config["costs"])
    count, seed = config["random_agents"]["count"], config["seed"]

    results: dict[str, dict] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        history = history_m15 = None  # lo anterior a cada partición, para R2 y las EMAs
        for partition in config["partitions"]:
            candles = load_candles(PROCESSED, pair, timeframe, partition)
            m15 = load_candles(PROCESSED, pair, "M15", partition)
            history_m15 = m15 if history_m15 is None else pd.concat([history_m15, m15])
            mask = execution_mask(candles, AGGREGATED_MINUTES[timeframe], rules, history_m15)

            def single(targets: np.ndarray, active: ExecutionMask | None) -> dict:
                run = run_backtest(candles, fixed_decisions(targets), 1, costs, active)
                return one_agent(summarize(run, candles.index))

            section = {
                # Sin reglas: cerrar cada viernes dejaría de ser "comprar y esperar".
                "buy_and_hold": single(buy_and_hold(len(candles)), None),
                "ema_cross": single(ema_cross(candles, **config["ema_cross"], history=history),
                                    mask),
            }
            for hold in config["random_agents"]["mean_hold_candles"]:
                jobs = [
                    pool.submit(simulate_random, candles, mask, costs,
                                range(first, min(first + CHUNK, count)), hold, seed)
                    for first in range(0, count, CHUNK)
                ]
                section[f"random_hold_{hold}"] = many_agents(
                    pd.concat([job.result() for job in jobs]))
            results[partition] = section
            history = candles
            print(f"{partition}: listo", flush=True)

    folder = ROOT / "experiments" / config["experiment"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, folder / "config.yaml")
    shutil.copyfile(rules_path, folder / "session_rules.yaml")
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"Guardado en {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
