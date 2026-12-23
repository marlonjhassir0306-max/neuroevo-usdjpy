"""Compara redes ya entrenadas consigo mismas, con y sin el filtro de spread R2.

Ejemplo:
    python scripts/spread_filter_test.py --config configs/exp006.yaml
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from neuroevo.backtest import Costs, run_backtest
from neuroevo.evaluate import json_number, summarize
from neuroevo.features import WARMUP
from neuroevo.fitness import Market
from neuroevo.network import network_policy
from neuroevo.rules import load_rules
from neuroevo.training import load_market, split_years

ROOT = Path(__file__).resolve().parents[1]
BASE_LIMIT = 3.0  # el valor del plan


def measure(genomes: np.ndarray, market: Market, costs: Costs) -> pd.DataFrame:
    result = run_backtest(market.candles, network_policy(genomes, market.features),
                          len(genomes), costs, market.mask)
    table = summarize(result, market.candles.index)[["net_return", "max_drawdown", "trades"]]
    return table.assign(cancelled=result.cancelled)


def run_limit(config: dict, limit: float | None) -> pd.DataFrame:
    """Todas las redes con un límite de R2. Una fila por red y periodo."""
    rules = load_rules(ROOT / config["session_rules"])
    if limit is None:
        rules = replace(rules, r2_enabled=False)
    else:
        rules = replace(rules, r2_enabled=True, r2_k=limit)
    costs = Costs(**config["costs"])
    dev, val = (load_market(ROOT / "data" / "processed", config["pair"], config["timeframe"],
                            partition, rules) for partition in ("dev", "val"))

    saved = np.load(ROOT / "experiments" / config["validation_source"] / "champions.npz")
    tables = [measure(saved["genomes"], val, costs).assign(period="val", seed=saved["seeds"])]
    exams = np.load(ROOT / "experiments" / config["exam_source"] / "champions.npz")
    for year in np.unique(exams["exam_years"]):
        chosen = exams["exam_years"] == year
        _, rows = split_years(dev.candles.index, int(year), config["train_years"], WARMUP)
        tables.append(measure(exams["genomes"][chosen], dev.window(rows), costs).assign(
            period=str(year), seed=exams["seeds"][chosen]))
    return pd.concat(tables).assign(limit="off" if limit is None else f"{limit:g}")


def paired(table: pd.DataFrame, column: str, limit: str, base: str) -> dict:
    """Diferencia media `limit` − `base`, cada red contra sí misma, y su error estándar."""
    wide = table.pivot(index=["period", "seed"], columns="limit", values=column)
    difference = wide[limit] - wide[base]
    return {"mean": json_number(difference.mean()),
            "error": json_number(difference.std(ddof=1) / np.sqrt(len(difference))),
            "better": int((difference > 0).sum()), "worse": int((difference < 0).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    with ProcessPoolExecutor(config["workers"]) as pool:
        jobs = [pool.submit(run_limit, config, limit) for limit in config["limits"]]
        table = pd.concat([job.result() for job in jobs], ignore_index=True)

    base = f"{BASE_LIMIT:g}"
    limits = [name for name in table["limit"].unique() if name != "off"]
    averages = table.groupby("limit")[["net_return", "max_drawdown", "trades", "cancelled"]].mean()
    results = {
        "averages": {limit: {name: json_number(v) for name, v in row.items()}
                     for limit, row in averages.iterrows()},
        "return_vs_off": {k: paired(table, "net_return", k, "off") for k in limits},
        "drawdown_vs_off": {k: paired(table, "max_drawdown", k, "off") for k in limits},
        f"return_vs_{base}": {k: paired(table, "net_return", k, base)
                              for k in limits if k != base},
        "runs": [{key: json_number(v) if isinstance(v, float) else v for key, v in row.items()}
                 for row in table.to_dict("records")],
    }
    folder = ROOT / "experiments" / config["experiment"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, folder / "config.yaml")
    shutil.copyfile(ROOT / config["session_rules"], folder / "session_rules.yaml")
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in results.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
