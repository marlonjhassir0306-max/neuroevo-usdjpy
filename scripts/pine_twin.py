"""Mide en validación cuánto cambian las decisiones por las diferencias con Pine.

Pine ve un solo precio, un costo fijo y no tiene R2. Además arranca sin posición en
otra fecha, y la red "siente" su posición: se mide cuánto tarda en olvidar ese inicio.

Ejemplo:
    python scripts/pine_twin.py --config configs/exp013.yaml
"""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from export_pine import load_export
from neuroevo.backtest import BacktestResult, Costs
from neuroevo.evaluate import json_number
from neuroevo.export_pine import single_price_market
from neuroevo.fitness import Market
from neuroevo.network import network_policy
from neuroevo.rules import load_rules
from neuroevo.training import load_market

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    genome, settings, pine = load_export(ROOT / config["pine"])
    original, rules = load_rules(ROOT / config["original_rules"]), load_rules(
        ROOT / pine["session_rules"])
    costs = Costs(**config["costs"])

    def load(chosen) -> Market:
        return load_market(ROOT / "data" / "processed", config["pair"], pine["timeframe"], "val",
                           chosen)

    def run(market: Market, paid: Costs) -> BacktestResult:
        return market.run(network_policy(genome[None], market.features), 1, paid)

    market, without_r2 = load(original), load(replace(original, r2_enabled=False))
    twin, twin_costs = single_price_market(market, rules, settings)
    base = run(market, costs)
    cases = {
        "original": base,
        "without_r2": run(without_r2, costs),
        "fixed_spread": run(Market(twin.candles, market.features, market.mask), twin_costs),
        "close_time_rules": run(Market(market.candles, market.features, replace(
            twin.mask, can_enter=twin.mask.can_enter & (
                market.mask.can_enter | ~without_r2.mask.can_enter))), costs),
        "pine_twin": run(twin, twin_costs),
    }
    table = {name: {
        "same_position": json_number((result.position == base.position).mean()),
        "net_return_without_swap": json_number(result.equity[-1, 0] - 1),
        "trades": len(result.trades)} for name, result in cases.items()}

    # Arranques tardíos: velas hasta coincidir para siempre con el que empezó antes.
    full = cases["pine_twin"].position[:, 0]
    starts = np.linspace(1, len(full) * 3 // 4, config["late_starts"], dtype=int)
    needed = []
    for start in starts:
        late = run(twin.window(slice(int(start), None)), twin_costs).position[:, 0]
        different = np.flatnonzero(late != full[start:])
        needed.append(int(different[-1]) + 1 if different.size else 0)
    results = {"cases": table, "candles_to_forget_the_start": {
        "median": float(np.median(needed)), "p95": float(np.quantile(needed, 0.95)),
        "max": max(needed)}}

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
