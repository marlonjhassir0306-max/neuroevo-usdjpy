"""Genera el script de Pine que compara sus decisiones con las de Python.

Ejemplo:
    python scripts/export_parity.py --config configs/parity.yaml
"""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from export_pine import load_export
from neuroevo.export_pine import pine_script, single_price_market
from neuroevo.network import network_policy
from neuroevo.parity import encode_rows, parity_block
from neuroevo.rules import load_rules
from neuroevo.spread import PIP
from neuroevo.stats import mid_price
from neuroevo.training import load_market

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config = yaml.safe_load(parser.parse_args().config.read_text(encoding="utf-8"))
    genome, settings, pine = load_export(ROOT / config["pine"])
    rules = load_rules(ROOT / pine["session_rules"])
    market = load_market(
        ROOT / "data" / "processed", config["pair"], pine["timeframe"], config["partition"],
        replace(rules, r2_enabled=False), unlock_sealed=config["partition"] == "test")

    # El gemelo de Pine: un solo precio, costo fijo y sin R2. Solo se usa su posición.
    twin, costs = single_price_market(market, rules, settings)
    position = twin.run(network_policy(genome[None], twin.features), 1, costs).position[:, 0]

    start, end = (pd.Timestamp(config[name], tz="UTC") for name in ("start", "end"))
    index = market.candles.index
    chosen = (index >= start) & (index < end)
    candles = market.candles[chosen]
    rows = encode_rows(index[chosen], start, position[chosen],
                       mid_price(candles, "close").to_numpy(), market.features.values[chosen])
    half_spread = (candles["ask_close"] - candles["bid_close"]).mean() / 2 / PIP
    text = pine_script(genome, rules, settings, "Paridad con Python", "export_parity.py",
                       parity_block(genome, rows, start, end, half_spread))
    path = ROOT / config["output"]
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{path.relative_to(ROOT)}: {len(rows)} velas, {len(text)} letras")


if __name__ == "__main__":
    main()
