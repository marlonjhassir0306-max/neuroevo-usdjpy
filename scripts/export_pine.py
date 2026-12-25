"""Genera la estrategia de Pine Script con la red congelada.

Ejemplo:
    python scripts/export_pine.py --config configs/pine.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from neuroevo.data import AGGREGATED_MINUTES
from neuroevo.export_pine import PineConfig, pine_script
from neuroevo.ledger import Period, ledger_block, month_periods, week_periods
from neuroevo.rules import load_rules

ROOT = Path(__file__).resolve().parents[1]


def load_export(path: Path) -> tuple[np.ndarray, PineConfig, dict]:
    """La red, los parámetros de Pine y el archivo de configuración completo."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    source, seed = config["candidate"]["source"], config["candidate"]["seed"]
    saved = np.load(ROOT / "experiments" / source / "champions.npz")
    genome = saved["genomes"][saved["seeds"].tolist().index(seed)]
    settings = PineConfig(
        source=f"{source}, semilla {seed}", minutes=AGGREGATED_MINUTES[config["timeframe"]],
        half_spread_pips=config["half_spread_pips"], cost_pips=config["cost_pips"])
    return genome, settings, config


def load_periods(config: dict) -> tuple[list[Period], list[Period]]:
    """Los meses que se comparan con Python y las semanas de la prueba en vivo."""
    chosen = config["ledger"]
    return month_periods(**chosen["months"]), week_periods(**chosen["forward"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    genome, settings, config = load_export(parser.parse_args().config)
    months, weeks = load_periods(config)
    text = pine_script(genome, load_rules(ROOT / config["session_rules"]), settings,
                       extra=ledger_block(months + weeks))
    path = ROOT / config["output"]
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{path.relative_to(ROOT)}: {len(text.splitlines())} líneas, {len(genome)} pesos")


if __name__ == "__main__":
    main()
