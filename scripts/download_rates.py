"""Descarga de FRED las tasas de interés de EE. UU. y Japón, para el swap.

Se detiene antes del test sellado. Con `--include-test` (solo en la Fase 5.4) llega
hasta el final del test y guarda en una carpeta aparte. Son datos públicos y no
requieren clave.

Ejemplo:
    python scripts/download_rates.py
"""

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from neuroevo.data import PARTITIONS, SEALED_START
from neuroevo.swap import RATE_FILES

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=2014-12-01&coed={end}"
SERIES = {"us": "DFF", "japan": "IRSTCI01JPM156N"}  # diaria y promedio mensual
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--include-test", action="store_true")
    include_test = parser.parse_args().include_test
    folder = RAW / "sealed" / "rates" if include_test else RAW / "rates"
    folder.mkdir(parents=True, exist_ok=True)
    limit = PARTITIONS["test"][1] if include_test else SEALED_START
    end = (pd.Timestamp(limit) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for country, series in SERIES.items():
        with urllib.request.urlopen(URL.format(series=series, end=end), timeout=60) as reply:
            content = reply.read()
        if not content.startswith(b"observation_date"):
            raise RuntimeError(f"FRED no devolvió la serie {series}")
        path = folder / RATE_FILES[country]
        path.write_bytes(content)
        table = pd.read_csv(path)
        print(f"{path.name}: {len(table)} datos, {table.iloc[0, 0]} a {table.iloc[-1, 0]}")


if __name__ == "__main__":
    main()
