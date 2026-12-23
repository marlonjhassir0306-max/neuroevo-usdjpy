"""Descarga de FRED las tasas de interés de EE. UU. y Japón, para el swap.

Se detiene antes del test sellado. Son datos públicos y no requieren clave.

Ejemplo:
    python scripts/download_rates.py
"""

import urllib.request
from pathlib import Path

import pandas as pd

from neuroevo.data import SEALED_START
from neuroevo.swap import RATE_FILES

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=2014-12-01&coed={end}"
SERIES = {"us": "DFF", "japan": "IRSTCI01JPM156N"}  # diaria y promedio mensual
FOLDER = Path(__file__).resolve().parents[1] / "data" / "raw" / "rates"


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    end = (pd.Timestamp(SEALED_START) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for country, series in SERIES.items():
        with urllib.request.urlopen(URL.format(series=series, end=end), timeout=60) as reply:
            content = reply.read()
        if not content.startswith(b"observation_date"):
            raise RuntimeError(f"FRED no devolvió la serie {series}")
        path = FOLDER / RATE_FILES[country]
        path.write_bytes(content)
        table = pd.read_csv(path)
        print(f"{path.name}: {len(table)} datos, {table.iloc[0, 0]} a {table.iloc[-1, 0]}")


if __name__ == "__main__":
    main()
