"""Descarga velas BID y ASK de Dukascopy en data/raw/. Se puede interrumpir y retomar.

Ejemplo:
    python scripts/download_data.py --pair USDJPY --tf M15 --from 2015-01-01 --to 2026-11-30
"""

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from neuroevo.data import (
    INSTRUMENTS,
    SIDES,
    TIMEFRAME_MINUTES,
    download_range,
    fetch_dukascopy,
    is_sealed,
    split_months,
)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def parse_day(text: str) -> datetime:
    """Convierte AAAA-MM-DD en una fecha UTC."""
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pair", choices=sorted(INSTRUMENTS), default="USDJPY")
    parser.add_argument("--tf", choices=sorted(TIMEFRAME_MINUTES), default="M15")
    parser.add_argument("--from", dest="start", type=parse_day, required=True)
    parser.add_argument("--to", dest="last_day", type=parse_day, required=True,
                        help="último día incluido")
    args = parser.parse_args()

    end = args.last_day + timedelta(days=1)
    try:
        total = len(split_months(args.start, end)) * len(SIDES)
    except ValueError as exc:
        parser.error(str(exc))

    began = time.monotonic()
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    results = download_range(fetch_dukascopy, RAW_DIR, args.pair, args.tf, args.start, end)
    for done, result in enumerate(results, start=1):
        counts[result.status] += 1
        if result.status == "failed":
            detail = result.error
        elif is_sealed(result.month):
            detail = "sellado"
        else:
            detail = f"{result.rows} velas" if result.rows else ""
        print(f"[{done}/{total}] {result.month:%Y-%m} {result.side} "
              f"{result.status} {detail}", flush=True)

    minutes = (time.monotonic() - began) / 60
    print(f"Descargados: {counts['downloaded']} | ya existían: {counts['skipped']} | "
          f"fallidos: {counts['failed']} | {minutes:.1f} min")
    complete = counts["downloaded"] + counts["skipped"] == total
    if not complete:
        print("Descarga incompleta: vuelve a ejecutar el mismo comando para retomarla.")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
