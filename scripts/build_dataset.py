"""Limpia las velas de data/raw/ y guarda M15, M30, H1 y el perfil de spread.

Ejemplo:
    python scripts/build_dataset.py --pair USDJPY
"""

import argparse
import sys
from pathlib import Path

from neuroevo.data import INSTRUMENTS, PARTITIONS, build_partition, load_candles
from neuroevo.spread import spread_profile

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pair", choices=sorted(INSTRUMENTS), default="USDJPY")
    args = parser.parse_args()

    all_passed = True
    for partition in PARTITIONS:
        report = build_partition(
            DATA_DIR / "raw", DATA_DIR / "processed", args.pair, partition
        )
        all_passed &= report.passed
        print(f"{partition}: {'pasa' if report.passed else 'NO PASA'}")
        for name in report.failed_checks:
            print(f"  falla: {name}")
        # Del test sellado no se muestra ningún conteo.
        if partition != "test":
            for name, value in report.counts.items():
                print(f"  {name}: {value}")
    if all_passed:
        # Perfil descriptivo: solo con datos de desarrollo (PLAN.md §6.6, R5).
        processed = DATA_DIR / "processed"
        profile = spread_profile(load_candles(processed, args.pair, "M15", "dev"))
        profile.to_parquet(processed / "spread_profile.parquet")
        print(f"spread_profile.parquet: {len(profile)} combinaciones de día y hora")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
