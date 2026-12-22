"""Descarga de velas BID y ASK de Dukascopy (PLAN.md §5, Fase 1.1).

Convenciones:
- Todas las fechas llevan zona horaria UTC explícita.
- La hora de una vela marca su INICIO: la vela M15 de las 10:00 se conoce
  completa a las 10:15.
- Cada mes y lado (bid/ask) se guarda en su propio archivo Parquet.
"""

import functools
import logging
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

UTC = timezone.utc

# Inicio del test sellado: no se explora ni se evalúa antes de la Fase 5.4.
SEALED_START = datetime(2025, 1, 1, tzinfo=UTC)

SIDES = ("bid", "ask")
COLUMNS = ["open", "high", "low", "close", "volume"]
INSTRUMENTS = {"USDJPY": "USD-JPY"}
TIMEFRAME_MINUTES = {"M15": 15}

# Margen para fines de semana y festivos al inicio o al final de un mes.
MAX_EDGE_GAP = timedelta(days=4)

# (par, temporalidad, lado, inicio, fin) -> velas con índice UTC
Fetcher = Callable[[str, str, str, datetime, datetime], pd.DataFrame]


@dataclass(frozen=True)
class MonthResult:
    """Resultado de un archivo mensual. `rows` es None si el mes está sellado."""

    month: datetime
    side: str
    status: str  # "downloaded", "skipped" o "failed"
    rows: int | None = None
    error: str | None = None


def _require_utc(moment: datetime) -> None:
    """Rechaza fechas sin zona horaria o en una zona distinta de UTC."""
    if moment.utcoffset() != timedelta(0):
        raise ValueError(f"La fecha debe estar en UTC explícito: {moment!r}")


def is_sealed(month: datetime) -> bool:
    """Indica si el mes pertenece al test sellado."""
    return month >= SEALED_START


def split_months(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """Divide [start, end) en meses completos, sin huecos ni solapes.

    Exige meses completos: un archivo parcial parecería terminado al retomar.
    """
    _require_utc(start)
    _require_utc(end)
    if start >= end:
        raise ValueError("El inicio debe ser anterior al fin")
    for moment in (start, end):
        if moment != moment.replace(day=1, hour=0, minute=0, second=0, microsecond=0):
            raise ValueError("El rango debe cubrir meses completos")

    months = []
    current = start
    while current < end:
        following = current.replace(
            year=current.year + current.month // 12, month=current.month % 12 + 1
        )
        months.append((current, following))
        current = following
    return months


def raw_path(root: Path, pair: str, timeframe: str, side: str, month: datetime) -> Path:
    """Ruta del archivo mensual. El test sellado va en una carpeta aparte."""
    base = root / "sealed" if is_sealed(month) else root
    return base / f"{pair}_{timeframe}" / side / f"{month:%Y-%m}.parquet"


def check_month(candles: pd.DataFrame, start: datetime, end: datetime) -> None:
    """Comprueba que la descarga del mes esté completa y ordenada.

    Los mensajes no incluyen precios, para no revelar datos sellados.
    """
    if candles.empty:
        raise ValueError("descarga vacía")
    index = candles.index
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("velas desordenadas o duplicadas")
    if index[0] < start or index[-1] >= end:
        raise ValueError("velas fuera del mes pedido")
    if index[0] - start > MAX_EDGE_GAP or end - index[-1] > MAX_EDGE_GAP:
        raise ValueError("descarga incompleta al inicio o al final del mes")
    if candles[COLUMNS].isna().any().any():
        raise ValueError("hay valores vacíos")


def fetch_dukascopy(
    pair: str, timeframe: str, side: str, start: datetime, end: datetime
) -> pd.DataFrame:
    """Descarga velas de [start, end) con dukascopy-python (fuente v1)."""
    import dukascopy_python as dk

    _require_utc(start)
    _require_utc(end)

    def session_with_timeout():
        session = dk.create_session(retries=5, backoff_factor=1.0)
        # La librería no fija tiempo límite: sin esto podría esperar para siempre.
        session.request = functools.partial(session.request, timeout=30)
        return session

    # Logger silencioso: el de la librería muestra detalles también del test sellado.
    quiet = logging.getLogger("neuroevo.dukascopy")
    quiet.setLevel(logging.ERROR)

    candles = dk.fetch_candles(
        INSTRUMENTS[pair],
        TIMEFRAME_MINUTES[timeframe],
        dk.TimeUnit.MINUTE,
        dk.OfferSide(side),
        start,
        end,
        version=1,
        create_session=session_with_timeout,
        logger=quiet,
    )
    if not candles:
        return pd.DataFrame(columns=COLUMNS)
    return dk.to_dataframe(candles)[COLUMNS]


def download_month(
    fetch: Fetcher,
    root: Path,
    pair: str,
    timeframe: str,
    side: str,
    start: datetime,
    end: datetime,
    attempts: int = 3,
    wait_seconds: float = 5.0,
) -> MonthResult:
    """Descarga un mes y lo guarda. Si el archivo ya existe, no hace nada."""
    path = raw_path(root, pair, timeframe, side, start)
    if path.exists():
        return MonthResult(start, side, "skipped")

    error = ""
    for attempt in range(attempts):
        if attempt:
            time.sleep(wait_seconds * attempt)
        try:
            candles = fetch(pair, timeframe, side, start, end)
            check_month(candles, start, end)
        except Exception as exc:  # red, JSON inválido o mes incompleto
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            continue

        # Se escribe en un temporal y se renombra: un corte a mitad de la
        # escritura no deja un archivo dañado con nombre definitivo.
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        candles.to_parquet(temporary)
        os.replace(temporary, path)
        rows = None if is_sealed(start) else len(candles)
        return MonthResult(start, side, "downloaded", rows=rows)

    return MonthResult(start, side, "failed", error=error)


def download_range(
    fetch: Fetcher,
    root: Path,
    pair: str,
    timeframe: str,
    start: datetime,
    end: datetime,
    workers: int = 2,
    max_failures: int = 5,
    wait_seconds: float = 5.0,
) -> Iterator[MonthResult]:
    """Descarga BID y ASK de todos los meses y entrega cada resultado al terminar.

    Se detiene tras `max_failures` meses fallidos, para no insistir contra un
    servidor caído o que nos bloqueó.
    """
    jobs = [(side, *month) for month in split_months(start, end) for side in SIDES]
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                download_month, fetch, root, pair, timeframe, side, first, last,
                wait_seconds=wait_seconds,
            )
            for side, first, last in jobs
        ]
        for future in as_completed(futures):
            result = future.result()
            yield result
            failures += result.status == "failed"
            if failures >= max_failures:
                pool.shutdown(wait=False, cancel_futures=True)
                return
