"""Descarga y limpieza de velas BID y ASK de Dukascopy (PLAN.md §5, Fase 1).

Convenciones:
- Todas las fechas llevan zona horaria UTC explícita.
- La hora de una vela marca su INICIO: la vela M15 de las 10:00 se conoce
  completa a las 10:15.
- Cada mes y lado (bid/ask) se guarda en su propio archivo Parquet.
- Los huecos no se rellenan: una vela inventada falsearía la volatilidad.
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

import numpy as np
import pandas as pd

UTC = timezone.utc

# Inicio del test sellado: no se explora ni se evalúa antes de la Fase 5.4.
SEALED_START = datetime(2025, 1, 1, tzinfo=UTC)

# Particiones del plan: [inicio, fin). "test" es el periodo sellado.
PARTITIONS = {
    "dev": (datetime(2015, 1, 1, tzinfo=UTC), datetime(2023, 1, 1, tzinfo=UTC)),
    "val": (datetime(2023, 1, 1, tzinfo=UTC), SEALED_START),
    "test": (SEALED_START, datetime(2026, 12, 1, tzinfo=UTC)),
}

SIDES = ("bid", "ask")
COLUMNS = ["open", "high", "low", "close", "volume"]
PRICES = ["open", "high", "low", "close"]
INSTRUMENTS = {"USDJPY": "USD-JPY"}
TIMEFRAME_MINUTES = {"M15": 15}  # lo que se descarga
AGGREGATED_MINUTES = {"M15": 15, "M30": 30, "H1": 60}  # lo que se construye

NEW_YORK = "America/New_York"
# Festivos (mes, día) en los que es normal que falten velas.
HOLIDAYS = {(12, 24), (12, 25), (12, 26), (12, 31), (1, 1), (1, 2)}
# Límites para huecos en días normales.
MAX_MISSING_RUN = 8  # velas M15 seguidas (2 horas)
MAX_MISSING_SHARE = 0.001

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


# --- Limpieza (Fase 1.2) ---


@dataclass(frozen=True)
class QualityReport:
    """Resultado del control de calidad: qué revisiones pasan y algunos conteos."""

    checks: dict[str, bool]
    counts: dict[str, int]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    @property
    def failed_checks(self) -> list[str]:
        return [name for name, ok in self.checks.items() if not ok]


def is_market_open(index: pd.DatetimeIndex) -> np.ndarray:
    """True si el mercado está abierto: domingo 17:00 a viernes 17:00, Nueva York."""
    local = index.tz_convert(NEW_YORK)
    day, hour = local.day_of_week, local.hour  # lunes = 0
    closed = ((day == 4) & (hour >= 17)) | (day == 5) | ((day == 6) & (hour < 17))
    return np.asarray(~closed)


def remove_closed_market(candles: pd.DataFrame) -> pd.DataFrame:
    """Quita las velas "fantasma", registradas con el mercado cerrado."""
    return candles[is_market_open(candles.index)]


def merge_sides(bid: pd.DataFrame, ask: pd.DataFrame) -> pd.DataFrame:
    """Une BID y ASK en una tabla: bid_open … bid_close, ask_open … ask_close."""
    return pd.concat(
        [bid[PRICES].add_prefix("bid_"), ask[PRICES].add_prefix("ask_")],
        axis=1,
        join="inner",
    )


def aggregate(candles: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Agrupa velas M15 en M30 o H1, sin crear velas donde no hay datos."""
    how = {"open": "first", "high": "max", "low": "min", "close": "last"}
    rules = {f"{side}_{price}": how[price] for side in SIDES for price in PRICES}
    minutes = AGGREGATED_MINUTES[timeframe]
    grouped = candles.resample(f"{minutes}min", label="left", closed="left").agg(rules)
    return grouped.dropna(how="all")


def _missing_candles(
    index: pd.DatetimeIndex, start: datetime, end: datetime
) -> tuple[int, int, int]:
    """Cuenta las M15 que faltan: (en festivos, en días normales, racha más larga)."""
    expected = pd.date_range(start, end, freq="15min", inclusive="left")
    expected = expected[is_market_open(expected)]
    missing = ~expected.isin(index)
    local = expected.tz_convert(NEW_YORK)
    holiday = np.array([key in HOLIDAYS for key in zip(local.month, local.day)])

    longest = run = 0
    unexpected = missing & ~holiday
    for is_missing in unexpected:
        run = run + 1 if is_missing else 0
        longest = max(longest, run)
    return int((missing & holiday).sum()), int(unexpected.sum()), longest


def check_quality(
    bid: pd.DataFrame, ask: pd.DataFrame, start: datetime, end: datetime
) -> QualityReport:
    """Revisa las velas M15 ya filtradas de una partición."""
    both = merge_sides(bid, ask) if bid.index.is_unique and ask.index.is_unique else None
    holiday, unexpected, longest = _missing_candles(bid.index, start, end)
    coherent = all(
        (side["high"] >= side[["open", "close"]].max(axis=1)).all()
        and (side["low"] <= side[["open", "close"]].min(axis=1)).all()
        for side in (bid, ask)
    )
    checks = {
        "sin duplicados": both is not None,
        "ordenadas": bid.index.is_monotonic_increasing and ask.index.is_monotonic_increasing,
        "mismas horas en BID y ASK": bid.index.equals(ask.index),
        "ASK >= BID": both is not None
        and all((both[f"ask_{p}"] >= both[f"bid_{p}"]).all() for p in PRICES),
        "precios coherentes": bool(coherent),
        "sin huecos inesperados": longest <= MAX_MISSING_RUN
        and unexpected <= MAX_MISSING_SHARE * len(bid),
    }
    counts = {
        "velas M15": len(bid),
        "faltan en festivos": holiday,
        "faltan en días normales": unexpected,
        "racha más larga": longest,
    }
    return QualityReport({name: bool(ok) for name, ok in checks.items()}, counts)


def processed_path(root: Path, pair: str, timeframe: str, partition: str) -> Path:
    """Ruta de la tabla limpia. El test sellado va en una carpeta aparte."""
    base = root / "sealed" if partition == "test" else root
    return base / f"{pair}_{timeframe}_{partition}.parquet"


def build_partition(
    raw_root: Path, processed_root: Path, pair: str, partition: str
) -> QualityReport:
    """Limpia una partición y guarda M15, M30 y H1 solo si pasa el control."""
    start, end = PARTITIONS[partition]
    sides = {}
    ghosts = 0
    for side in SIDES:
        raw = pd.concat(
            pd.read_parquet(raw_path(raw_root, pair, "M15", side, month))
            for month, _ in split_months(start, end)
        )
        sides[side] = remove_closed_market(raw)
        ghosts = max(ghosts, len(raw) - len(sides[side]))

    report = check_quality(sides["bid"], sides["ask"], start, end)
    report.counts["fantasma quitadas"] = ghosts
    if not report.passed:
        return report

    candles = merge_sides(sides["bid"], sides["ask"])
    for timeframe in AGGREGATED_MINUTES:
        path = processed_path(processed_root, pair, timeframe, partition)
        path.parent.mkdir(parents=True, exist_ok=True)
        aggregate(candles, timeframe).to_parquet(path)
    return report


def load_candles(
    processed_root: Path,
    pair: str,
    timeframe: str,
    partition: str,
    unlock_sealed: bool = False,
) -> pd.DataFrame:
    """Carga una tabla limpia. El test sellado exige pedirlo explícitamente."""
    if partition not in PARTITIONS:
        raise ValueError(f"Partición desconocida: {partition}")
    if partition == "test" and not unlock_sealed:
        raise PermissionError("El test está sellado hasta la Fase 5.4 (PLAN.md §5)")
    return pd.read_parquet(processed_path(processed_root, pair, timeframe, partition))
