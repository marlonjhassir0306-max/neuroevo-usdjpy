"""Reglas de horario y spread R1–R3 (PLAN.md §6.6).

Las reglas son externas a la red: ella pide una posición y ellas deciden si la
orden se puede ejecutar. Frenan entradas, nunca salidas.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from neuroevo.data import NEW_YORK
from neuroevo.spread import exceeds_normal, normal_spread, spread_pips

FRIDAY = 4


@dataclass(frozen=True)
class SessionRules:
    """Parámetros de R1–R3. Las horas son minutos desde medianoche, en Nueva York."""

    r1_enabled: bool
    r1_start: int
    r1_end: int
    r2_enabled: bool
    r2_k: float
    r2_weeks: int
    r3_enabled: bool
    r3_time: int


@dataclass(frozen=True)
class ExecutionMask:
    """Qué se permite en la apertura de cada vela."""

    can_enter: np.ndarray  # False: se cancelan las entradas (R1 y R2)
    must_close: np.ndarray  # True: se cierra todo y no se entra (R3)


def _minutes(text: object) -> int:
    """Convierte "16:45" en 1005. Sin comillas, YAML no lo entrega como texto."""
    if not isinstance(text, str) or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", text):
        raise ValueError(f'Hora inválida: {text!r}. Se espera "HH:MM", entre comillas')
    return int(text[:2]) * 60 + int(text[3:])


def _section(config: dict, name: str, keys: set[str]) -> dict:
    """Sección del archivo, con exactamente las claves esperadas."""
    section = config.get(name)
    if not isinstance(section, dict) or set(section) != keys | {"enabled"}:
        raise ValueError(f"La sección {name} debe tener: enabled, {', '.join(sorted(keys))}")
    if not isinstance(section["enabled"], bool):
        raise ValueError(f"{name}: enabled debe ser true o false")
    return section


def load_rules(path: Path) -> SessionRules:
    """Lee `configs/session_rules.yaml` y rechaza valores mal escritos."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("timezone") != NEW_YORK:
        raise ValueError(f"Las horas de las reglas son siempre de {NEW_YORK}")
    r1 = _section(config, "r1_blocked_window", {"start", "end"})
    r2 = _section(config, "r2_spread_filter", {"k", "weeks"})
    r3 = _section(config, "r3_weekend_close", {"time"})
    rules = SessionRules(
        r1_enabled=r1["enabled"],
        r1_start=_minutes(r1["start"]),
        r1_end=_minutes(r1["end"]),
        r2_enabled=r2["enabled"],
        r2_k=float(r2["k"]),
        r2_weeks=int(r2["weeks"]),
        r3_enabled=r3["enabled"],
        r3_time=_minutes(r3["time"]),
    )
    if rules.r1_start >= rules.r1_end:
        raise ValueError("R1: start debe ser anterior a end")
    if rules.r2_k <= 0 or rules.r2_weeks < 1:
        raise ValueError("R2: k y weeks deben ser positivos")
    return rules


def execution_mask(
    candles: pd.DataFrame,
    minutes: int,
    rules: SessionRules,
    history_m15: pd.DataFrame | None = None,
) -> ExecutionMask:
    """Evalúa las reglas en la apertura de cada vela de `minutes` minutos.

    R2 necesita `history_m15`: velas M15 que incluyan las semanas anteriores a
    `candles`. Solo se usan los días previos a cada vela.
    """
    local = candles.index.tz_convert(NEW_YORK)
    clock = np.asarray(local.hour * 60 + local.minute)
    can_enter = np.ones(len(candles), dtype=bool)
    must_close = np.zeros(len(candles), dtype=bool)

    if rules.r1_enabled:
        can_enter &= ~((clock >= rules.r1_start) & (clock < rules.r1_end))
    if rules.r2_enabled:
        if history_m15 is None:
            raise ValueError("R2 está activa y necesita history_m15 para el spread normal")
        normal = normal_spread(history_m15, candles.index, rules.r2_weeks)
        can_enter &= ~exceeds_normal(spread_pips(candles), normal, rules.r2_k).to_numpy()
    if rules.r3_enabled:
        # Se sale en la apertura de la primera vela que ya no cierra antes de la hora límite.
        must_close = np.asarray(local.day_of_week == FRIDAY) & (clock + minutes >= rules.r3_time)
    return ExecutionMask(can_enter, must_close)
