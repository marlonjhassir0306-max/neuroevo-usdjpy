"""Perfil de spread por hora y día, y su valor "normal" reciente (PLAN.md §6.6).

Las horas y los días son siempre los de Nueva York. El spread se mide en la
apertura de la vela, que es cuando se ejecutan las órdenes.
"""

import numpy as np
import pandas as pd

from neuroevo.data import NEW_YORK

PIP = 0.01  # en USD/JPY, 1 pip = 0.01 yenes
WINDOW_WEEKS = 12


def spread_pips(candles: pd.DataFrame) -> pd.Series:
    """Spread en la apertura de cada vela, en pips."""
    return ((candles["ask_open"] - candles["bid_open"]) / PIP).rename("spread")


def spread_profile(m15: pd.DataFrame) -> pd.DataFrame:
    """Mediana, percentil 95 y número de velas por día (lunes = 0) y hora.

    Es descriptivo: resume todo el periodo, así que no sirve para decidir
    operaciones dentro de él (sería look-ahead).
    """
    local = m15.index.tz_convert(NEW_YORK)
    groups = spread_pips(m15).groupby([local.day_of_week, local.hour])
    profile = pd.DataFrame(
        {"median": groups.median(), "p95": groups.quantile(0.95), "count": groups.size()}
    )
    return profile.rename_axis(["weekday", "hour"])


def normal_spread(
    history_m15: pd.DataFrame, target: pd.DatetimeIndex, weeks: int = WINDOW_WEEKS
) -> pd.Series:
    """Spread normal para cada hora de `target`, usando solo días anteriores.

    Es la mediana de las M15 de esa misma hora y día de la semana en las `weeks`
    semanas previas, sin incluir el día actual. Si hay menos de la mitad de los
    días esperados, devuelve NaN: no se inventa un valor normal.
    """
    past_local = history_m15.index.tz_convert(NEW_YORK)
    past = pd.DataFrame(
        {
            "day": past_local.tz_localize(None).normalize(),
            "weekday": past_local.day_of_week,
            "hour": past_local.hour,
            "spread": spread_pips(history_m15).to_numpy(),
        }
    )
    cells = {cell: group for cell, group in past.groupby(["weekday", "hour"])}

    local = target.tz_convert(NEW_YORK)
    wanted = pd.DataFrame({"day": local.tz_localize(None).normalize(), "hour": local.hour})
    result = np.full(len(target), np.nan)
    window = pd.Timedelta(weeks=weeks)
    for (day, hour), rows in wanted.groupby(["day", "hour"]).indices.items():
        group = cells.get((day.day_of_week, hour))
        if group is None:
            continue
        first = group["day"].searchsorted(day - window, side="left")
        last = group["day"].searchsorted(day, side="left")  # excluye el día actual
        recent = group.iloc[first:last]
        if 2 * recent["day"].nunique() >= weeks:
            result[rows] = np.median(recent["spread"].to_numpy())
    return pd.Series(result, index=target, name="normal_spread")


def exceeds_normal(spread: pd.Series, normal: pd.Series, k: float) -> pd.Series:
    """True si el spread supera k veces el normal. Sin valor normal, es False.

    La tolerancia evita un error de redondeo: 3 × 0.3 da 0.8999… en el
    computador, y un spread de 0.9 (igual al límite) contaría como mayor.
    """
    return spread > k * normal + 1e-6
