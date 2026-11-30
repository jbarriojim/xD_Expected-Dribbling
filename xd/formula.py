"""Fórmulas xD = A · (1 − D) · X, vectorizadas sobre un DataFrame.

xd_v1  : réplica EXACTA de xDCalculator.py / .R (lo que generó los resultados del TFM).
xd_v11 : fórmula corregida, unificando memoria y código:
  - Z_campo = matriz empírica de % de éxito por zona (sustituye a la exponencial)
  - V con tope min(v/36, 1)                                  (memoria §2.2.2)
  - M_d = 0.725 − 0.125·cos θ, sin y_factor                  (memoria §2.2.4; las bandas
    ya las recoge la matriz empírica)
  - D_presion = 0.3 + 0.4·(1 − min(d,10)/10)²                (forma del código, que es la que
    cumple «sube mucho de cerca y se estabiliza pasado 5 m»; la de la memoria
    1 − (d/10)² hace lo contrario. Se añade el tope en 10 m: sin él la presión
    volvía a subir con el rival lejos)
  - D_cobertura con tope min(1, ·)                           (memoria §2.3.2)
  - D sin el factor físico M: la fatiga vive en X como F_t   (memoria §2.4.1)
  - X = F_t · M_partido (5 tramos) · T_momento (0.98 desde el 80')  (memoria §2.4)
  - C se mantiene como en el código (la memoria no da coeficientes); la
    calibración v2 decide el signo real de cada término.

Columnas de entrada (las que no estén usan valores por defecto):
  x, y (yardas StatsBomb) · velocity (km/h) · angle (grados, 0 = hacia portería)
  tm_close, tm_medium, tm_far, def_vclose, def_close, def_dist
  minute, attacker_minutes_played, defender_minutes_played, goal_difference
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _col(df, name, default):
    return df[name].fillna(default).to_numpy(float) if name in df else np.full(len(df), default, float)


# --------------------------------------------------------------------------- #
# v1 — réplica del código del TFM
# --------------------------------------------------------------------------- #
def xd_v1(df: pd.DataFrame) -> pd.DataFrame:
    x, y = _col(df, "x", 60), _col(df, "y", 40)
    v, ang = _col(df, "velocity", 15), _col(df, "angle", 15)
    minute = _col(df, "minute", 45)
    att, dfn = _col(df, "attacker_minutes_played", 45), _col(df, "defender_minutes_played", 45)
    gd = _col(df, "goal_difference", 0)

    z = np.where(x < 60, 0.09 * np.exp(0.027 * x), 0.09 * np.exp(0.021 * x) + 0.008 * (x - 60))
    V = 0.5 + 0.3 * (v / 36)
    C = (1 + 0.06 * _col(df, "tm_close", 0)) * (1 + 0.03 * _col(df, "tm_medium", 0)) \
        * (1 + 0.015 * _col(df, "tm_far", 0))
    y_factor = 1 - (np.abs(y - 40) / 40) * 0.3
    Md = 0.725 - 0.125 * np.cos(np.radians(ang)) * y_factor
    A = z * V * C * Md

    Dp = 0.3 + 0.4 * (1 - _col(df, "def_dist", 10) / 10) ** 2
    Dc = 0.7 + 0.15 * _col(df, "def_vclose", 0) + 0.10 * _col(df, "def_close", 0)
    fa, fd = 1 - (att / 90) * 0.15, 1 - (dfn / 90) * 0.15
    M = 0.33 + 0.67 * (fa / fd)
    D = Dp * Dc * M

    tf = np.where(minute <= 75, 1.0, 1.0 + 0.02 * (minute - 75))
    sf = np.select([gd == 0, gd > 0], [1.0, 0.95], 1.05)
    X = 0.99 * tf * sf

    xd = np.clip(A * (1 - D) * X, 0, 1)
    return pd.DataFrame({"xD": xd, "A": A, "D": D, "X": X, "z_campo": z, "V": V, "C": C,
                         "M_d": Md, "D_presion": Dp, "D_cobertura": Dc}, index=df.index)


# --------------------------------------------------------------------------- #
# v1.1 — fórmula corregida
# --------------------------------------------------------------------------- #
def m_partido(gd: np.ndarray) -> np.ndarray:
    """Estado del marcador desde el punto de vista del equipo que regatea (memoria §2.4.2)."""
    return np.select([gd >= 3, gd >= 1, gd == 0, gd == -1], [0.97, 0.98, 1.00, 0.99], 0.98)


def xd_v11(df: pd.DataFrame, zone_matrix) -> pd.DataFrame:
    x, y = _col(df, "x", 60), _col(df, "y", 40)
    v, ang = _col(df, "velocity", 15), _col(df, "angle", 15)
    minute = _col(df, "minute", 45)
    att, dfn = _col(df, "attacker_minutes_played", 45), _col(df, "defender_minutes_played", 45)
    gd = _col(df, "goal_difference", 0)

    z = zone_matrix(x, y)
    V = 0.5 + 0.3 * np.minimum(v / 36, 1)
    C = (1 + 0.06 * _col(df, "tm_close", 0)) * (1 + 0.03 * _col(df, "tm_medium", 0)) \
        * (1 + 0.015 * _col(df, "tm_far", 0))
    Md = 0.725 - 0.125 * np.cos(np.radians(ang))
    A = z * V * C * Md

    d = np.minimum(_col(df, "def_dist", 10), 10)
    Dp = 0.3 + 0.4 * (1 - d / 10) ** 2
    Dc = np.minimum(1.0, 0.7 + 0.15 * _col(df, "def_vclose", 0) + 0.10 * _col(df, "def_close", 0))
    D = Dp * Dc

    ft = lambda m: 0.95 + 0.05 * (1 - (np.minimum(m, 90) / 90) ** 2)  # noqa: E731
    Ft = ft(att) / ft(dfn)
    Mp = m_partido(gd)
    T = np.where(minute >= 80, 0.98, 1.0)
    X = Ft * Mp * T

    xd = np.clip(A * (1 - D) * X, 0, 1)
    return pd.DataFrame({"xD": xd, "A": A, "D": D, "X": X, "z_campo": z, "V": V, "C": C,
                         "M_d": Md, "D_presion": Dp, "D_cobertura": Dc, "F_t": Ft,
                         "M_partido": Mp, "T_momento": T}, index=df.index)
