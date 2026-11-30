"""xD v2: regresión logística sobre los factores del modelo A · (1 − D) · X.

Los parámetros viven en model/xd_v2.json (media y desviación de cada variable,
coeficientes e intercepto), de modo que Python y R calculan exactamente lo mismo.

Entrada por regate (las ausentes toman el valor por defecto):
  x, y (yardas StatsBomb, ya en dirección de ataque) · velocity (km/h, NaN si no hay conducción previa)
  angle (grados, 0 = hacia portería) · tm_close, tm_medium, tm_far · def_dist (m) · def_vclose, def_close
  goal_difference · minute · attacker_minutes_played · defender_minutes_played
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
FEATURES = ["logit_z", "speed", "speed_missing", "cos_angle", "tm_close", "tm_medium", "tm_far",
            "def_dist", "def_vclose", "def_close", "gd_win", "gd_lose", "late", "fatigue_diff"]
SPEED_DEFAULT = 13.0  # mediana de la velocidad de conducción previa en los datos de ajuste


def _get(df, name, default):
    return df[name] if name in df else pd.Series(default, index=df.index, dtype=float)


def build_features(df: pd.DataFrame, zone_matrix, speed_default: float = SPEED_DEFAULT) -> pd.DataFrame:
    z = np.clip(zone_matrix(df.x, df.y), 1e-3, 1 - 1e-3)
    vel = _get(df, "velocity", np.nan).astype(float)
    ang = _get(df, "angle", np.nan).astype(float)
    gd = _get(df, "goal_difference", 0).fillna(0)
    return pd.DataFrame({
        "logit_z": np.log(z / (1 - z)),
        "speed": vel.fillna(speed_default).clip(0, 36),
        "speed_missing": vel.isna().astype(int),
        "cos_angle": np.cos(np.radians(ang.fillna(90))),
        "tm_close": _get(df, "tm_close", 0), "tm_medium": _get(df, "tm_medium", 0),
        "tm_far": _get(df, "tm_far", 0),
        "def_dist": _get(df, "def_dist", 10).fillna(10).clip(upper=10),
        "def_vclose": _get(df, "def_vclose", 0), "def_close": _get(df, "def_close", 0),
        "gd_win": (gd > 0).astype(int), "gd_lose": (gd < 0).astype(int),
        "late": (_get(df, "minute", 45) >= 80).astype(int),
        "fatigue_diff": (_get(df, "attacker_minutes_played", 45).fillna(45)
                         - _get(df, "defender_minutes_played", 45).fillna(45)) / 90,
    }, index=df.index)[FEATURES]


def save_params(path, scaler, lr, speed_default: float, meta: dict):
    params = {
        "features": FEATURES,
        "mean": dict(zip(FEATURES, scaler.mean_.tolist())),
        "scale": dict(zip(FEATURES, scaler.scale_.tolist())),
        "coef": dict(zip(FEATURES, lr.coef_[0].tolist())),
        "intercept": float(lr.intercept_[0]),
        "speed_default": speed_default,
        **meta,
    }
    Path(path).write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")


def load_params(path=MODEL_DIR / "xd_v2.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict(df: pd.DataFrame, zone_matrix, params: dict | None = None) -> np.ndarray:
    p = params or load_params()
    F = build_features(df, zone_matrix, p["speed_default"])
    eta = p["intercept"] + sum(p["coef"][f] * (F[f] - p["mean"][f]) / p["scale"][f] for f in FEATURES)
    return (1 / (1 + np.exp(-eta))).to_numpy()
