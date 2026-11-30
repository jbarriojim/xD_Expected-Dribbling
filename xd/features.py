"""Variables de distancia del freeze frame 360 de cada regate (vectorizado).

Las coordenadas de StatsBomb están en yardas (campo de 120×80). Las distancias
del modelo están pensadas en metros, así que se convierten con YARD_TO_M,
salvo que se pida units="yd" para replicar el TFM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

YARD_TO_M = 0.9144


def frame_features(frames: pd.DataFrame, dribbles: pd.DataFrame,
                   units: str = "m", raw: bool = False) -> pd.DataFrame:
    """Una fila por event_id con la posición del actor y los conteos por distancia.

    frames   : dribble_frames.parquet (ya alineado con el evento)
    dribbles : dribbles.parquet (hace falta frame_status)
    raw=True : deshace la alineación (vuelve a girar los frames «mirrored») para
               reproducir lo que vio el TFM con los frames tal cual los publica StatsBomb.
    """
    f = frames.merge(dribbles[["event_id", "frame_status"]], on="event_id", how="inner")
    if raw:
        m = f.frame_status == "mirrored"
        f.loc[m, "x"] = 120 - f.loc[m, "x"]
        f.loc[m, "y"] = 80 - f.loc[m, "y"]

    scale = YARD_TO_M if units == "m" else 1.0
    actor = (f[f.actor].groupby("event_id")[["x", "y"]].first()
             .rename(columns={"x": "ax", "y": "ay"}))
    o = f[~f.actor].merge(actor, left_on="event_id", right_index=True)
    o["dist"] = np.hypot(o.x - o.ax, o.y - o.ay) * scale

    tm, op = o[o.teammate], o[~o.teammate]
    out = actor.copy()
    out["tm_close"] = (tm.dist < 3).groupby(tm.event_id).sum()
    out["tm_medium"] = ((tm.dist >= 3) & (tm.dist < 5)).groupby(tm.event_id).sum()
    out["tm_far"] = ((tm.dist >= 5) & (tm.dist < 10)).groupby(tm.event_id).sum()
    out["def_vclose"] = (op.dist < 2).groupby(op.event_id).sum()
    out["def_close"] = ((op.dist >= 2) & (op.dist < 5)).groupby(op.event_id).sum()
    out["def_dist"] = op.groupby("event_id").dist.min()
    out["n_visible"] = o.groupby("event_id").size()

    count_cols = ["tm_close", "tm_medium", "tm_far", "def_vclose", "def_close", "n_visible"]
    out[count_cols] = out[count_cols].fillna(0).astype(int)
    out["def_dist"] = out["def_dist"].fillna(10.0)  # sin rivales visibles -> 10 (como el TFM)
    return out.reset_index()
