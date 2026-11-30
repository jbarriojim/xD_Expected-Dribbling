"""Matriz empírica de Z_campo (18×9 zonas sobre el campo StatsBomb de 120×80)."""
from __future__ import annotations

import numpy as np
import pandas as pd

NX, NY = 18, 9
L, W = 120.0, 80.0
K_PRIOR = 20  # suavizado beta: K regates «medios» añadidos a cada zona


def zone_index(x, y):
    ix = np.clip((np.asarray(x, float) / L * NX).astype(int), 0, NX - 1)
    iy = np.clip((np.asarray(y, float) / W * NY).astype(int), 0, NY - 1)
    return ix, iy


def build_grid(df: pd.DataFrame, k_prior: float = K_PRIOR) -> pd.DataFrame:
    """Intentos, éxitos y % de éxito (bruto y suavizado) por zona. df necesita x, y, success."""
    ix, iy = zone_index(df.x, df.y)
    full = pd.MultiIndex.from_product([range(NX), range(NY)], names=["ix", "iy"])
    g = (df.assign(ix=ix, iy=iy).groupby(["ix", "iy"]).success.agg(intentos="size", exitos="sum")
         .reindex(full, fill_value=0).reset_index())
    p0 = df.success.mean()
    g["pct_exito_bruto"] = g.exitos / g.intentos.replace(0, np.nan)
    g["pct_exito"] = (g.exitos + k_prior * p0) / (g.intentos + k_prior)
    g["pct_intentos"] = g.intentos / g.intentos.sum()
    g["x0"], g["x1"] = g.ix * L / NX, (g.ix + 1) * L / NX
    g["y0"], g["y1"] = g.iy * W / NY, (g.iy + 1) * W / NY
    return g


class ZoneMatrix:
    """Consulta de Z_campo empírico para una posición (x, y)."""

    def __init__(self, grid: pd.DataFrame):
        self.m = np.full((NX, NY), np.nan)
        self.m[grid.ix.to_numpy(), grid.iy.to_numpy()] = grid.pct_exito.to_numpy()

    @classmethod
    def from_csv(cls, path) -> "ZoneMatrix":
        return cls(pd.read_csv(path))

    def __call__(self, x, y) -> np.ndarray:
        ix, iy = zone_index(x, y)
        return self.m[ix, iy]
