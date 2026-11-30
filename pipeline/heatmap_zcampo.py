r"""Mapa de calor empírico de regates (18×9 = 162 zonas) para recalibrar Z_campo.

Lee data/processed/dribbles{suffix}.parquet y genera:
  data/processed/zcampo_empirico_18x9{tag}.csv   matriz por zona (intentos, éxitos, % bruto y suavizado)
  figures/heatmap_regates{tag}.png               intentos · % de éxito · Z_campo del código actual

El % de éxito se suaviza por zona con un prior beta centrado en la media global
(equivale a añadir K regates «medios» a cada zona): las zonas con pocos intentos
se acercan a la media en vez de dar 0 % o 100 %.

  python pipeline/heatmap_zcampo.py --suffix _all --gender male
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mplsoccer import Pitch

import statsbomb_open as sb

NX, NY = 18, 9
L, W = 120.0, 80.0
K_PRIOR = 20  # fuerza del suavizado (regates «medios» añadidos por zona)

SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#b8262a", "#ec4647", "#efefef", "#338ced", "#1757ac"])
INK, INK_SOFT = "#1f1f1f", "#6b6b6b"


def zcampo_codigo(x: np.ndarray) -> np.ndarray:
    """Z_campo tal y como está hoy en xDCalculator.py / .R (solo depende de x)."""
    return np.where(x < 60, 0.09 * np.exp(0.027 * x), 0.09 * np.exp(0.021 * x) + 0.008 * (x - 60))


def build_grid(df: pd.DataFrame) -> pd.DataFrame:
    ix = np.clip((df.x / L * NX).astype(int), 0, NX - 1)
    iy = np.clip((df.y / W * NY).astype(int), 0, NY - 1)
    g = (df.assign(ix=ix, iy=iy).groupby(["ix", "iy"]).success.agg(intentos="size", exitos="sum")
         .reindex(pd.MultiIndex.from_product([range(NX), range(NY)], names=["ix", "iy"]), fill_value=0)
         .reset_index())
    p0 = df.success.mean()
    g["pct_exito_bruto"] = np.where(g.intentos > 0, g.exitos / g.intentos.replace(0, np.nan), np.nan)
    g["pct_exito"] = (g.exitos + K_PRIOR * p0) / (g.intentos + K_PRIOR)
    g["pct_intentos"] = g.intentos / g.intentos.sum()
    g["x0"], g["x1"] = g.ix * L / NX, (g.ix + 1) * L / NX
    g["y0"], g["y1"] = g.iy * W / NY, (g.iy + 1) * W / NY
    g["zcampo_codigo"] = zcampo_codigo((g.x0 + g.x1) / 2)
    return g


def _matrix(g: pd.DataFrame, col: str) -> np.ndarray:
    # mplsoccer bin_statistic espera shape (ny, nx)
    return g.pivot(index="iy", columns="ix", values=col).to_numpy()


def plot(g: pd.DataFrame, df: pd.DataFrame, title_scope: str, out_png):
    pitch = Pitch(pitch_type="statsbomb", line_color="#9a9a9a", linewidth=1, line_zorder=3)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2), layout="constrained")
    fig.patch.set_facecolor("white")
    bins = (NX, NY)
    stat = pitch.bin_statistic(df.x, df.y, statistic="count", bins=bins)  # plantilla de geometría
    p0 = df.success.mean()

    panels = [
        ("pct_intentos", "Dónde se intenta regatear", "% de los intentos", SEQ, None, "{:.1%}"),
        ("pct_exito", "% de éxito por zona (suavizado)", f"% de éxito · media {p0:.0%}",
         DIV, TwoSlopeNorm(vmin=g.pct_exito.min(), vcenter=p0, vmax=g.pct_exito.max()), "{:.0%}"),
        ("zcampo_codigo", "Z_campo actual (fórmula del código)", "valor de Z_campo", SEQ, None, "{:.2f}"),
    ]
    for ax, (col, ttl, cbl, cmap, norm, fmt) in zip(axes, panels):
        pitch.draw(ax=ax)
        stat["statistic"] = _matrix(g, col)
        hm = pitch.heatmap(stat, ax=ax, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.6, zorder=1)
        if col == "pct_exito":
            stat["statistic"] = stat["statistic"] * 100
            pitch.label_heatmap(stat, ax=ax, str_format="{:.0f}", fontsize=7, color=INK,
                                ha="center", va="center", zorder=4)
        cb = fig.colorbar(hm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.10)
        cb.set_label(cbl, color=INK_SOFT, fontsize=10)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=INK_SOFT, labelsize=8)
        if col != "zcampo_codigo":
            cb.ax.xaxis.set_major_formatter(plt.FuncFormatter((lambda v, _: f"{v:.1%}") if col == "pct_intentos" else (lambda v, _: f"{v:.0%}")))
        ax.set_title(ttl, color=INK, fontsize=13, loc="left")
        ax.annotate("", xy=(75, 83), xytext=(45, 83), annotation_clip=False,
                    arrowprops=dict(arrowstyle="->", color=INK_SOFT, lw=1.2))
        ax.text(60, 86.5, "dirección de ataque", ha="center", color=INK_SOFT, fontsize=8)

    fig.suptitle(f"Regates reales · {title_scope} · {len(df):,} intentos".replace(",", "."),
                 color=INK, fontsize=16, x=0.01, ha="left")
    fig.supxlabel("Datos: Hudl StatsBomb Open Data · Matriz 18×9 · % suavizado con prior beta "
             f"(K={K_PRIOR}) · Jaime Barrio — xD Expected Dribbling", color=INK_SOFT, fontsize=9, x=0.01, ha="left")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="sufijo de dribbles{suffix}.parquet")
    ap.add_argument("--gender", choices=["male", "female", "all"], default="male")
    ap.add_argument("--desde", type=int, default=None,
                    help="año inicial de temporada (p. ej. 2015 -> desde 2015/2016)")
    args = ap.parse_args()

    df = pd.read_parquet(sb.REPO_ROOT / "data" / "processed" / f"dribbles{args.suffix}.parquet")
    comps = sb.competitions()[["competition_id", "competition_gender"]].drop_duplicates()
    df = df.merge(comps, on="competition_id", how="left")
    if args.gender != "all":
        df = df[df.competition_gender == args.gender]
    if args.desde:
        df = df[df.season.str[:4].astype(int) >= args.desde]
    scope = {"male": "fútbol masculino", "female": "fútbol femenino", "all": "todas las competiciones"}[args.gender]
    if args.desde:
        scope += f" · desde {args.desde}/{str(args.desde + 1)[2:]}"

    g = build_grid(df)
    tag = f"{args.suffix}_{args.gender}" + (f"_desde{args.desde}" if args.desde else "")
    out_csv = sb.REPO_ROOT / "data" / "processed" / f"zcampo_empirico_18x9{tag}.csv"
    g.to_csv(out_csv, index=False)
    plot(g, df, scope, sb.REPO_ROOT / "figures" / f"heatmap_regates{tag}.png")

    rho = g[["pct_exito", "zcampo_codigo"]].corr(method="spearman").iloc[0, 1]
    print(f"{len(df)} regates · {df.match_id.nunique()} partidos · éxito medio {df.success.mean():.1%}")
    print(f"% éxito por zona (suavizado): min {g.pct_exito.min():.1%} · max {g.pct_exito.max():.1%}")
    print(f"Correlación de Spearman entre el % real y el Z_campo del código: {rho:.2f}")
    print(f"-> {out_csv}")


if __name__ == "__main__":
    main()
