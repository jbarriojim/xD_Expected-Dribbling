r"""Tablas de jugadores con xD v2 (rehace las tablas 5, 6 y 7 del TFM + ranking RoE).

Usa data/processed/xd_scored.parquet (salida de evaluate_models.py). El xD de
cada regate es la predicción FUERA DE MUESTRA (validación cruzada por
competición): el modelo que puntúa el Mundial 2022 no ha visto el Mundial 2022.

  · Regate difícil = xD en el 20 % más bajo · regate fácil = xD en el 20 % más alto
    (cortes calculados sobre todos los regates de evaluación)
  · RoE (Regates sobre lo Esperado) = completados − suma de xD   (análogo a G − xG)

  python pipeline/player_tables.py --competition "FIFA World Cup" --season 2022
  python pipeline/player_tables.py --gender female --competition "Women's World Cup" --season 2023
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCORED = ROOT / "data" / "processed" / "xd_scored.parquet"
RES = ROOT / "results"


def pct(v):
    return f"{v:.1%}".replace(".", ",")


def num(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def player_summary(df: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    df = df.assign(dificil=df.xd_v2 <= lo, facil=df.xd_v2 >= hi)
    g = df.groupby(["player", "team"])
    s = pd.DataFrame({
        "intentos": g.size(),
        "completados": g.success.sum(),
        "xD": g.xd_v2.sum(),
        "dificiles": g.dificil.sum(),
        "dificiles_ok": g.apply(lambda t: t.success[t.dificil].sum(), include_groups=False),
        "faciles": g.facil.sum(),
        "faciles_ko": g.apply(lambda t: (1 - t.success[t.facil]).sum(), include_groups=False),
    }).reset_index()
    s["exito"] = s.completados / s.intentos
    s["xD_medio"] = s.xD / s.intentos
    s["RoE"] = s.completados - s.xD
    s["RoE_por_intento"] = s.RoE / s.intentos
    s["pct_dificiles"] = s.dificiles / s.intentos
    s["exito_dificiles"] = s.dificiles_ok / s.dificiles.where(s.dificiles > 0)
    s["fallo_dificiles"] = 1 - s.exito_dificiles
    s["fallo_faciles"] = s.faciles_ko / s.faciles.where(s.faciles > 0)
    return s


def md_table(df: pd.DataFrame, cols: dict) -> str:
    out = df[list(cols)].copy()
    for c, (label, fmt) in cols.items():
        if fmt:
            out[c] = out[c].map(lambda v, f=fmt: "—" if pd.isna(v) else f(v))
    return out.rename(columns={c: lab for c, (lab, _) in cols.items()}).to_markdown(index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", default="FIFA World Cup")
    ap.add_argument("--season", default="2022")
    ap.add_argument("--min-intentos", type=int, default=10)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--gender", choices=["male", "female"], default="male",
                    help="female usa data/processed/xd_scored_female.parquet")
    args = ap.parse_args()

    scored = SCORED if args.gender == "male" else SCORED.with_name("xd_scored_female.parquet")
    allev = pd.read_parquet(scored)
    lo, hi = allev.xd_v2.quantile([0.2, 0.8])
    df = allev[(allev.competition == args.competition) & (allev.season == args.season)]
    s = player_summary(df, lo, hi)
    s_min = s[s.intentos >= args.min_intentos]
    N, T = args.top, args.min_intentos

    tag = f"{args.competition} {args.season}"
    slug = tag.lower().replace(" ", "_")
    s.sort_values("RoE", ascending=False).to_csv(RES / f"jugadores_{slug}.csv", index=False)

    base = {"player": ("Jugador/a", None), "team": ("Selección/equipo", None), "intentos": ("Regates", None)}
    sections = [
        (f"## 1. Mejores regateadores: más regates completados de los esperados (RoE)\n\nMínimo {T} regates. "
         "RoE = completados − xD acumulado: cuántos regates de más (o de menos) completó respecto a lo que "
         "completaría un jugador medio con esos mismos regates.",
         s_min.sort_values("RoE", ascending=False).head(N),
         {**base, "completados": ("Completados", None), "xD": ("xD acumulado", num),
          "exito": ("% éxito", pct), "xD_medio": ("xD medio", pct), "RoE": ("RoE", lambda v: f"{v:+.2f}".replace(".", ","))}),
        (f"## 2. Por debajo de lo esperado (RoE más negativo)\n\nMínimo {T} regates.",
         s_min.sort_values("RoE").head(N),
         {**base, "completados": ("Completados", None), "xD": ("xD acumulado", num),
          "exito": ("% éxito", pct), "xD_medio": ("xD medio", pct), "RoE": ("RoE", lambda v: f"{v:+.2f}".replace(".", ","))}),
        (f"## 3. Los más atrevidos: más regates difíciles intentados (tabla 5 del TFM)\n\n"
         f"Difícil = xD ≤ {pct(lo)} (el 20 % de regates con menos probabilidad).",
         s.sort_values(["dificiles", "exito_dificiles"], ascending=False).head(N),
         {**base, "dificiles": ("Difíciles", None), "pct_dificiles": ("% de sus regates", pct),
          "exito_dificiles": ("% éxito en difíciles", pct)}),
        ("## 4. Más regates difíciles fallados (tabla 6 del TFM)",
         s.assign(dif_ko=s.dificiles - s.dificiles_ok).sort_values(["dif_ko", "dificiles"], ascending=False).head(N),
         {**base, "dificiles": ("Difíciles", None), "dif_ko": ("Difíciles fallados", None),
          "fallo_dificiles": ("% fallo en difíciles", pct)}),
        (f"## 5. Más regates fáciles fallados (tabla 7 del TFM)\n\nFácil = xD ≥ {pct(hi)} (el 20 % de regates con más probabilidad).",
         s.sort_values(["faciles_ko", "fallo_faciles"], ascending=False).head(N),
         {**base, "faciles": ("Fáciles", None), "faciles_ko": ("Fáciles fallados", None),
          "fallo_faciles": ("% fallo en fáciles", pct)}),
    ]
    md = [f"# xD v2 · {tag}", "",
          f"{len(df)} regates con 360 · {df.player.nunique()} jugadores · éxito real {pct(df.success.mean())} · "
          f"xD medio {pct(df.xd_v2.mean())}", "",
          "xD fuera de muestra (el modelo no vio esta competición). Datos: Hudl StatsBomb Open Data.", ""]
    for title, data, cols in sections:
        md += [title, "", md_table(data, cols), ""]
    out = RES / f"tablas_{slug}.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
