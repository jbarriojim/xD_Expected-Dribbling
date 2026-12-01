r"""¿Un modelo xD o dos? Masculino aplicado tal cual vs separados (estilo Opta) vs único con género (estilo StatsBomb).

Mismo esquema que en xG:
  · Opta: desde el Mundial femenino 2023, modelo femenino propio (mismas variables, reentrenado).
  · StatsBomb: un único modelo con hombres y mujeres y el género como variable
    (dos modelos separados les rendían peor por tener menos datos cada uno).

Variantes evaluadas (validación cruzada dejando fuera una competición cada vez):
  transfer  : modelo masculino (entrenado con todos los regates masculinos) aplicado a jugadoras
  separados : un modelo y un Z_campo por género
  unico     : un modelo con ambos géneros + es_femenino + es_femenino × zona; Z_campo de cada
              género suavizado hacia el mapa conjunto (K_SHRINK regates «conjuntos» por zona)

  python pipeline/compare_gender_models.py
Salidas: results/comparacion_genero.md · data/processed/xd_gender_compare.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
from evaluate_models import load  # noqa: E402
from xd import ZoneMatrix, build_grid, frame_features, v2  # noqa: E402

PROC, RES = ROOT / "data" / "processed", ROOT / "results"
K_SHRINK = 50
N_BOOT = 1000
RNG = np.random.default_rng(2026)


def prep(gender):
    ev, frames, zdf = load(gender)
    feat = frame_features(frames, ev, units="m").drop(columns=["ax", "ay"])
    ev = ev.merge(feat, on="event_id")
    ev["velocity"], ev["angle"] = ev.carry_speed_kmh, ev.carry_angle_deg
    ev["gender"] = gender
    return ev.reset_index(drop=True), zdf


def shrunk_grid(g_own: pd.DataFrame, g_pool: pd.DataFrame, k: float = K_SHRINK) -> pd.DataFrame:
    g = g_own.copy()
    g["pct_exito"] = (g.exitos + k * g_pool.pct_exito) / (g.intentos + k)
    return g


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def metrics(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, p),
            "xD medio": p.mean(), "éxito real": y.mean(), "desfase (pts)": (p.mean() - y.mean()) * 100}


def boot_diff(y, p_a, p_b, fn, n=N_BOOT):
    """IC 95 % bootstrap (pareado) de fn(y, p_b) − fn(y, p_a)."""
    idx = np.arange(len(y))
    out = []
    for _ in range(n):
        s = RNG.choice(idx, len(idx), replace=True)
        out.append(fn(y[s], p_b[s]) - fn(y[s], p_a[s]))
    return np.percentile(out, [2.5, 97.5])


def main():
    ev_m, z_m = prep("male")
    ev_f, z_f = prep("female")
    print(f"Masculino: {len(ev_m)} regates 360 · Femenino: {len(ev_f)}")

    g_m, g_f = build_grid(z_m), build_grid(z_f)
    g_pool = build_grid(pd.concat([z_m, z_f]))
    speed_default = float(pd.concat([ev_m.velocity, ev_f.velocity]).median())

    # --- Separados (estilo Opta): cada género su Z y su modelo
    F_m = v2.build_features(ev_m, ZoneMatrix(g_m), speed_default)
    F_f = v2.build_features(ev_f, ZoneMatrix(g_f), speed_default)
    y_m, y_f = ev_m.success.to_numpy(), ev_f.success.to_numpy()
    logo = LeaveOneGroupOut()
    ev_m["p_separados"] = cross_val_predict(model(), F_m, y_m, groups=ev_m.competition, cv=logo,
                                            method="predict_proba")[:, 1]
    ev_f["p_separados"] = cross_val_predict(model(), F_f, y_f, groups=ev_f.competition, cv=logo,
                                            method="predict_proba")[:, 1]

    # --- Transfer: modelo masculino completo aplicado a jugadoras (con su Z masculino)
    m_male = model().fit(F_m, y_m)
    ev_f["p_transfer"] = m_male.predict_proba(v2.build_features(ev_f, ZoneMatrix(g_m), speed_default))[:, 1]

    # --- Único con género (estilo StatsBomb)
    def pooled_features(ev, grid, female):
        F = v2.build_features(ev, ZoneMatrix(shrunk_grid(grid, g_pool)), speed_default)
        F["es_femenino"] = female
        F["fem_x_zona"] = female * F.logit_z
        return F
    F_pool = pd.concat([pooled_features(ev_m, g_m, 0), pooled_features(ev_f, g_f, 1)], ignore_index=True)
    y_pool = np.concatenate([y_m, y_f])
    groups = pd.concat([ev_m.competition, ev_f.competition], ignore_index=True)
    p_pool = cross_val_predict(model(), F_pool, y_pool, groups=groups, cv=logo, method="predict_proba")[:, 1]
    ev_m["p_unico"], ev_f["p_unico"] = p_pool[:len(ev_m)], p_pool[len(ev_m):]
    lr_pool = model().fit(F_pool, y_pool)[-1]
    coef_gender = dict(zip(F_pool.columns, lr_pool.coef_[0]))

    # --- Métricas
    rows = []
    for gen, ev, y, variants in [("Femenino", ev_f, y_f, ["p_transfer", "p_separados", "p_unico"]),
                                 ("Masculino", ev_m, y_m, ["p_separados", "p_unico"])]:
        for v in variants:
            rows.append({"fútbol": gen, "variante": v.removeprefix("p_"), **metrics(y, ev[v].to_numpy())})
    tab = pd.DataFrame(rows)
    print(tab.round(3).to_string(index=False))

    auc = lambda y, p: roc_auc_score(y, p)  # noqa: E731
    brier = lambda y, p: brier_score_loss(y, p)  # noqa: E731
    ci = {}
    for gen, ev, y in [("Femenino", ev_f, y_f), ("Masculino", ev_m, y_m)]:
        a, b = ev.p_separados.to_numpy(), ev.p_unico.to_numpy()
        ci[gen] = {"ΔAUC único−separados": boot_diff(y, a, b, auc),
                   "ΔBrier único−separados": boot_diff(y, a, b, brier)}
    a, b = ev_f.p_transfer.to_numpy(), ev_f.p_separados.to_numpy()
    ci["Femenino"]["ΔBrier separados−transfer"] = boot_diff(y_f, a, b, brier)
    for gen, d in ci.items():
        for k, (lo, hi) in d.items():
            print(f"{gen:9s} {k:28s} IC95 [{lo:+.4f}, {hi:+.4f}]")
    print({k: round(v, 3) for k, v in coef_gender.items() if k in ("es_femenino", "fem_x_zona", "logit_z")})

    # --- Salidas
    RES.mkdir(exist_ok=True)
    keep = ["event_id", "gender", "competition", "season", "player", "team", "success",
            "p_separados", "p_unico"]
    pd.concat([ev_m[keep], ev_f[keep + ["p_transfer"]]]).to_parquet(PROC / "xd_gender_compare.parquet", index=False)
    t = tab.copy()
    for c in ["xD medio", "éxito real"]:
        t[c] = t[c].map(lambda v: f"{v:.1%}")
    for c in ["AUC", "Brier", "LogLoss"]:
        t[c] = t[c].map(lambda v: f"{v:.3f}")
    t["desfase (pts)"] = t["desfase (pts)"].map(lambda v: f"{v:+.1f}")
    md = ["# ¿Un modelo xD o dos?", "",
          f"Regates con 360: {len(ev_m):,} masculinos · {len(ev_f):,} femeninos. Validación cruzada dejando "
          "fuera una competición cada vez.".replace(",", "."), "",
          "- transfer: modelo masculino aplicado tal cual a jugadoras",
          "- separados: un modelo y un Z_campo por género (estilo Opta en xG)",
          f"- unico: un modelo con ambos géneros + género como variable e interacción con la zona; "
          f"Z_campo de cada género suavizado hacia el conjunto (K={K_SHRINK}) (estilo StatsBomb en xG)", "",
          t.to_markdown(index=False), "",
          "## Intervalos bootstrap al 95 % (pareados)", ""]
    for gen, d in ci.items():
        for k, (lo, hi) in d.items():
            md.append(f"- {gen} · {k}: [{lo:+.4f}, {hi:+.4f}]")
    md += ["", f"Coeficientes (estandarizados) del modelo único: es_femenino {coef_gender['es_femenino']:+.3f} · "
           f"fem_x_zona {coef_gender['fem_x_zona']:+.3f}"]
    (RES / "comparacion_genero.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
