r"""Evalúa xD v1 (TFM), v1.1 (corregida) y v2 (calibrada) contra el resultado real.

Separación de datos (sin fugas):
  · Z_campo empírico  <- regates masculinos desde 2015/16 de partidos SIN 360
  · Evaluación         <- regates masculinos CON 360 (frame alineado)
  · v2 (logística)     <- validación cruzada dejando fuera una competición cada vez

  python pipeline/evaluate_models.py
Salidas: model/zcampo_18x9.csv · model/xd_v2.json · results/evaluacion_modelos.md · results/v2_coeficientes.csv ·
         figures/calibracion_modelos.png · data/processed/xd_scored.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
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
import statsbomb_open as sb  # noqa: E402
from xd import ZoneMatrix, build_grid, frame_features, v2, xd_v1, xd_v11  # noqa: E402

PROC, RES, FIG, MODEL = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures", ROOT / "model"
INK, INK_SOFT, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
SERIES = {"v1 (TFM)": "#9a9a9a", "v1.1 (corregida)": "#338ced", "v2 (calibrada)": "#ec7a1c"}

def load():
    d = pd.read_parquet(PROC / "dribbles_all.parquet")
    f = pd.read_parquet(PROC / "dribble_frames_all.parquet")
    g = sb.competitions()[["competition_id", "competition_gender"]].drop_duplicates()
    d = d.merge(g, on="competition_id")
    d = d[d.competition_gender == "male"]
    ev = d[d.frame_status.isin(["ok", "mirrored"])].copy()
    zdf = d[(~d.match_id.isin(ev.match_id)) & (d.season.str[:4].astype(int) >= 2015)]
    return ev, f, zdf


def metrics(y, p) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, p),
            "xD medio": p.mean(), "éxito real": y.mean()}


def main():
    ev, frames, zdf = load()
    print(f"Evaluación: {len(ev)} regates 360 · Z_campo con {len(zdf)} regates sin 360")
    grid = build_grid(zdf)
    zm = ZoneMatrix(grid)

    # --- v1 tal cual el TFM: frames crudos, yardas, velocidad/ángulo 15, minutos = minuto, marcador 0
    raw = frame_features(frames, ev, units="yd", raw=True).rename(columns={"ax": "x", "ay": "y"})
    tfm = ev[["event_id", "minute"]].merge(raw, on="event_id")
    tfm["attacker_minutes_played"] = tfm["defender_minutes_played"] = tfm["minute"]
    ev = ev.merge(tfm[["event_id"]].assign(xd_v1_tfm=xd_v1(tfm).xD.to_numpy()), on="event_id")

    # --- Variables reales: frames alineados, metros, contexto del pipeline
    feat = frame_features(frames, ev, units="m")
    X = ev.merge(feat.drop(columns=["ax", "ay"]), on="event_id")
    X["velocity"] = X.carry_speed_kmh
    X["angle"] = X.carry_angle_deg
    ev = X
    ev["xd_v1_real"] = xd_v1(ev).xD.to_numpy()          # mismo código, pero con frames bien orientados
    v11 = xd_v11(ev, zm)
    ev["xd_v11"] = v11.xD.to_numpy()

    # --- v2: logística sobre los mismos factores (xd/v2.py)
    speed_default = float(ev.velocity.median())
    F = v2.build_features(ev, zm, speed_default)
    y = ev.success.to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    ev["xd_v2"] = cross_val_predict(model, F, y, groups=ev.competition, cv=LeaveOneGroupOut(),
                                    method="predict_proba")[:, 1]
    model.fit(F, y)
    lr = model[-1]
    coefs = pd.DataFrame({"variable": v2.FEATURES, "coef_estandarizado": lr.coef_[0],
                          "odds_ratio_1sd": np.exp(lr.coef_[0])}).sort_values("coef_estandarizado")

    # Modelo final exportado (Python y R leen estos dos ficheros)
    MODEL.mkdir(exist_ok=True)
    grid.to_csv(MODEL / "zcampo_18x9.csv", index=False)
    v2.save_params(MODEL / "xd_v2.json", model[0], lr, speed_default, {
        "trained_on": f"{len(ev)} regates masculinos StatsBomb 360 ({', '.join(sorted(ev.competition.unique()))})",
        "zcampo": f"matriz 18x9 con {len(zdf)} regates masculinos 2015+ sin 360",
    })
    assert np.allclose(v2.predict(ev, zm), model.predict_proba(F)[:, 1]), "v2.predict no reproduce sklearn"

    # --- Métricas
    cols = {"v1 tal cual TFM (frames sin girar)": "xd_v1_tfm", "v1 (TFM) con frames girados": "xd_v1_real",
            "v1.1 (corregida)": "xd_v11", "v2 (calibrada, CV por competición)": "xd_v2"}
    tab = pd.DataFrame({k: metrics(y, ev[c].to_numpy()) for k, c in cols.items()}).T
    base = brier_score_loss(y, np.full(len(y), y.mean()))
    print(tab.round(3).to_string())
    print(f"Brier de referencia (predecir siempre la media): {base:.3f}")
    print(coefs.round(3).to_string(index=False))

    # --- Salidas
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    coefs.to_csv(RES / "v2_coeficientes.csv", index=False)
    keep = ["match_id", "event_id", "competition", "season", "match_date", "home_team", "away_team",
            "team", "player_id", "player", "position", "minute", "x", "y", "success",
            "xd_v1_tfm", "xd_v1_real", "xd_v11", "xd_v2"]
    ev[keep].to_parquet(PROC / "xd_scored.parquet", index=False)
    calibration_plot(ev, y)
    write_report(tab, base, coefs, len(ev), len(zdf))


def calibration_plot(ev, y):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, zorder=0)
    for (name, color), col in zip(SERIES.items(), ["xd_v1_real", "xd_v11", "xd_v2"]):
        p = ev[col].to_numpy()
        q = pd.qcut(p, 10, duplicates="drop")
        cal = pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).mean()
        ax.plot(cal.p, cal.y, marker="o", ms=6, lw=2, color=color, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="xD predicho (media del decil)", ylabel="% de éxito real")
    ax.set_title("Calibración por deciles", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    for (name, color), col in zip(SERIES.items(), ["xd_v1_real", "xd_v11", "xd_v2"]):
        ax.hist(ev[col], bins=50, range=(0, 1), histtype="step", lw=2, color=color, label=name)
    ax.set(xlabel="xD", ylabel="regates")
    ax.set_title("Distribución del xD", loc="left", color=INK)
    for a in axes:
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK_SOFT)
    fig.suptitle("xD frente al resultado real · regates 360 masculinos", x=0.01, ha="left", color=INK)
    fig.savefig(FIG / "calibracion_modelos.png", dpi=160)
    plt.close(fig)


def write_report(tab, base, coefs, n_eval, n_z):
    t = tab.copy()
    for c in ["xD medio", "éxito real"]:
        t[c] = t[c].map(lambda v: f"{v:.1%}")
    for c in ["AUC", "Brier", "LogLoss"]:
        t[c] = t[c].map(lambda v: f"{v:.3f}")
    md = [
        "# Evaluación de xD contra el resultado real", "",
        f"- Evaluación: **{n_eval:,}** regates masculinos con frame 360 alineado".replace(",", "."),
        f"- Z_campo empírico construido con **{n_z:,}** regates de partidos sin 360 (sin solape)".replace(",", "."),
        "- v2: regresión logística, validación cruzada dejando fuera una competición cada vez", "",
        t.to_markdown(), "",
        f"Brier de referencia (predecir siempre la media): {base:.3f}. AUC 0,5 = azar.", "",
        "## Coeficientes de v2 (variables estandarizadas)", "",
        coefs.round(3).to_markdown(index=False), "",
        "Coeficiente > 0 = la variable aumenta la probabilidad de éxito.",
    ]
    (RES / "evaluacion_modelos.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
