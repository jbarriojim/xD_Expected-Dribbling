r"""Extrae todos los regates (type 'Dribble') de StatsBomb Open Data a parquet.

Salidas (data/processed/):
  dribbles.parquet        una fila por regate, con contexto (marcador, minutos
                          en campo de atacante y defensor, conducción previa ->
                          velocidad y ángulo, alineación del frame 360...)
  dribble_frames.parquet  jugadores del freeze frame 360 de cada regate, ya
                          alineados con la orientación del evento

Ejemplos:
  python pipeline/build_dribbles.py --competitions 360
  python pipeline/build_dribbles.py --competitions 55/282 43/106
  python pipeline/build_dribbles.py --competitions all      # todo el open data
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import statsbomb_open as sb

OUT_DIR = sb.REPO_ROOT / "data" / "processed"
GOAL = (120.0, 40.0)
YARD_TO_M = 0.9144
MAX_SPEED_KMH = 40.0


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _name(d: dict | None, key: str = "name"):
    return d.get(key) if isinstance(d, dict) else None


def _angle_to_goal(x0, y0, x1, y1) -> float | None:
    """Ángulo (grados, 0 = directo a portería, 180 = hacia atrás) entre la
    dirección del movimiento y la línea jugador -> centro de portería rival."""
    mx, my = x1 - x0, y1 - y0
    gx, gy = GOAL[0] - x0, GOAL[1] - y0
    nm, ng = math.hypot(mx, my), math.hypot(gx, gy)
    if nm < 1e-6 or ng < 1e-6:
        return None
    cos = max(-1.0, min(1.0, (mx * gx + my * gy) / (nm * ng)))
    return math.degrees(math.acos(cos))


def _align_frame(event_loc, frame):
    """Los frames 360 a veces vienen girados 180° respecto al evento.
    Devuelve (frame_alineado, estado) con estado en ok / mirrored / misaligned / no_actor."""
    actor = next((p for p in frame if p.get("actor")), None)
    if actor is None:
        return frame, "no_actor"
    ex, ey = event_loc
    ax, ay = actor["location"]
    d = math.hypot(ax - ex, ay - ey)
    dm = math.hypot(ax - (120 - ex), ay - (80 - ey))
    if d <= 3:
        return frame, "ok"
    if dm <= 5:
        flipped = [{**p, "location": [120 - p["location"][0], 80 - p["location"][1]]} for p in frame]
        return flipped, "mirrored"
    return frame, "misaligned"


# --------------------------------------------------------------------------- #
# Procesado de un partido
# --------------------------------------------------------------------------- #
def process_match(match: dict) -> tuple[list[dict], list[dict]]:
    mid = int(match["match_id"])
    evs = sorted(sb.events(mid), key=lambda e: e["index"])
    if not evs:
        return [], []
    try:
        frames = {f["event_uuid"]: f for f in sb.frames360(mid)}
    except RuntimeError as err:  # p. ej. 3845506: JSON corrupto en el propio repo de StatsBomb
        print(f"  ! partido {mid}: 360 ilegible, se usan solo eventos ({err.__cause__})")
        frames = {}
    by_id = {e["id"]: e for e in evs}

    # Minuto de entrada al campo de cada jugador (titular = 0, suplente = minuto del cambio)
    entry_min: dict[int, int] = {}
    for e in evs:
        t = e["type"]["name"]
        if t == "Starting XI":
            for p in e.get("tactics", {}).get("lineup", []):
                entry_min[p["player"]["id"]] = 0
        elif t == "Substitution":
            rep = e.get("substitution", {}).get("replacement")
            if rep:
                entry_min[rep["id"]] = e["minute"]

    teams = {match["home_team.home_team_id"], match["away_team.away_team_id"]}
    goals = {tid: 0 for tid in teams}

    drib_rows, frame_rows = [], []
    for i, e in enumerate(evs):
        t = e["type"]["name"]
        team_id = e["team"]["id"]

        if t == "Dribble" and "location" in e:
            x, y = e["location"]
            opp_id = next((tid for tid in teams if tid != team_id), None)
            d = e.get("dribble", {})

            # Defensor superado ('Dribbled Past') o rival que disputa (Duel)
            defender = None
            for rid in e.get("related_events", []):
                r = by_id.get(rid)
                if r and r["type"]["name"] in ("Dribbled Past", "Duel") and r["team"]["id"] != team_id:
                    defender = r
                    if r["type"]["name"] == "Dribbled Past":
                        break

            # Conducción previa del mismo jugador -> velocidad y ángulo
            carry = None
            for j in range(i - 1, max(i - 6, -1), -1):
                c = evs[j]
                if c["type"]["name"] == "Carry" and c.get("player", {}).get("id") == e["player"]["id"]:
                    carry = c
                    break
                if c.get("possession") != e.get("possession"):
                    break
            carry_speed = carry_angle = carry_len = carry_dur = None
            if carry:
                cx0, cy0 = carry["location"]
                cx1, cy1 = carry["carry"]["end_location"][:2]
                carry_len = math.hypot(cx1 - cx0, cy1 - cy0) * YARD_TO_M
                carry_dur = carry.get("duration") or 0
                if carry_dur > 0.2:
                    carry_speed = carry_len / carry_dur * 3.6
                    if carry_speed > MAX_SPEED_KMH:  # duraciones mal registradas
                        carry_speed = None
                carry_angle = _angle_to_goal(cx0, cy0, cx1, cy1)

            ff = frames.get(e["id"])
            frame_status = "no_360"
            if ff:
                aligned, frame_status = _align_frame((x, y), ff["freeze_frame"])
                if frame_status in ("ok", "mirrored"):
                    for p in aligned:
                        frame_rows.append({
                            "match_id": mid, "event_id": e["id"],
                            "teammate": p["teammate"], "actor": p["actor"], "keeper": p["keeper"],
                            "x": p["location"][0], "y": p["location"][1],
                        })

            att_entry = entry_min.get(e["player"]["id"])
            def_pl = defender.get("player") if defender else None
            def_entry = entry_min.get(def_pl["id"]) if def_pl else None

            drib_rows.append({
                "match_id": mid,
                "competition_id": match["competition.competition_id"],
                "competition": match["competition.competition_name"],
                "season_id": match["season.season_id"],
                "season": match["season.season_name"],
                "match_date": match["match_date"],
                "home_team": match["home_team.home_team_name"],
                "away_team": match["away_team.away_team_name"],
                "event_id": e["id"],
                "period": e["period"], "minute": e["minute"], "second": e["second"],
                "team": e["team"]["name"], "player_id": e["player"]["id"], "player": e["player"]["name"],
                "position": _name(e.get("position")),
                "play_pattern": _name(e.get("play_pattern")),
                "x": x, "y": y,
                "outcome": _name(d.get("outcome")),
                "success": int(_name(d.get("outcome")) == "Complete"),
                "nutmeg": bool(d.get("nutmeg", False)),
                "overrun": bool(d.get("overrun", False)),
                "no_touch": bool(d.get("no_touch", False)),
                "under_pressure": bool(e.get("under_pressure", False)),
                "goals_for": goals.get(team_id, 0),
                "goals_against": goals.get(opp_id, 0),
                "goal_difference": goals.get(team_id, 0) - goals.get(opp_id, 0),
                "attacker_minutes_played": None if att_entry is None else max(e["minute"] - att_entry, 0),
                "defender_id": def_pl["id"] if def_pl else None,
                "defender": def_pl["name"] if def_pl else None,
                "defender_position": _name(defender.get("position")) if defender else None,
                "defender_minutes_played": None if def_entry is None else max(e["minute"] - def_entry, 0),
                "carry_length_m": carry_len, "carry_duration_s": carry_dur,
                "carry_speed_kmh": carry_speed, "carry_angle_deg": carry_angle,
                "has_360": ff is not None,
                "frame_status": frame_status,
                "visible_area": json.dumps(ff["visible_area"]) if ff else None,
            })

        # Marcador: se actualiza DESPUÉS de procesar el evento (el regate ve el marcador previo)
        if e["period"] < 5:
            if t == "Shot" and _name(e.get("shot", {}).get("outcome")) == "Goal":
                goals[team_id] = goals.get(team_id, 0) + 1
            elif t == "Own Goal For":
                goals[team_id] = goals.get(team_id, 0) + 1

    return drib_rows, frame_rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def resolve_competitions(spec: list[str]) -> list[tuple[int, int]]:
    comps = sb.competitions()
    if spec == ["360"]:
        comps = comps[comps["match_available_360"].notna()]
    elif spec != ["all"]:
        wanted = {tuple(int(v) for v in s.split("/")) for s in spec}
        comps = comps[[(c, s) in wanted for c, s in zip(comps.competition_id, comps.season_id)]]
    return list(zip(comps.competition_id, comps.season_id))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--competitions", nargs="+", default=["360"],
                    help="'360', 'all' o pares competition_id/season_id (p. ej. 55/282)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--suffix", default="", help="sufijo para los ficheros de salida")
    args = ap.parse_args()

    all_matches = []
    for cid, sid in resolve_competitions(args.competitions):
        m = sb.matches(cid, sid)
        all_matches.extend(m.to_dict("records"))
    print(f"{len(all_matches)} partidos a procesar")

    drib, frames, failed = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_match, m): m["match_id"] for m in all_matches}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                d, f = fut.result()
            except Exception as err:  # noqa: BLE001
                failed.append(futs[fut])
                print(f"  ! partido {futs[fut]}: {err}")
                continue
            drib.extend(d)
            frames.extend(f)
            if n % 50 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} partidos · {len(drib)} regates")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(drib)
    df.to_parquet(OUT_DIR / f"dribbles{args.suffix}.parquet", index=False)
    pd.DataFrame(frames).to_parquet(OUT_DIR / f"dribble_frames{args.suffix}.parquet", index=False)

    if failed:
        print(f"\nAVISO: {len(failed)} partidos fallidos (reejecutar para reintentar): {failed}")
    print(f"\n{len(df)} regates · éxito {df.success.mean():.1%}")
    print(df.groupby(["competition", "season"]).agg(regates=("success", "size"),
                                                    exito=("success", "mean")).round(3).to_string())
    print("\nEstado de los frames 360:")
    print(df.frame_status.value_counts().to_string())


if __name__ == "__main__":
    main()
