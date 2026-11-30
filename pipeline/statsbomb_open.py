"""Cargador de Hudl StatsBomb Open Data (https://github.com/statsbomb/open-data).

Sustituye a `jaimeStatsBombFree360Events` del TFM: lee directamente los JSON
crudos del repositorio público y los cachea en disco (gzip) para no volver a
descargarlos.

Uso rápido:
    from statsbomb_open import competitions, matches, events, frames360
    comps = competitions(only_360=True)
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "raw"

_session = requests.Session()


def _fetch(rel_path: str, refresh: bool = False):
    """Devuelve el JSON de `rel_path` (p. ej. 'events/3930158.json'), con caché gzip."""
    cache_file = CACHE_DIR / (rel_path + ".gz")
    if cache_file.exists() and not refresh:
        with gzip.open(cache_file, "rt", encoding="utf-8") as fh:
            return json.load(fh)

    url = f"{BASE_URL}/{rel_path}"
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            resp = _session.get(url, timeout=120)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()  # falla si la descarga llegó cortada
            break
        except (requests.RequestException, ValueError) as err:
            last_err = err
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"No se pudo descargar {url}") from last_err

    # Escritura atómica: nunca queda en caché un fichero a medias
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(data, fh)
    tmp.replace(cache_file)
    return data


def competitions(only_360: bool = False, refresh: bool = False) -> pd.DataFrame:
    """Competiciones/temporadas disponibles. `only_360` filtra las que tienen 360."""
    df = pd.DataFrame(_fetch("competitions.json", refresh=refresh))
    if only_360:
        df = df[df["match_available_360"].notna()]
    return df.reset_index(drop=True)


def matches(competition_id: int, season_id: int, refresh: bool = False) -> pd.DataFrame:
    data = _fetch(f"matches/{competition_id}/{season_id}.json", refresh=refresh) or []
    return pd.json_normalize(data, sep=".")


def events(match_id: int) -> list[dict]:
    """Eventos crudos de un partido (lista de dicts, tal cual los publica StatsBomb)."""
    return _fetch(f"events/{match_id}.json") or []


def frames360(match_id: int) -> list[dict]:
    """Frames 360 crudos de un partido ([] si el partido no tiene 360)."""
    return _fetch(f"three-sixty/{match_id}.json") or []


def lineups(match_id: int) -> list[dict]:
    return _fetch(f"lineups/{match_id}.json") or []
