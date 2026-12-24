"""Raw data acquisition. Everything is cached under data/raw/ and never re-downloaded.

Sources (see reports/data_gaps.md for why these and not stats.nba.com):
  * shufinskiy/nba_data GitHub archives: full-season CDN play-by-play (`cdnnba`, 2020-21
    on), stats.nba.com v2 play-by-play (`nbastats`, earlier seasons) and ShotChartDetail
    (`shotdetail`) dumps, keyed by season start year.
  * api.pbpstats.com: per-game possession counts and player season totals, used as an
    independent check on our lineup/possession parsing and as box-score inputs.
  * gabriel1200/player_sheets: threes by closest-defender distance per player-game, for
    Test 2's side note on openness.

Every download is logged to data/raw/manifest.csv with its UTC retrieval time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from src import config

MANIFEST = config.RAW / "manifest.csv"
_UA = {"User-Agent": "basketball research script (cached, rate-limited)"}
_last_request = 0.0


def _log(source: str, url: str, path: Path) -> None:
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["source", "url", "path", "retrieved_at_utc", "bytes"])
        w.writerow([source, url, path.relative_to(config.ROOT),
                    datetime.now(UTC).isoformat(timespec="seconds"), path.stat().st_size])


def _polite_get(url: str, params: dict | None = None, timeout: int = 120) -> requests.Response:
    global _last_request
    pause = config.load()["sources"]["request_pause_seconds"]
    wait = pause - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, headers=_UA, timeout=timeout)
            _last_request = time.monotonic()
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * 2**attempt)
                continue
            r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError):
            time.sleep(5 * 2**attempt)
    raise RuntimeError(f"GET failed after retries: {url} {params}")


# --------------------------------------------------------------------------- archives

def archive(kind: str, season: str) -> pd.DataFrame:
    """Load a shufinskiy archive (e.g. kind='cdnnba') as a DataFrame, downloading once.

    The .tar.xz is the immutable raw artifact; a parquet copy is cached next to it
    because decompressing ~200MB of CSV on every run is slow.
    """
    year = config.season_start_year(season)
    name = f"{kind}_{year}"
    d = config.RAW / "shufinskiy"
    d.mkdir(parents=True, exist_ok=True)
    tar, pq = d / f"{name}.tar.xz", d / f"{name}.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    if not tar.exists():
        url = f"{config.load()['sources']['shufinskiy_base']}/{name}.tar.xz"
        r = _polite_get(url, timeout=600)
        tar.write_bytes(r.content)
        _log("shufinskiy/nba_data", url, tar)
    df = pd.read_csv(tar, compression={"method": "tar", "mode": "r:xz"}, low_memory=False)
    df.to_parquet(pq, index=False)
    return df


# ------------------------------------------------------------------- defender distance

def defender_buckets(season: str) -> pd.DataFrame:
    """Threes made and attempted per player-game by closest-defender distance.

    Columns: game_id, shooter_id, then a_/m_ (attempts/makes) for each bucket: `close`
    (0-4 ft), `open` (4-6 ft) and `wide` (6+ ft). The source's 0-2 ft bucket is merged into
    0-4 because its share and 3P% jump from 2024-25 on. Attempts with no bucket are absent.
    """
    src = config.load()["sources"]
    commit, year = src["player_sheets_commit"], config.season_start_year(season) + 1
    path = config.RAW / "player_sheets" / f"all_{year}_{commit[:7]}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{src['player_sheets_base']}/{commit}/game_report/all_games/all_{year}.parquet"
        path.write_bytes(_polite_get(url).content)
        _log("gabriel1200/player_sheets", url, path)
    parts = {"close": ("very_tight", "tight"), "open": ("open",), "wide": ("wide_open",)}
    cols = [f"{b}_FG3{s}" for bs in parts.values() for b in bs for s in "AM"]
    d = pd.read_parquet(path, columns=["GAME_ID", "PLAYER_ID", *cols])
    out = pd.DataFrame({"game_id": d.GAME_ID.astype(int), "shooter_id": d.PLAYER_ID.astype(int)})
    for name, bs in parts.items():
        for s in "AM":
            out[f"{s.lower()}_{name}"] = d[[f"{b}_FG3{s}" for b in bs]].fillna(0).sum(axis=1)
    return out


# --------------------------------------------------------------------------- pbpstats

def pbpstats(endpoint: str, params: dict) -> dict:
    """Cached GET against api.pbpstats.com. Cache key = endpoint + sorted params."""
    key = endpoint + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    d = config.RAW / "pbpstats"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{endpoint.strip('/').replace('/', '_')}_{h}.json"
    if path.exists():
        return json.loads(path.read_text())
    url = f"{config.load()['sources']['pbpstats_api']}/{endpoint.strip('/')}"
    r = _polite_get(url, params)
    path.write_text(r.text)
    _log("api.pbpstats.com", f"{url}?{key.split('?', 1)[1]}", path)
    return r.json()


def pbpstats_games(season: str) -> pd.DataFrame:
    """Regular-season games with pbpstats' home/away possession counts."""
    js = pbpstats("get-games/nba", {"Season": season, "SeasonType": "Regular Season"})
    df = pd.DataFrame(js["results"])
    df["GameId"] = df["GameId"].astype(int)
    return df


def pbpstats_totals(season: str, kind: str = "Player") -> pd.DataFrame:
    """Season totals by player (or team). The API caps rows at 500, so if the league-wide
    call hits the cap we re-query team by team and de-duplicate traded players' rows."""
    base = {"Season": season, "SeasonType": "Regular Season", "Type": kind}
    rows = pbpstats("get-totals/nba", base)["multi_row_table_data"]
    if kind == "Player" and len(rows) >= 500:
        teams = pbpstats_games(season)["HomeTeamId"].unique()
        per_team = []
        for t in sorted(teams):
            js = pbpstats("get-totals/nba", {**base, "TeamId": str(t)})
            for r in js["multi_row_table_data"]:
                per_team.append({**r, "QueryTeamId": str(t)})
        rows = per_team
    df = pd.DataFrame(rows)
    df["EntityId"] = df["EntityId"].astype(int)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seasons", nargs="*", help="defaults to every season the tests need")
    ap.add_argument("--totals-only", action="store_true")
    args = ap.parse_args()
    cfg = config.load()
    config.ensure_dirs()
    seasons = args.seasons or config.all_seasons()
    for s in sorted(set(seasons) | set(cfg["seasons"]["totals_history"])):
        print(f"[ingest] pbpstats totals {s}")
        pbpstats_totals(s)
    if args.totals_only:
        return
    first_cdn = config.season_start_year(cfg["sources"]["cdn_pbp_first_season"])
    for s in seasons:
        pbp = "cdnnba" if config.season_start_year(s) >= first_cdn else "nbastats"
        for kind in (pbp, "shotdetail"):
            print(f"[ingest] {kind} {s}")
            archive(kind, s)
        pbpstats_games(s)
    if cfg["seasons"]["primary"] in seasons:
        defender_buckets(cfg["seasons"]["primary"])


if __name__ == "__main__":
    main()
