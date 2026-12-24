"""Adapter: stats.nba.com v2 play-by-play -> CDN-shaped events for `possessions.parse_game`.

CDN dumps (`cdnnba_<year>`) start in 2020-21. Earlier seasons come from shufinskiy's
`nbastats_<year>` archives (stats.nba.com `playbyplayv2`), which have everything lineup
reconstruction needs (sub-out / sub-in ids, assisters, fouled players) but no `possession`
field. `to_cdn` renames and recodes the columns, and `_possession` infers the team with the
ball at every event with a ball-state machine:

  * FGA, non-technical FTA, turnover, live rebound and jump ball (team that got the tip)
    belong to the acting team. Every other event (fouls, subs, timeouts, technical FTs,
    violations) takes the current ball state.
  * After a made FG the ball goes to the other team, unless the shooter's team next shoots
    a non-technical FT at the same clock (and-one).
  * After a missed FG or a missed last FT the next rebound decides.
  * After the last FT of a trip: made -> other team; flagrant or clear-path trips keep the
    ball with the shooting team.
  * After a turnover the ball goes to the other team.

Events before a period's first possession-defining event get 0, which `parse_game` fills
from the next event. Source fixes: rows repeated verbatim are dropped, "No Turnover" rows
(logged with loose-ball fouls) are dropped, and a held-ball turnover logged after its jump
ball is moved before it. Not handled (rare, shows up in validation): away-from-play FTs
that keep the ball, and other rows logged out of order.

v2 has no shot coordinates or zones; `x`, `y`, `area` and `areaDetail` are left empty and
`shotDistance` is parsed from the description. `possessions.add_zones` fills in zones and
locations from ShotChartDetail, using `actionNumber` (v2's EVENTNUM).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

MADE, MISS, FT, REB, TOV, FOUL, VIOL, SUB, TIMEOUT, JUMP, EJECT, START, END = range(1, 14)
TECH_FOULS = {11, 12, 13, 16, 17, 18, 19, 25, 30}
HOME_TYPES, AWAY_TYPES = {2, 4}, {3, 5}          # PERSONxTYPE: 2/3 team, 4/5 player
PLAYER_TYPES = {4, 5}
_FT = re.compile(r"Free Throw\s*(Technical|Flagrant|Clear Path)?\s*(?:(\d) of (\d))?")
_DIST = re.compile(r"(\d+)'")
ACTION = {MADE: "2pt", MISS: "2pt", FT: "freethrow", REB: "rebound", TOV: "turnover",
          FOUL: "foul", VIOL: "violation", TIMEOUT: "timeout", JUMP: "jumpball",
          EJECT: "ejection", START: "period", END: "period"}
COLUMNS = ["gameId", "actionNumber", "orderNumber", "period", "clock", "actionType", "subType",
           "descriptor", "qualifiers", "personId", "teamId", "possession", "shotResult",
           "assistPersonId", "foulDrawnPersonId", "stealPersonId", "blockPersonId",
           "jumpBallWonPersonId", "jumpBallLostPersonId", "scoreHome", "scoreAway", "area",
           "areaDetail", "shotDistance", "x", "y", "description"]


def _player(r, n: int) -> int:
    t = getattr(r, f"PERSON{n}TYPE")
    return int(getattr(r, f"PLAYER{n}_ID")) if t in PLAYER_TYPES else 0


def _team(r, n: int) -> float:
    """Team of person n: the player's team, or the id itself for team entries."""
    t = getattr(r, f"PERSON{n}TYPE")
    if t in PLAYER_TYPES:
        v = getattr(r, f"PLAYER{n}_TEAM_ID")
        return float(v) if pd.notna(v) else np.nan
    if t in HOME_TYPES | AWAY_TYPES:
        return float(getattr(r, f"PLAYER{n}_ID"))
    return np.nan


def _desc(r) -> str:
    t = r.PERSON1TYPE
    first = r.HOMEDESCRIPTION if t in HOME_TYPES else (
        r.VISITORDESCRIPTION if t in AWAY_TYPES else r.NEUTRALDESCRIPTION)
    for d in (first, r.HOMEDESCRIPTION, r.VISITORDESCRIPTION, r.NEUTRALDESCRIPTION):
        if isinstance(d, str) and d.strip():
            return d.strip()
    return ""


def _clock(s: str) -> str:
    m, sec = s.split(":")
    return f"PT{int(m):02d}M{float(sec):05.2f}S"


def _events(g: pd.DataFrame) -> list[dict]:
    out: list[dict] = []
    score = (0, 0)  # (home, away); v2 SCORE is "visitor - home" and only set on scoring rows
    for r in g.itertuples(index=False):
        if isinstance(r.SCORE, str) and " - " in r.SCORE:
            v, h = r.SCORE.split(" - ")
            score = (int(h), int(v))
        k = r.EVENTMSGTYPE
        if k not in ACTION and k != SUB:
            continue
        if k == TOV and r.EVENTMSGACTIONTYPE == 0:   # "No Turnover" rows logged with fouls
            continue
        d = _desc(r)
        e = dict.fromkeys(COLUMNS, np.nan)
        e.update(gameId=int(r.GAME_ID), actionNumber=int(r.EVENTNUM), period=int(r.PERIOD),
                 clock=_clock(r.PCTIMESTRING),
                 description=d, qualifiers="", personId=_player(r, 1), teamId=_team(r, 1),
                 subType="", descriptor=np.nan, scoreHome=score[0], scoreAway=score[1],
                 _type=k)
        if k == SUB:
            out.append({**e, "actionType": "substitution", "subType": "out"})
            out.append({**e, "actionType": "substitution", "subType": "in",
                        "personId": _player(r, 2)})
            continue
        e["actionType"] = ACTION[k]
        if k in (MADE, MISS):
            if "3PT" in d:
                e["actionType"] = "3pt"
            e["shotResult"] = "Made" if k == MADE else "Missed"
            m = _DIST.search(d)
            e["shotDistance"] = float(m.group(1)) if m else np.nan
            if k == MADE:
                e["assistPersonId"] = _player(r, 2)
            else:
                e["blockPersonId"] = _player(r, 3)
        elif k == FT:
            m = _FT.search(d)
            kind = (m.group(1) or "").lower() if m else ""
            n, of = (m.group(2), m.group(3)) if m and m.group(2) else ("1", "1")
            e["subType"] = f"{n} of {of}"
            e["descriptor"] = {"technical": "technical", "flagrant": "flagrant",
                               "clear path": "clear-path"}.get(kind, np.nan)
            e["shotResult"] = "Missed" if "MISS" in d else "Made"
        elif k == TOV:
            e["stealPersonId"] = _player(r, 2)
        elif k == FOUL:
            e["subType"] = "technical" if r.EVENTMSGACTIONTYPE in TECH_FOULS else "personal"
            if r.EVENTMSGACTIONTYPE == 2:
                e["descriptor"] = "shooting"
            e["foulDrawnPersonId"] = _player(r, 2)
        elif k == JUMP:
            e.update(personId=_player(r, 3), teamId=_team(r, 3),
                     jumpBallWonPersonId=_player(r, 1), jumpBallLostPersonId=_player(r, 2))
        elif k in (START, END):
            e.update(subType="start" if k == START else "end", personId=0, teamId=np.nan)
        elif k == TIMEOUT:
            e["personId"] = 0
        out.append(e)
    return out


def _fix_order(ev: list[dict]) -> None:
    """Move a held-ball turnover logged right after the jump ball it caused (same clock,
    other team than the tip winner) to before the jump ball, in place."""
    idx = [i for i, e in enumerate(ev) if e["actionType"] != "substitution"]
    for i, j in zip(idx, idx[1:], strict=False):
        a, b = ev[i], ev[j]
        if (a["_type"] == JUMP and b["_type"] == TOV and a["clock"] == b["clock"]
                and a["period"] == b["period"] and b["teamId"] != a["teamId"]):
            ev[i], ev[j] = b, a


def _possession(ev: list[dict], home: int, away: int) -> None:
    """Fill `possession` in place (see module docstring)."""
    other = {home: away, away: home}

    def defining(e: dict) -> bool:
        k = e["_type"]
        if pd.isna(e["teamId"]):
            return False
        if k == FT:
            return e["descriptor"] != "technical"
        return k in (MADE, MISS, TOV, JUMP)

    state: int | None = None
    live_miss = False
    period = None
    for i, e in enumerate(ev):
        if e["period"] != period:
            period, state, live_miss = e["period"], None, False
        k = e["_type"]
        team = int(e["teamId"]) if pd.notna(e["teamId"]) and int(e["teamId"]) in other else None
        if k == REB and live_miss and team is not None:
            e["possession"], state, live_miss = team, team, False
            continue
        if team is None or not defining(e):
            e["possession"] = state or 0
            continue
        e["possession"] = team
        if k == MADE:
            live_miss = False
            state = other[team]
            for nxt in ev[i + 1:]:
                if nxt["period"] != period:
                    break
                if defining(nxt) or nxt["_type"] == REB:
                    if (nxt["_type"] == FT and nxt["clock"] == e["clock"]
                            and int(nxt["teamId"]) == team):
                        state = team
                    break
        elif k == MISS:
            state, live_miss = team, True
        elif k == FT:
            n, _, of = e["subType"].partition(" of ")
            state, live_miss = team, False
            if n == of:
                if e["descriptor"] in ("flagrant", "clear-path"):
                    pass
                elif e["shotResult"] == "Made":
                    state = other[team]
                else:
                    live_miss = True
        elif k == TOV:
            state, live_miss = other[team], False
        elif k == JUMP:
            state, live_miss = team, False


def to_cdn(v2: pd.DataFrame) -> pd.DataFrame:
    """Convert a season of v2 rows to CDN-shaped events (one game at a time)."""
    # The archive's row order is chronological; EVENTNUM is not (late-logged subs get
    # higher numbers), so keep row order within each period.
    # ~8% of games in the archive repeat some rows verbatim
    v2 = v2.drop_duplicates(["GAME_ID", "EVENTNUM"]).sort_values(["GAME_ID", "PERIOD"],
                                                                 kind="stable")
    frames = []
    for _, g in v2.groupby("GAME_ID", sort=True):
        home = g.loc[g.PERSON1TYPE == 4, "PLAYER1_TEAM_ID"].mode()
        away = g.loc[g.PERSON1TYPE == 5, "PLAYER1_TEAM_ID"].mode()
        if home.empty or away.empty:
            continue
        ev = _events(g)
        _fix_order(ev)
        _possession(ev, int(home.iat[0]), int(away.iat[0]))
        frames.append(pd.DataFrame(ev))
    res = pd.concat(frames, ignore_index=True).drop(columns="_type")
    res["orderNumber"] = np.arange(len(res)) * 10
    return res[COLUMNS]
