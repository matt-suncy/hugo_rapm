import numpy as np
import pandas as pd

from src import pbp_v2
from src import possessions as P

H, A = 1, 2
N = np.nan
COLS = ["EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PCTIMESTRING", "HOMEDESCRIPTION",
        "VISITORDESCRIPTION", "SCORE", "PERSON1TYPE", "PLAYER1_ID", "PLAYER1_TEAM_ID",
        "PERSON2TYPE", "PLAYER2_ID", "PLAYER2_TEAM_ID", "PERSON3TYPE", "PLAYER3_ID",
        "PLAYER3_TEAM_ID"]
# Home players 11-16 (16 on the bench), away 21-25. Person types: 2/3 team, 4/5 player.
EVENTS = [
    # type, action, clock, home desc, visitor desc, score, p1 type/id/team, p2..., p3...
    (12, 0, "12:00", N, N, N, 0, 0, N, 0, 0, N, 0, 0, N),
    (10, 0, "12:00", "Jump Ball A vs. B: Tip to C", N, N, 4, 11, H, 5, 21, A, 4, 12, H),
    (1, 1, "11:40", "C 25' 3PT Jump Shot (3 PTS) (D 1 AST)", N, "0 - 3",
     4, 13, H, 4, 14, H, 0, 0, N),
    (2, 1, "11:20", N, "MISS E 5' Layup", N, 5, 22, A, 0, 0, N, 0, 0, N),
    (4, 0, "11:19", N, "F REBOUND (Off:1 Def:0)", N, 5, 23, A, 0, 0, N, 0, 0, N),
    (1, 5, "11:18", N, "G 2' Layup (2 PTS)", "2 - 3", 5, 24, A, 0, 0, N, 0, 0, N),
    (6, 2, "11:18", "A S.FOUL (P1.T1)", N, N, 4, 11, H, 5, 24, A, 0, 0, N),
    (3, 10, "11:18", N, "G Free Throw 1 of 1 (3 PTS)", "3 - 3", 5, 24, A, 0, 0, N, 0, 0, N),
    (5, 1, "11:00", "H Bad Pass Turnover (P1.T1)", "I STEAL (1 STL)", N,
     4, 15, H, 5, 25, A, 0, 0, N),
    (2, 1, "10:40", N, "MISS I 25' 3PT Jump Shot", N, 5, 25, A, 0, 0, N, 0, 0, N),
    (4, 0, "10:38", "B REBOUND (Off:0 Def:1)", N, N, 4, 12, H, 0, 0, N, 0, 0, N),
    (8, 0, "10:30", "SUB: J FOR B", N, N, 4, 12, H, 4, 16, H, 0, 0, N),
    (6, 1, "10:20", N, "K P.FOUL (P1.T1)", N, 5, 21, A, 4, 16, H, 0, 0, N),
    (3, 11, "10:20", "MISS J Free Throw 1 of 2", N, N, 4, 16, H, 0, 0, N, 0, 0, N),
    (4, 0, "10:20", "HOME Rebound", N, N, 2, H, N, 0, 0, N, 0, 0, N),
    (3, 12, "10:20", "J Free Throw 2 of 2 (1 PTS)", N, "3 - 4", 4, 16, H, 0, 0, N, 0, 0, N),
    (5, 0, "10:10", N, "K No Turnover (P1.T1)", N, 5, 21, A, 0, 0, N, 0, 0, N),
    (13, 0, "0:00", N, N, N, 0, 0, N, 0, 0, N, 0, 0, N),
]


def _v2() -> pd.DataFrame:
    df = pd.DataFrame(EVENTS, columns=COLS)
    df["GAME_ID"], df["PERIOD"] = 99, 1
    df["EVENTNUM"] = np.arange(len(df))
    df["NEUTRALDESCRIPTION"] = N
    return df


def test_v2_game_parses_like_cdn():
    ev = pbp_v2.to_cdn(_v2())
    rows = pd.DataFrame(P.parse_game(ev, H, A, issues=[])[0])
    by = rows.groupby("off_team")
    # H: tip + three, turnover, FT trip after the defensive rebound. A: miss + offensive
    # rebound + and-one, missed three. A's final run has no play and isn't counted.
    assert by.poss.sum().to_dict() == {H: 3, A: 2}
    assert by.points.sum().to_dict() == {H: 4, A: 3}
    assert by.tov.sum().to_dict() == {H: 1, A: 0}        # "No Turnover" row dropped
    assert by.oreb.sum().to_dict() == {H: 0, A: 1}
    and_one = rows[(rows.off_team == A) & (rows.ftm > 0)].iloc[0]
    assert and_one.fgm2 == 1                             # and-one FT stays in the possession


def test_v2_substitution_and_score():
    ev = pbp_v2.to_cdn(_v2())
    subs = ev[ev.actionType == "substitution"]
    assert subs[["subType", "personId"]].values.tolist() == [["out", 12], ["in", 16]]
    assert (ev.scoreHome.iat[-1], ev.scoreAway.iat[-1]) == (4, 3)


def test_held_ball_turnover_moved_before_jump_ball():
    ev = [{"actionType": "jumpball", "_type": pbp_v2.JUMP, "clock": "PT05M00.00S",
           "period": 1, "teamId": H},
          {"actionType": "turnover", "_type": pbp_v2.TOV, "clock": "PT05M00.00S",
           "period": 1, "teamId": A}]
    pbp_v2._fix_order(ev)
    assert [e["actionType"] for e in ev] == ["turnover", "jumpball"]
