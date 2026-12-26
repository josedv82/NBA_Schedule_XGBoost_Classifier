"""Who was missing from each game, taken from who actually played.

The injury list says who was ruled out. This also catches players who were rested
or left out without being listed, and it weighs them by how good they are.
"""
import numpy as np
import pandas as pd

REGULAR = 15.0      # minutes a game over the season


def game_score(p):
    """Hollinger's game score, a one-number summary of a box score."""
    return (p.points + 0.4 * p.fgm - 0.7 * p.fga - 0.4 * (p.fta - p.ftm) + 0.7 * p.oreb + 0.3 * p.dreb
            + p.stl + 0.7 * p.ast + 0.7 * p.blk - 0.4 * p.pf - p.tov)


def missing(cache, season, games):
    """games: season, date, home, away. Returns one row per team and game."""
    p = pd.read_csv(f"{cache}/player_logs_{season}.csv").dropna(subset=["minutes"])
    p = p[p.minutes > 0]
    p["gs"] = game_score(p)
    mean = p.groupby("player_id").agg(minutes=("minutes", "mean"), gs=("gs", "mean"))
    regulars = mean[mean.minutes >= REGULAR]
    p = p[p.player_id.isin(regulars.index)].sort_values("game_date")
    # A regular belongs to a team until he plays for another one. Before his first
    # game of the season he belongs to the team he first played for.
    first = p.groupby(["player_id", "team"], sort=False).game_date.min().reset_index()
    first["since"] = np.where(first.duplicated("player_id"), first.game_date, "0000")
    first["until"] = first.groupby("player_id").since.shift(-1).fillna("9999")
    played = set(zip(p.game_date, p.team, p.player_id))
    known = set(zip(p.game_date, p.team))
    out = []
    for g in games.itertuples():
        for team in (g.home, g.away):
            if (g.date, team) not in known:             # no box score in the files
                out.append((g.date, team, np.nan))
                continue
            squad = first[(first.team == team) & (first.since <= g.date) & (g.date < first.until)].player_id
            gone = regulars.loc[[i for i in squad if (g.date, team, i) not in played]]
            out.append((g.date, team, gone.gs.clip(lower=0).sum()))
    return pd.DataFrame(out, columns=["date", "team", "missing_gs"])


def columns(cache, d):
    """The same, as two columns beside the games of d."""
    m = pd.concat([missing(cache, s, g[["date", "home", "away"]]) for s, g in d.groupby("season")])
    m = m.drop_duplicates(["date", "team"]).set_index(["date", "team"])
    out = pd.DataFrame(index=d.index)
    for side, s in (("home", "h"), ("away", "a")):
        out["missing_gs_" + s] = m.missing_gs.loc[pd.MultiIndex.from_arrays([d.date, d[side]])].to_numpy()
    return out
