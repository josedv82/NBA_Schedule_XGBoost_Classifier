"""Optional: makes data/team_games.csv.gz, the box score of every team and game, from the player logs.

    python team_games.py airball_api/data/cache
"""
import sys
import pandas as pd

SUMS = ["minutes", "points", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov"]


def build(cache, seasons=range(2018, 2027), last_day="2026-12-23"):
    out = []
    for s in seasons:
        p = pd.read_csv(f"{cache}/player_logs_{s}.csv")
        p = p[p.game_date <= last_day]
        g = p.groupby(["game_date", "team"])
        t = g[SUMS].sum()
        t["top5_minutes"] = p.sort_values("minutes", ascending=False).groupby(["game_date", "team"]).head(5).groupby(
            ["game_date", "team"]).minutes.mean().round(2)
        out.append(t.reset_index().rename(columns={"game_date": "date"}))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    t = build(sys.argv[1])
    t.to_csv("data/team_games.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(len(t), "team games")
