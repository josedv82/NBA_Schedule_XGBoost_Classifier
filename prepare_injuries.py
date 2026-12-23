"""Pre-game injury availability, minutes-weighted, no leakage.

Source: sportsdataverse-data release assets (official NBA game-day
injury reports, 2018-19 onwards; asset named by season END year).
For each team and game date we take the LATEST report version
published for that game (report_datetime), Injury/Illness entries
only. Nothing after game day is used: spell end dates are never
read, so a player who stayed out for months looks the same on
night one as a player who missed one game. That is the point.

Weight: each listed player is weighted by minutes per game in the
PREVIOUS season (player boxscore asset), capped at 36. A star out
counts more than a bench player out. Players with no previous
season (rookies, new signings) get 10 mpg, a bench assumption,
stated here rather than hidden. Status weights: Out 1.0,
Doubtful 0.75, Questionable 0.5, Probable 0.25, Available 0.

Output injury_features.csv: one row per team-game-date with
out_mpg (weighted sum), key_out_mpg (largest single weighted
absence), n_listed. Seasons before 2018-19 have no official
report archive; those rows are simply absent and train_model.py
leaves the feature missing rather than pretending nobody was hurt.
"""
import io, urllib.request
import pandas as pd
import pyreadr

BASE = ("https://github.com/sportsdataverse/sportsdataverse-data/"
        "releases/download/")
STATUS_W = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.5,
            "Probable": 0.25, "Available": 0.0}

def fetch_rds(url):
    with urllib.request.urlopen(url) as r:
        data = r.read()
    return list(pyreadr.read_r(io.BytesIO(data)).values())[0]

def prior_mpg(end_year):
    """Minutes per game in season ending end_year, by person_id."""
    box = fetch_rds(BASE + "nba_stats_player_boxscores/"
                    f"player_boxscores_{end_year}.rds")
    mins = box["minutes"].astype(str).str.split(":").apply(
        lambda p: int(p[0]) + int(p[1]) / 60 if len(p) == 2 else 0)
    g = pd.DataFrame({"person_id": box["person_id"].astype(str),
                      "mins": mins}).groupby("person_id")["mins"]
    return (g.sum() / g.count()).clip(upper=36).to_dict()

def season_injuries(end_year):
    rep = fetch_rds(BASE + "nba_stats_injury_report/"
                    f"injury_report_{end_year}.rds")
    # Category column is populated in early seasons, empty later,
    # where the reason carries the "Injury/Illness - ..." prefix.
    rep = rep[(rep["category"] == "Injury/Illness") |
              rep["reason"].astype(str).str.startswith(
                  "Injury/Illness")].copy()
    rep["game_date"] = pd.to_datetime(rep["game_date"]).dt.date
    rep["report_datetime"] = pd.to_datetime(rep["report_datetime"])
    # Latest published version per player per game only.
    rep = rep.sort_values("report_datetime").drop_duplicates(
        ["game_date", "team", "person_id"], keep="last")
    mpg = prior_mpg(end_year - 1)
    rep["mpg"] = rep["person_id"].astype(str).map(mpg).fillna(10.0)
    rep["weighted"] = rep["mpg"] * rep["current_status"].map(
        STATUS_W).fillna(0)
    out = rep.groupby(["game_date", "team"]).agg(
        out_mpg=("weighted", "sum"),
        key_out_mpg=("weighted", "max"),
        n_listed=("person_id", "count")).reset_index()
    out.columns = ["Date", "Team", "out_mpg", "key_out_mpg", "n_listed"]
    return out

if __name__ == "__main__":
    frames = []
    for end_year in range(2019, 2027):  # 2018-19 .. 2025-26
        f = season_injuries(end_year)
        print(end_year, len(f), "team-game-dates")
        frames.append(f)
    allf = pd.concat(frames, ignore_index=True)
    allf.to_csv("injury_features.csv", index=False)
    print(len(allf), "rows written to injury_features.csv")
