"""Schedule situations and the density index, one row per team and game.

This is the formula of the NBA Schedule Density app (web/app.js, rawIndex and
computeSeason) in Python, so that the paper can be run without the app.
"""
import math
import numpy as np
import pandas as pd

# Season games that shape rest and travel. Playoffs are left out, as in the app.
PHASES = {"regular", "play_in", "cup_final"}

# Set by judgement, used in the app until 25 December 2026 ("Classic").
ORIGINAL = {
    "home": 1, "away": 2.5, "travelyes": 2.5, "travelno": 1,
    "east": 2, "west": 3, "neutral": 1, "0neutral": 1,
    "1east": 2, "2east": 3, "3east": 4, "1west": 2.5, "2west": 3.5, "3west": 4.5,
    "1day": 5, "2day": 3.5, "3day": 2, "4day": 1.5, "5day": 1,
    "G3in4b2b": 5, "G3in4": 4.5, "Gb2b": 4, "G1d": 3.5, "G2d": 3, "G3d": 2}

# The app's default since then: moved toward the results of all nine seasons.
CURRENT = {
    "home": 1, "away": 2.5, "travelyes": 1.5, "travelno": 1,
    "east": 1.5, "west": 1, "neutral": 1, "0neutral": 1,
    "1east": 2, "2east": 2.5, "3east": 3, "1west": 1.5, "2west": 2, "3west": 2.5,
    "1day": 5, "2day": 3, "3day": 2.5, "4day": 2, "5day": 1.5,
    "G3in4b2b": 5.5, "G3in4": 3.5, "Gb2b": 4, "G1d": 3, "G2d": 2.5, "G3d": 2.5}

# The same recipe on 2018-19 to 2023-24 only, for the fair test.
TO_2024 = {**CURRENT,
    "4day": 2.5, "5day": 2.5, "G3in4b2b": 5, "Gb2b": 3.5,
    "2east": 2, "3east": 2, "2west": 2.5, "3west": 2.5}

WEIGHTS = {"original": ORIGINAL, "current": CURRENT, "to2024": TO_2024}


def half_up(x):
    """JavaScript's Math.round."""
    return math.floor(x + 0.5)


def city(c):
    if not isinstance(c, str) or not c.strip():
        return ""
    return "New York" if c.strip() == "Brooklyn" else c.strip()


def raw_density(g, w):
    """Six weights added together: venue, rest, days, trip, zones, direction."""
    rest = {"b2b34": "G3in4b2b", "b2b": "Gb2b", "t34": "G3in4"}.get(g["label"])
    if rest is None:
        rest = {1: "G1d", 2: "G2d"}.get(g["rest_days"], "G3d")
    days = "5day" if g["days"] is None else f"{min(max(g['days'], 1), 5)}day"
    z = g["zones"]
    side = "east" if z > 0 else "west" if z < 0 else "neutral"
    return (w["home"] if g["is_home"] else w["away"]) + w[rest] + w[days] \
        + w["travelyes" if g["travelled"] else "travelno"] \
        + w[f"{abs(z)}{side}"] + w[side]


def team_games(feat, season):
    """feat: features_<season>.csv of the airball API. Returns one row per team-game."""
    d = feat[feat.season_phase.isin(PHASES)].copy()
    d["is_home"] = d.Location.eq("Home")
    out = []
    for team, t in d.groupby("team_tricode"):
        t = t.sort_values("Date", kind="stable")
        dates = pd.to_datetime(t.Date).tolist()
        rows = t.to_dict("records")
        base = next((city(r["City"]) for r in rows if r["is_home"]), "")
        for i, r in enumerate(rows):
            days = None if i == 0 else (dates[i] - dates[i - 1]).days
            rest = None if i == 0 else days - 1
            third = i >= 2 and (dates[i] - dates[i - 2]).days <= 3
            back = rest == 0
            here, last = city(r["City"]), base if i == 0 else city(rows[i - 1]["City"])
            shift = r["Shift (hrs)"]
            zones = 0 if i == 0 or pd.isna(shift) else max(-3, min(3, half_up(shift)))
            out.append(dict(
                season=season, date=r["Date"], team=team, opponent=r["opponent_tricode"],
                phase=r["season_phase"], is_home=r["is_home"],
                neutral=bool(r["is_neutral_site"]) if pd.notna(r["is_neutral_site"]) else False,
                score_for=r["score_for"], score_against=r["score_against"],
                game_no=i + 1, days=days, rest_days=rest,
                b2b=int(back), third_in_four=int(third),
                label="b2b34" if back and third else "b2b" if back else "t34" if third else "",
                travelled=int(bool(here and last and here != last)),
                km=0.0 if pd.isna(r["Distance_direct_km"]) else r["Distance_direct_km"],
                zones=zones))
    for name, w in WEIGHTS.items():
        raw = [raw_density(g, w) for g in out]
        lo, hi = min(raw), max(raw)
        for g, x in zip(out, raw):
            g["density_" + name] = half_up(half_up((x - lo) / (hi - lo) * 100) / 100 * 100)
    return pd.DataFrame(out)


def games(feat, season):
    """One row per played game, home view: *_h is the home team, *_a the visitor."""
    t = team_games(feat, season)
    keep = ["game_no", "rest_days", "b2b", "third_in_four", "travelled", "km", "zones"] \
        + ["density_" + n for n in WEIGHTS]
    h = t[t.is_home & t.score_for.notna()]
    a = t[["date", "team"] + keep].rename(columns={"team": "opponent"})
    m = h.merge(a, on=["date", "opponent"], suffixes=("_h", "_a"))
    m["margin"] = m.score_for - m.score_against
    return m.rename(columns={"team": "home", "opponent": "away"})[
        ["season", "date", "phase", "home", "away", "margin", "neutral"]
        + [k + s for k in keep for s in ("_h", "_a")]]
