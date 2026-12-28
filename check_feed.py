"""Stop the update if the files for the main app look wrong."""
import json
import sys
from datetime import datetime, timedelta

from generate_predictions import (APP_SEASONS, CURRENT, MODEL, NOW, TEAMS,
                                  TODAY, last_step)
from players import strength

bad = []
for season in APP_SEASONS:
    feed = json.load(open(f"docs/app/win-chance-{season}.json"))
    games = feed["games"]
    if season < max(APP_SEASONS) and len(games) < 1200:
        bad.append(f"{season}: only {len(games)} games")
    if len({g["id"] for g in games}) != len(games):
        bad.append(f"{season}: the same game twice")
    for g in games:
        if not {g["h"], g["a"]} <= TEAMS:
            bad.append(f"{g['id']}: {g['h']} v {g['a']} is not an NBA game")
        if not 0 < g["p"] < 1:
            bad.append(f"{g['id']}: win chance {g['p']}")
        push = [x[2] for x in g["x"]]
        if len(push) != 12 or push != sorted(push, reverse=True):
            bad.append(f"{g['id']}: arrows missing or out of order")
    # The chart on the Game page must end at the win chance above it.
    steps = json.load(open(f"docs/app/steps-{season}.json"))
    if any(len(m["trees"]) != MODEL["n_estimators"] for m in steps["models"]):
        bad.append(f"{season}: a model with the wrong number of steps")
    chance = {g["id"]: g["p"] for g in games}
    for game, (which, values, start, moves, topics) in steps["games"].items():
        model = steps["models"][which]
        if len(values) != len(feed["factors"]):
            bad.append(f"{game}: {len(values)} inputs")
        elif abs(last_step(model, values, start) - chance.get(game, 9)) > 0.002:
            bad.append(f"{game}: the steps do not end at its win chance")
        if abs(model["start"] + sum(moves) - start) > 0.002 or len(topics) != 7:
            bad.append(f"{game}: the big moves do not add up")
    if len(steps["games"]) < 0.9 * len(games):
        print(f"warning: {season} has steps for only {len(steps['games'])} "
              f"of {len(games)} games")
# What if: with nobody changed, the lineups must give the win chance above it.
players = json.load(open(f"docs/app/players-{max(APP_SEASONS)}.json"))
for game, sides in players["games"].items():
    which, values, start, _, _ = steps["games"][game]
    power = {}
    for side in ("home", "away"):
        rows = sides[side]
        if len(rows) < 8 or any(not 40 <= r[3] <= r[2] <= r[4] <= 99 for r in rows):
            bad.append(f"{game}: {side} players or scores look wrong")
        power[side] = strength([{"weight": r[6], "value": r[7], "out": r[8]} for r in rows],
                               sides["low"])
    if abs(power["home"] - power["away"] - values[-1]) > 0.02:
        bad.append(f"{game}: the players do not add up to the lineup difference")
# Yesterday's games, and any other game that has started in the last three
# days, must be in the file. A version change once dropped a whole day's
# slate because the scores had not reached the cache yet, and nothing
# noticed. The schedule the run just downloaded is in .cache.
try:
    with open(f".cache/sched_{CURRENT}.json") as fh:
        rows = json.load(fh)["data"]["games"]
except (OSError, KeyError):
    rows = []
    print("warning: no cached schedule, started games not checked")
pairs = {}
for row in rows:
    if (row.get("season_phase") or "").lower() in ("preseason", "pre-season"):
        continue
    pairs.setdefault(row["game_id"], []).append(row)
have = {g["id"] for g in games}
for game, pair in pairs.items():
    if len(pair) != 2 or not {r["team"] for r in pair} <= TEAMS:
        continue
    day = pair[0]["game_date_local"]
    tipoff = pair[0].get("tipoff_utc") or day
    if (TODAY - timedelta(days=3)).isoformat() <= day <= TODAY.isoformat() \
            and str(tipoff)[:16] <= NOW.strftime("%Y-%m-%dT%H:%M") \
            and game not in have:
        bad.append(f"{game}: started on {day} but missing from the file")

soon = (TODAY + timedelta(days=1)).isoformat()
near = [g for g in games if TODAY.isoformat() <= g["d"] <= soon]
if len(near) + sum(g["d"] > soon for g in games) > 60:
    bad.append("more than the next games are in the file")

card = json.load(open("docs/app/model-card.json"))
if len(card["seasons"]) < 6 or card["all"]["right"] < 0.62:
    bad.append(f"only {card['all']['right']:.0%} right in {len(card['seasons'])} seasons")
if card["all"]["right"] < card["all"]["stronger"]:
    bad.append("picking the stronger team is better than the model")

# Not an error: the app shows the age of the report.
age = NOW - datetime.fromisoformat(feed["report"].replace("Z", "+00:00"))
today = [g for g in near if g["d"] == TODAY.isoformat()]
if today and age > timedelta(hours=12):
    print(f"warning: the newest injury report is {age.total_seconds() / 3600:.0f} hours old")
waiting = [f"{g['a']} at {g['h']}" for g in today if not g["r"]]
if waiting:
    print("warning: no injury report yet for " + ", ".join(waiting))
print("\n".join(bad) or f"files are fine, {len(near)} games today and tomorrow")
sys.exit(1 if bad else 0)
