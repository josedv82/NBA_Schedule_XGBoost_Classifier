"""Stop the update if the files for the main app look wrong."""
import json
import sys
from datetime import datetime, timedelta

from generate_predictions import APP_SEASONS, NOW, TEAMS, TODAY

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
