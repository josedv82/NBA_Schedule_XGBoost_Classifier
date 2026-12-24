"""Stop the update if the feed for the main app looks wrong."""
import json
import sys
from datetime import timedelta

from generate_predictions import APP_SEASONS, NICKNAME_TO_TRI, NOW, TODAY

TEAMS = set(NICKNAME_TO_TRI.values())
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
ahead = [g for g in games if g["d"] > (TODAY + timedelta(days=1)).isoformat()]
near = [g for g in games
        if TODAY.isoformat() <= g["d"] <= (TODAY + timedelta(days=1)).isoformat()]
if len(near) + len(ahead) > 60:
    bad.append("more than the next games are in the file")
if near and not all(g["r"] for g in near):
    print("warning: no fresh injury report for the next games")
card = json.load(open("docs/app/model-card.json"))
if card["last_season"]["right"] < 0.60:
    bad.append(f"last season only {card['last_season']['right']:.0%} right")
print("\n".join(bad) or f"feed is fine, {len(near)} games today and tomorrow")
sys.exit(1 if bad else 0)
