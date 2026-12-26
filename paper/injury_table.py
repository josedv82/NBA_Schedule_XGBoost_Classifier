"""Optional. Makes data/player_games.csv.gz: one row per player and game.

    python injury_table.py airball_api/data/cache bball-reference-datasets/Data

A new long injury is counted when a player plays, misses his team's next game
with an injury on the official list as Out, and does not play again for more than
seven days. Illness, rest, load or injury management, rehabilitation and personal
reasons do not count. Players are numbered, not named. The second folder gives
the birth dates: github.com/sumitrodatta/bball-reference-datasets, commit 2193619.
"""
import re
import sys
import unicodedata
import numpy as np
import pandas as pd
from analysis import rest_category
from build_data import LAST_DAY
from forecast_inputs import out_lists

NOT_NEW = re.compile(
    r"il+ness|flu|nausea|covid|virus|sick|infection|rest\b|load|manag|maint|recondition|conditioning|recover|rehab|"
    r"personal|not with|suspen|g league|coach|trade|gastro|migraine|dental|tooth|health and safety|protocols|"
    r"ineligible|headache|stomach|respir|appendi|allerg|fever", re.I)
SAME = {"cameron reddish": "cam reddish", "nicolas claxton": "nic claxton", "kenyon martin": "kj martin",
        "enes kanter": "enes freedom", "nene hilario": "nene", "hansen yang": "yang hansen",
        "alexandre sarr": "alex sarr", "carlton carrington": "bub carrington", "charles brown": "charlie brown"}
PARTS = ("ankle foot toe achilles heel knee patell hamstring quad calf groin adductor hip thigh back neck shoulder "
         "elbow wrist hand finger thumb rib abdom oblique shin glute pelvi head concussion nose eye forearm leg").split()


def body_part(reasons):
    """The first body part named in the new injuries, or nothing."""
    text = " ".join(str(r).lower() for r in reasons if new_injury(r))
    return next((p for p in PARTS if p in text), "")


def one_name(name):
    """The box scores and the birth dates spell some names differently."""
    n = unicodedata.normalize("NFKD", name if isinstance(name, str) else "")
    n = "".join(c for c in n if not unicodedata.combining(c)).lower()
    n = " ".join(n.replace("-", " ").replace(".", "").replace("'", "").split())
    n = re.sub(r" (jr|sr|ii|iii|iv|v)$", "", n)
    n = re.sub(r"[^a-z ]", "", n)
    return SAME.get(n, n)


def new_injury(reason):
    return not NOT_NEW.search(re.sub(r"(?i)injury/illness", "", str(reason)))


def season(cache, y):
    p = pd.read_csv(f"{cache}/player_logs_{y}.csv").dropna(subset=["minutes"])
    p = p[(p.minutes > 0) & (p.game_date <= LAST_DAY)].sort_values("game_date")
    lists = out_lists(cache, y, g_league=True)
    first, last = min(d for _, d in lists), min(LAST_DAY, max(d for _, d in lists))
    days = {t: sorted(set(g.game_date)) for t, g in p.groupby("team")}
    out = []
    for pid, g in p.groupby("player_id"):
        rows = list(zip(g.game_date, g.team, g.minutes))
        for k, (day, team, minutes) in enumerate(rows):
            after = [d for d in days[team] if d > day][:1]
            again = rows[k + 1][0] if k + 1 < len(rows) else None
            why, wait = [], 999
            if after:
                wait = (pd.Timestamp(after[0]) - pd.Timestamp(day)).days
                out_next = lists.get((team, after[0]), {})
                if again != after[0] and pid in out_next:
                    why = [out_next[pid]]
            gap = (pd.Timestamp(again) - pd.Timestamp(day)).days if again else 999
            out.append({"season": y, "date": day, "team": team, "player": pid, "minutes": minutes,
                        "missed_next": int(bool(after) and again != after[0]), "days_to_next": gap,
                        "on_list": int(bool(why)), "injury_listed": int(any(new_injury(r) for r in why)),
                        "part": body_part(why), "strain": int(any(new_injury(r) and "strain" in str(r).lower() for r in why)),
                        "sore_only": int(bool(why) and all(re.search("sore|tight|pain|discomfort", str(r), re.I) for r in why)),
                        "list_covers": int(wait <= 14 and first <= day and after[0] <= last),
                        "days_left": (pd.Timestamp(days[team][-1]) - pd.Timestamp(day)).days})
    return pd.DataFrame(out)


def history(p):
    """What was known about each player before each game."""
    p = p.sort_values(["player", "date"]).reset_index(drop=True)
    g = p.groupby(["player", "season"])
    n = g.cumcount()
    so_far = (g.minutes.cumsum() - p.minutes) / n.where(n > 0)
    mean = g.minutes.mean().rename("last_year").reset_index()
    mean["season"] += 1
    last_year = p[["player", "season"]].merge(mean, how="left").last_year
    p["usual_minutes"] = np.where((n >= 5) | last_year.isna(), so_far, last_year)
    long = (p.injury_listed.eq(1) & p.days_to_next.gt(7)).astype(int)
    p["long_injury"] = long
    p["injuries_this_season"] = long.groupby([p.player, p.season]).cumsum() - long
    total = p.groupby(["player", "season"]).long_injury.sum().rename("injuries_last_season").reset_index()
    total["season"] += 1
    p["injuries_last_season"] = p[["player", "season"]].merge(total, how="left").injuries_last_season.fillna(0).astype(int)
    return p


def last_weeks(p):
    """Minutes played and games missed in the days before each game."""
    p = p.reset_index(drop=True)
    day = pd.to_datetime(p.date).to_numpy("datetime64[D]").astype(int)
    short = (p.injury_listed.eq(1) & p.days_to_next.le(7)).astype(int)
    count = {"short_injuries_28": short, "long_injuries_28": p.long_injury,
             "other_absences_28": (p.missed_next.eq(1) & p.injury_listed.eq(0)).astype(int)}
    new = {k: np.zeros(len(p)) for k in ("minutes_1", "minutes_7", "minutes_28", *count)}
    same = np.full(len(p), np.nan)
    for at in p.groupby("player").indices.values():
        d, k = day[at], np.arange(len(at))
        total = np.r_[0, p.minutes.to_numpy()[at].cumsum()]
        for w in (1, 7, 28):
            new[f"minutes_{w}"][at] = total[k] - total[np.searchsorted(d, d - w)]
        start = np.searchsorted(d, d - 28)
        for name, v in count.items():
            v = np.r_[0, v.to_numpy()[at].cumsum()]
            new[name][at] = v[k] - v[start]
        part, was_short = p.part.to_numpy()[at], short.to_numpy()[at]
        for i in np.flatnonzero(p.long_injury.to_numpy()[at]):
            before = [part[j] for j in range(start[i], i) if was_short[j]]
            if before:
                same[at[i]] = float(part[i] != "" and part[i] in before)
    for k, v in new.items():
        p[k] = v.astype(int)
    return p.assign(same_part=same)


def ages(p, cache, births):
    names = pd.concat([pd.read_csv(f"{cache}/player_logs_{y}.csv", usecols=["player_id", "player"]) for y in range(2018, 2027)])
    names = names.drop_duplicates("player_id", keep="last").set_index("player_id").player.map(one_name)
    b = pd.read_csv(f"{births}/Player Career Info.csv")
    b = b[b["to"] >= 2019].assign(name=lambda q: q.player.map(one_name)).drop_duplicates("name").set_index("name").birth_date
    born = pd.to_datetime(p.player.map(names).map(b))
    return ((pd.to_datetime(p.date) - born).dt.days / 365.25).round(1)


if __name__ == "__main__":
    p = history(pd.concat([season(sys.argv[1], y) for y in range(2018, 2027)], ignore_index=True))
    p = last_weeks(p)
    p["age"] = ages(p, *sys.argv[1:3])
    d = pd.read_csv("data/games.csv.gz")
    d = d[d.game_no_h.notna()]
    sides = []
    for s, name in (("h", "home"), ("a", "away")):
        sides.append(pd.DataFrame({"season": d.season, "date": d.date, "team": d[name], "at_home": int(s == "h"),
                                   "rest": rest_category(d, s), "travelled": d["travelled_" + s],
                                   "game_no": d["game_no_" + s], "density": d["density_current_" + s]}))
    p = p.merge(pd.concat(sides), on=["season", "date", "team"])
    p = p[p.list_covers.eq(1) & p.days_left.ge(10) & p.usual_minutes.notna()]
    number = {k: i for i, k in enumerate(np.random.default_rng(7).permutation(p.player.unique()))}
    p["player"] = p.player.map(number)
    p["usual_minutes"] = p.usual_minutes.round(4)
    p = p.drop(columns=["list_covers", "part"]).sort_values(["season", "date", "team", "player"])
    p.to_csv("data/player_games.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(len(p), "player-games,", p.long_injury.sum(), "new long injuries")
