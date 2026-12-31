#!/usr/bin/env python3
"""Win chance for every NBA game, for the main app.

Model
  inputs     schedule, team strength and form, who is out, and how good the
             available players are: 46 numbers
  Elo        K=10, home court +40 in the expectation, pregame ratings,
             carried across seasons without regression
  players    how good each player is, see players.py
  1. a first estimate, a logistic regression on four things: team strength
     (Elo), the players available, the scoring margins and back-to-backs
  2. XGBoost, max_depth=2, learning_rate=0.01, 250 trees: small corrections
     to the first estimate, from the other 45 inputs
  training   a season is predicted by a model that has only seen the
             seasons before it. The current season uses everything
             from 2018-19 to last season.
  saved      docs/app/model-<season>.json, one trained model for each season.
             It is trained once and then only read, so everything that shows
             a win chance (the app, the glasses, the scrolling page) has
             the same model.

Data: airball_api https://airball-api.onrender.com
  GET /v1/schedule?season=<start year>           one row per team-game
  GET /v1/players/game-logs?season=<start year>  usual minutes
  GET /v1/injuries?season=<start year>           who was out, game by game

Who is out: for each team, the usual minutes of the players who are Out in
the last version of the NBA's injury report for that game. Usual minutes are
the player's average so far this season, or last season's before his first
game; players with neither are left out of the sum. G League players do not
count. For a coming game whose report is not in yet, the list of the team's
last game is used and the game is marked (r = 0).

Form (win %, streak, last ten, margin) uses earlier games of the same season
only, so coming games have the form of each team's last played game.

Output, in docs/app/:
  win-chance-<season>.json   played games plus each team's next game only.
                             A prediction is frozen at tip-off.
  steps-<season>.json        the model's trees and each game's inputs, for
                             Step by step and What if on the app's Game page
  players-<season>.json      the players of each team's next game with their
                             scores and usual minutes, for What if
  model-card.json            the track record, for the app's Model page
  model-<season>.json        the trained model, see above
--fresh downloads the current season again; past seasons stay in .cache/.
check_feed.py stops the scheduled update if the files look wrong.
"""
import json
import math
import os
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import shap

from feature_names import DISPLAY_NAMES, MEANINGS
from players import SAMPLES, Players, score, week

BASE = "https://airball-api.onrender.com"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
FEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "app")
SEASONS = list(range(2018, 2027))          # 2018-19 .. 2026-27
FIRST_TESTED = 2020     # the first season with two seasons before it
VERSION = 2     # of the model. Files made by another one are worked out
                # again, except this season's started games: they keep the
                # numbers they were shown with, from the older model.
MODEL = dict(max_depth=2, learning_rate=0.01, n_estimators=250,
             eval_metric="logloss", tree_method="hist", random_state=42)
# Without a first estimate the trees need bigger steps. Only used to compare
# versions of the model on the Model page.
TREES_ONLY = {**MODEL, "learning_rate": 0.03}
ELO_K, ELO_HOME, ELO_START = 10.0, 40.0, 1500.0

CURRENT = max(SEASONS)
APP_SEASONS = tuple(range(CURRENT - 4, CURRENT + 1))   # the seasons the app shows
NOW = datetime.fromisoformat(os.environ["NOW"]) if os.environ.get("NOW") \
    else datetime.now(timezone.utc)
TODAY = NOW.astimezone(ZoneInfo("America/New_York")).date()   # NBA dates

# The Model page compares versions of the model built from these groups.
# A new feature without a group or a plain name stops the run on purpose.
OUT_FEATS = {"out_mpg_home", "out_mpg_away", "injury_advantage_mpg",
       "out_count_diff", "elo_diff_x_injury_adv"}
STRENGTH = {"win_pct_before_home", "win_pct_before_away", "win_pct_diff",
            "streak_home", "streak_away", "streak_diff",
            "last10_win_pct_diff", "margin_per_game_diff", "elo_home",
            "elo_away", "elo_diff_home_adj", "win_pct_diff_x_streak_diff"}
PLAYERS = {"lineup_diff"}
FLAGS = {"back_to_back_home", "back_to_back_away", "three_in_four_home",
         "three_in_four_away", "four_in_six_home", "four_in_six_away",
         "high_altitude_venue", "neutral_site"}      # shown as yes or no
SCHEDULE = {"rest_advantage_days", "rest_days_home", "rest_days_away",
            "back_to_back_home", "back_to_back_away", "travel_1000km_home",
            "travel_1000km_away", "travel_advantage_1000km",
            "tz_change_home", "tz_change_away", "tz_advantage_hours",
            "games_prev7_diff", "games_prev14_diff", "b2b_prev14_diff",
            "cum_travel_7d_diff_1000km", "cum_travel_14d_diff_1000km",
            "three_in_four_home", "three_in_four_away", "four_in_six_home",
            "four_in_six_away", "venue_elevation_1000m",
            "elevation_change_home_1000m", "elevation_change_away_1000m",
            "high_altitude_venue", "neutral_site", "elo_diff_x_rest_adv",
            "win_pct_diff_x_rest_adv", "rest_adv_x_travel_adv"}

# What the 250 small steps looked at, for one sentence under Step by step.
# Every input except lineup_diff is in one topic. The app has the same order.
TOPICS = (
    OUT_FEATS,                                          # missing minutes
    {"rest_advantage_days", "rest_days_home", "rest_days_away",
     "back_to_back_home", "back_to_back_away",
     "elo_diff_x_rest_adv", "win_pct_diff_x_rest_adv"},  # rest
    {"travel_1000km_home", "travel_1000km_away", "travel_advantage_1000km",
     "tz_change_home", "tz_change_away", "tz_advantage_hours",
     "cum_travel_7d_diff_1000km", "cum_travel_14d_diff_1000km",
     "rest_adv_x_travel_adv"},                          # travel
    {"games_prev7_diff", "games_prev14_diff", "b2b_prev14_diff",
     "three_in_four_home", "three_in_four_away",
     "four_in_six_home", "four_in_six_away"},           # recent games
    STRENGTH - {"elo_home", "elo_away", "elo_diff_home_adj"},   # past results
    {"elo_home", "elo_away", "elo_diff_home_adj"},      # team strength
    {"venue_elevation_1000m", "elevation_change_home_1000m",
     "elevation_change_away_1000m", "high_altitude_venue",
     "neutral_site"})                                   # the arena

TEAMS = set("""ATL BKN BOS CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM
MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS""".split())


def fetch(path, cache_name, timeout=600, retries=8):
    os.makedirs(CACHE, exist_ok=True)
    cache_path = os.path.join(CACHE, cache_name)
    # Past seasons never change. --fresh downloads the current one again.
    fresh = "--fresh" in sys.argv and cache_name.endswith(f"_{CURRENT}.json")
    if not fresh and os.path.exists(cache_path) and os.path.getsize(cache_path) > 100:
        try:
            with open(cache_path) as fh:
                return json.load(fh)
        except Exception:
            pass
    url = BASE + path
    last_err = None
    for attempt in range(retries):
        try:
            print(f"fetch {url} (attempt {attempt + 1})", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "xgb-site/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            data = json.loads(raw)
            tmp = cache_path + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(raw)
            os.replace(tmp, cache_path)
            return data
        except Exception as exc:  # cold starts / slow first-ever season parses
            last_err = exc
            print(f"  failed: {exc}; retrying after pause", flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {last_err}")


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan


def flag(v):
    return 1.0 if v is True else (0.0 if v is False else math.nan)


def download():
    jobs = {}
    for s in SEASONS:
        jobs[f"sched{s}"] = (f"/v1/schedule?season={s}", f"sched_{s}.json")
        jobs[f"logs{s}"] = (f"/v1/players/game-logs?season={s}", f"logs_{s}.json")
        jobs[f"out{s}"] = (f"/v1/injuries?season={s}", f"injuries_{s}.json")
    data = {}
    # 2 workers: the free Render instance drops/502s under heavier concurrency
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {k: pool.submit(fetch, p, c) for k, (p, c) in jobs.items()}
        for k, fut in futs.items():
            data[k] = fut.result()["data"]
            print(f"got {k}", flush=True)
    return data


class Absences:
    """Who is out, and how many minutes a game that takes away."""

    def __init__(self, data):
        self.lists = {}                  # (team, date) -> [player, ...], filed only
        self.dates = defaultdict(list)   # (season, team) -> dates with a list
        for s in SEASONS:
            for g in data[f"out{s}"]["games"]:
                if not g["filed"]:
                    continue
                self.lists[g["team"], g["date"]] = [
                    p["player_id"] or p["player"] for p in g["players"]
                    if p["status"] == "Out" and p["type"] != "g_league"]
                self.dates[s, g["team"]].append(g["date"])
        for dates in self.dates.values():
            dates.sort()
        self.minutes = defaultdict(list)     # (season, player id) -> [(date, min)]
        for s in SEASONS:
            for row in data[f"logs{s}"]["logs"]:
                if row.get("minutes") is not None:
                    self.minutes[s, str(row["player_id"])].append(
                        (row["date"], float(row["minutes"])))

    def usual(self, season, player, day):
        """Average minutes before this day, else last season's average."""
        before = [m for d, m in self.minutes.get((season, player), []) if d < day] \
            or [m for _, m in self.minutes.get((season - 1, player), [])]
        return float(np.mean(before)) if before else None

    def listed(self, season, team, day):
        """(players out, whether the team has filed). Until a team has filed,
        the list of its last game."""
        if (team, day) in self.lists:
            return self.lists[team, day], True
        earlier = [d for d in self.dates[season, team] if d < day]
        return (self.lists[team, earlier[-1]] if earlier else []), False

    def of(self, season, team, day):
        """(minutes a game missing, players out, whether the team has filed)"""
        out, filed = self.listed(season, team, day)
        usual = [self.usual(season, p, day) for p in out]
        return sum(m for m in usual if m is not None), float(len(out)), filed


def build_records(data):
    # ---- pair team-game rows into games ------------------------------------
    games = []
    for s in SEASONS:
        rows = data[f"sched{s}"]["games"]
        by_id = defaultdict(list)
        for r in rows:
            if (r.get("season_phase") or "").lower() in ("preseason", "pre-season"):
                continue
            by_id[r["game_id"]].append(r)
        for gid, pair in by_id.items():
            if len(pair) != 2:
                continue
            home = next((r for r in pair if r.get("is_home")), None)
            away = next((r for r in pair if r is not home), None)
            if home is None:
                continue
            # All-Star and exhibition sides are not NBA teams.
            if not {home["team"], away["team"]} <= TEAMS:
                continue
            games.append({"season": s, "game_id": gid,
                          "home_row": home, "away_row": away,
                          "date": home["game_date_local"],
                          "tipoff": home.get("tipoff_utc") or home["game_date_local"]})
    games.sort(key=lambda g: (g["tipoff"], g["date"]))
    print(f"games paired: {len(games)}", flush=True)
    for s in SEASONS:
        gs = [g for g in games if g["season"] == s]
        played = sum(1 for g in gs if g["home_row"].get("score_for") is not None)
        print(f"  {s}: {len(gs)} games, {played} played", flush=True)

    out = Absences(data)
    values = Players(data, SEASONS, TEAMS, out)
    # ---- form, Elo and inputs, game by game ----------------------------------
    elo = defaultdict(lambda: ELO_START)
    form = {}  # (season, tri) -> dict(wins, games, streak, results[], margin_sum)

    def form_state(season, tri):
        return form.setdefault((season, tri),
                               {"wins": 0, "games": 0, "streak": 0,
                                "results": [], "margin_sum": 0.0})

    def form_feats(state):
        n = state["games"]
        win_pct = state["wins"] / n if n else math.nan
        last10 = (float(np.mean(state["results"][-10:]))
                  if state["results"] else math.nan)
        margin_pg = state["margin_sum"] / n if n else math.nan
        return win_pct, float(state["streak"]), last10, margin_pg

    records = []
    for g in games:
        s, hr, ar = g["season"], g["home_row"], g["away_row"]
        home, away = hr["team"], ar["team"]
        played = hr.get("score_for") is not None and ar.get("score_for") is not None
        hs, as_ = (hr["score_for"], ar["score_for"]) if played else (None, None)

        h_wp, h_streak, h_l10, h_mgn = form_feats(form_state(s, home))
        a_wp, a_streak, a_l10, a_mgn = form_feats(form_state(s, away))
        elo_h, elo_a = elo[home], elo[away]
        # No home advantage at a neutral venue: nobody is at home there.
        elo_diff = elo_h + (0 if flag(hr.get("is_neutral_site")) else ELO_HOME) - elo_a
        h_out, h_out_n, h_filed = out.of(s, home, g["date"])
        a_out, a_out_n, a_filed = out.of(s, away, g["date"])

        values.update(g["date"], TODAY.isoformat() if s == CURRENT and not played else None)
        lineups = {"home": values.lineup(s, home, g["date"]),
                   "away": values.lineup(s, away, g["date"])}
        known = lineups["home"] and lineups["away"]

        rest_adv = num(hr.get("rest_advantage_days"))
        travel_adv = num(hr.get("travel_advantage_km")) / 1000.0
        wp_diff = h_wp - a_wp
        injury_adv = a_out - h_out

        feats = {
            # SCHEDULE
            "rest_advantage_days": rest_adv,
            "rest_days_home": num(hr.get("rest_days_calendar")),
            "rest_days_away": num(ar.get("rest_days_calendar")),
            "back_to_back_home": flag(hr.get("is_back_to_back")),
            "back_to_back_away": flag(ar.get("is_back_to_back")),
            "travel_1000km_home": num(hr.get("travel_distance_km")) / 1000.0,
            "travel_1000km_away": num(ar.get("travel_distance_km")) / 1000.0,
            "travel_advantage_1000km": travel_adv,
            "tz_change_home": num(hr.get("tz_offset_change_hours")),
            "tz_change_away": num(ar.get("tz_offset_change_hours")),
            "tz_advantage_hours": num(hr.get("tz_advantage_hours")),
            "games_prev7_diff": num(hr.get("games_in_prev_7d_incl"))
                                - num(ar.get("games_in_prev_7d_incl")),
            "games_prev14_diff": num(hr.get("games_in_prev_14d_incl"))
                                 - num(ar.get("games_in_prev_14d_incl")),
            "b2b_prev14_diff": num(hr.get("back_to_backs_in_prev_14d"))
                               - num(ar.get("back_to_backs_in_prev_14d")),
            "cum_travel_7d_diff_1000km": (num(hr.get("cumulative_travel_km_7d"))
                                          - num(ar.get("cumulative_travel_km_7d"))) / 1000.0,
            "cum_travel_14d_diff_1000km": (num(hr.get("cumulative_travel_km_14d"))
                                           - num(ar.get("cumulative_travel_km_14d"))) / 1000.0,
            "three_in_four_home": flag(hr.get("is_three_in_four")),
            "three_in_four_away": flag(ar.get("is_three_in_four")),
            "four_in_six_home": flag(hr.get("is_four_in_six")),
            "four_in_six_away": flag(ar.get("is_four_in_six")),
            "venue_elevation_1000m": num(hr.get("venue_elevation_m")) / 1000.0,
            "elevation_change_home_1000m": num(hr.get("elevation_change_m")) / 1000.0,
            "elevation_change_away_1000m": num(ar.get("elevation_change_m")) / 1000.0,
            "high_altitude_venue": flag(hr.get("is_high_altitude_venue")),
            "neutral_site": flag(hr.get("is_neutral_site")),
            # FORM (prior games this season only) + Elo
            "win_pct_before_home": h_wp,
            "win_pct_before_away": a_wp,
            "win_pct_diff": wp_diff,
            "streak_home": h_streak,
            "streak_away": a_streak,
            "streak_diff": h_streak - a_streak,
            "last10_win_pct_diff": h_l10 - a_l10,
            "margin_per_game_diff": h_mgn - a_mgn,
            "elo_home": elo_h,
            "elo_away": elo_a,
            "elo_diff_home_adj": elo_diff,
            # WHO IS OUT (their usual minutes)
            "out_mpg_home": h_out,
            "out_mpg_away": a_out,
            "injury_advantage_mpg": injury_adv,
            "out_count_diff": a_out_n - h_out_n,
            # INTERACTIONS
            "elo_diff_x_rest_adv": elo_diff / 100.0 * rest_adv,
            "win_pct_diff_x_rest_adv": wp_diff * rest_adv,
            "elo_diff_x_injury_adv": elo_diff / 100.0 * injury_adv / 10.0,
            "rest_adv_x_travel_adv": rest_adv * travel_adv,
            "win_pct_diff_x_streak_diff": wp_diff * (h_streak - a_streak),
            # HOW GOOD THE AVAILABLE PLAYERS ARE. Always the last input: the
            # trees do not use it, only the first estimate does.
            "lineup_diff": lineups["home"]["strength"] - lineups["away"]["strength"]
                           if known else math.nan,
        }
        records.append({
            "date": g["date"], "season": s, "home": home, "away": away,
            "game_id": str(g["game_id"]), "tipoff": g["tipoff"],
            "report": h_filed and a_filed, "played": played,
            "home_win": (1 if hs > as_ else 0) if played else None,
            "feats": feats,
            "lineups": lineups if known and not played else None,
        })

        if played:  # update state only after featurising (no leakage)
            for tri, won, margin in ((home, hs > as_, hs - as_),
                                     (away, as_ > hs, as_ - hs)):
                st = form_state(s, tri)
                st["games"] += 1
                st["wins"] += int(won)
                st["margin_sum"] += margin
                st["results"].append(int(won))
                st["streak"] = (st["streak"] + 1 if won and st["streak"] > 0
                                else 1 if won
                                else st["streak"] - 1 if st["streak"] < 0 else -1)
            expected_home = 1.0 / (1.0 + 10 ** (-elo_diff / 400.0))
            delta = ELO_K * ((1.0 if hs > as_ else 0.0) - expected_home)
            elo[home] += delta
            elo[away] -= delta

    return records, values


def first_inputs(X, names):
    """What the first estimate looks at. Each column is one big move of Step
    by step, except the third: it belongs to the players, and says whether
    the lineups are known yet. At the start of a season they are not."""
    def col(n):
        return np.nan_to_num(X[:, names.index(n)])
    return np.c_[col("elo_diff_home_adj") / 100, col("lineup_diff"),
                 ~np.isnan(X[:, names.index("lineup_diff")]),
                 col("margin_per_game_diff"),
                 col("back_to_back_away") - col("back_to_back_home")].astype(float)


def fit_first(F, y, weight=None):
    """The first estimate: [constant, one number for each column of F]"""
    scale = StandardScaler().fit(F)
    line = LogisticRegression().fit(scale.transform(F), y, sample_weight=weight)
    slopes = line.coef_[0] / scale.scale_
    return [float(line.intercept_[0] - (slopes * scale.mean_).sum())] + [float(v) for v in slopes]


def season_model(season, X, F, y):
    """The model of one season: (first estimate, trees). It is trained once,
    on the seasons before it, and saved. After that the saved one is used. To
    train it again, for example after changing MODEL or the inputs, delete the
    files; one made by another VERSION is replaced by itself.

    X the inputs of the trees, F the inputs of the first estimate. The first
    estimate is saved inside the XGBoost file, as the attribute "first"."""
    path = os.path.join(FEED, f"model-{season}.json")
    if os.path.exists(path):
        model = XGBClassifier()
        model.load_model(path)
        booster = model.get_booster()
        if (booster.attr("version") == str(VERSION) and
                (booster.num_boosted_rounds(), booster.num_features()) == (
                    MODEL["n_estimators"], X.shape[1])):
            return json.loads(booster.attr("first")), model
    print(f"training the model of {season_name(season)}", flush=True)
    first = fit_first(F, y)
    model = XGBClassifier(**MODEL).fit(X, y, base_margin=first[0] + F @ first[1:])
    model.get_booster().set_attr(first=json.dumps(first), version=str(VERSION))
    os.makedirs(FEED, exist_ok=True)
    model.save_model(path)
    return first, model


# Two equal teams, in the columns of first_inputs: home court is the only gap.
EQUAL_TEAMS = np.array([ELO_HOME / 100, 0, 1, 0, 0])


def read_trees(model, first):
    """The model as plain lists, so that the app can walk through it.

    start   log-odds of two equal teams, one of them at home. Every game
            starts here.
    trees   one per step. A question is [input number, threshold,
            1 if a missing value goes to the first side, first side, second
            side]. The first side is for a value below the threshold. A side
            is another question or a number: what is added to the log-odds.
    """
    learner = json.loads(model.get_booster().save_raw("json"))["learner"]
    trees = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        def side(i):
            if t["left_children"][i] < 0:
                return round(t["split_conditions"][i], 5)
            return [t["split_indices"][i], round(t["split_conditions"][i], 5),
                    int(t["default_left"][i]),
                    side(t["left_children"][i]), side(t["right_children"][i])]
        trees.append(side(0))
    return {"start": round(first[0] + float(np.dot(EQUAL_TEAMS, first[1:])), 5), "trees": trees}


def last_step(model, values, start):
    """Where the steps end for one game, worked out as the app does it.
    start: the log-odds of the first estimate."""
    total = start
    for node in model["trees"]:
        while isinstance(node, list):
            v = values[node[0]]
            first = node[2] if v is None else v < node[1]
            node = node[3] if first else node[4]
        total += node
    return 1 / (1 + math.exp(-total))


def auc(y, p):
    return round(float(roc_auc_score(y, p)), 3)


def train_and_test(records):
    """Every season from FIRST_TESTED on, predicted by a model that has only
    seen the seasons before it. Returns the inputs, the win chances, the SHAP
    values and steps of the seasons the app shows, and the track record."""
    names = list(records[0]["feats"])
    if names[-1] != "lineup_diff" or sorted(n for t in TOPICS for n in t) != sorted(names[:-1]):
        raise SystemExit("every input needs one topic, and lineup_diff comes last")
    missing = [n for n in names if n not in OUT_FEATS | STRENGTH | SCHEDULE | PLAYERS
               or n not in DISPLAY_NAMES or n not in MEANINGS]
    if missing:
        raise SystemExit(f"features without a group or a name: {missing}")
    X = np.array([[r["feats"][f] for f in names] for r in records], dtype=float)
    y = np.array([-1 if r["home_win"] is None else r["home_win"] for r in records])
    season = np.array([r["season"] for r in records])
    played = y >= 0
    F = first_inputs(X, names)
    groups = (("Schedule only", SCHEDULE - {"elo_diff_x_rest_adv",
                                            "win_pct_diff_x_rest_adv"}),
              ("Team strength only", STRENGTH),
              ("Strength and schedule", STRENGTH | SCHEDULE),
              ("With who is out", STRENGTH | SCHEDULE | OUT_FEATS))
    part = {label: np.full(len(y), np.nan) for label, _ in groups}
    prob = np.full(len(y), np.nan)
    shap_vals = np.full(X.shape, np.nan)
    steps = {"start": np.full(len(y), np.nan), "moves": np.full((len(y), 4), np.nan),
             "topics": np.full((len(y), len(TOPICS)), np.nan), "models": {}}
    for s in range(FIRST_TESTED, CURRENT + 1):
        train, test = played & (season < s), season == s
        for label, keep in groups:       # to compare, on the Model page
            cols = [i for i, n in enumerate(names) if n in keep]
            trees = XGBClassifier(**TREES_ONLY).fit(X[train][:, cols], y[train])
            part[label][test] = trees.predict_proba(X[test][:, cols])[:, 1]
        # the one that everything shows
        first, model = season_model(s, X[train][:, :-1], F[train], y[train])
        slopes = np.array(first[1:])
        start = first[0] + F[test] @ slopes
        prob[test] = model.predict_proba(X[test][:, :-1], base_margin=start)[:, 1]
        if s not in APP_SEASONS:
            continue
        explain = shap.TreeExplainer(model)
        small = np.asarray(explain.shap_values(X[test][:, :-1]))
        # shap starts from XGBoost's own base score. The model does not use it,
        # it starts from the first estimate.
        own = json.loads(model.get_booster().save_config())["learner"]["learner_model_param"]
        own = float(own["base_score"].strip("[]"))
        base = float(np.ravel(explain.expected_value)[-1]) - math.log(own / (1 - own))
        # The arrows: the trees plus the first estimate, against the average game.
        push = (F[test] - F[train].mean(axis=0)) * slopes
        values = np.c_[small, push[:, 1] + push[:, 2]]
        values[:, names.index("elo_diff_home_adj")] += push[:, 0]
        values[:, names.index("margin_per_game_diff")] += push[:, 3]
        for name, sign in (("back_to_back_home", -1), ("back_to_back_away", 1)):
            i = names.index(name)
            flags = np.nan_to_num(X[:, i])
            values[:, i] += sign * slopes[4] * (flags[test] - flags[train].mean())
        # They must add back up to the prediction, or the arrows are wrong.
        middle = base + first[0] + F[train].mean(axis=0) @ slopes
        back = 1 / (1 + np.exp(-(middle + values.sum(axis=1))))
        if np.abs(back - prob[test]).max() > 0.001:
            raise SystemExit("the arrows do not add up to the predictions")
        shap_vals[test] = values
        steps["models"][s] = read_trees(model, first)
        steps["start"][test] = start
        moves = (F[test] - EQUAL_TEAMS) * slopes
        steps["moves"][test] = np.c_[moves[:, 0], moves[:, 1] + moves[:, 2], moves[:, 3:]]
        steps["topics"][test] = np.stack([small[:, [names.index(n) for n in t]].sum(axis=1)
                                          for t in TOPICS], axis=1)
        if s == CURRENT:
            steps["slope"], steps["slopes"] = slopes[1], other_slopes(F[train], y[train], [
                r["date"] for r, t in zip(records, train) if t])

    stronger = X[:, names.index("elo_home")] > X[:, names.index("elo_away")]
    past = played & (season >= FIRST_TESTED) & (season < CURRENT)

    def row(label, mask):
        return {"label": label, "games": int(mask.sum()),
                "right": round(float(np.mean((prob[mask] >= .5) == y[mask])), 3),
                "stronger": round(float(np.mean(stronger[mask] == y[mask])), 3),
                "home": round(float(np.mean(y[mask])), 3)}
    bins = []
    for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01)):
        t = past & (prob >= lo) & (prob < hi)
        bins.append({"said": round(float(prob[t].mean()), 3),
                     "was": round(float(y[t].mean()), 3), "games": int(t.sum())})
    print(f"log loss {log_loss(y[past], prob[past]):.4f}, "
          f"AUC {auc(y[past], prob[past])}", flush=True)
    return names, X, prob, shap_vals, steps, {
        "train": f"2018-19 to {season_name(CURRENT - 1)}",
        "all": row(f"{season_name(FIRST_TESTED)} to {season_name(CURRENT - 1)}", past),
        "seasons": [row(season_name(s), played & (season == s))
                    for s in range(FIRST_TESTED, CURRENT)],
        "calibration": bins,
        "versions": [{"name": label, "auc": auc(y[past], part[label][past])}
                     for label, _ in groups]
                    + [{"name": "With how good they are", "auc": auc(y[past], prob[past])}]}


def other_slopes(F, y, dates):
    """What a point of lineup strength is worth in the first estimate, worked
    out again with other weeks of past games: one for each of the players'
    samples. What if uses them for its likely range."""
    weeks, which = np.unique([week(d) for d in dates], return_inverse=True)
    rng = np.random.default_rng(2)
    made = []
    for _ in range(SAMPLES):
        times = np.bincount(rng.integers(len(weeks), size=len(weeks)), minlength=len(weeks))
        made.append(fit_first(F, y, times[which] + 1e-9)[2])
    return made


def season_name(s):
    return f"{s}-{str(s + 1)[-2:]}"


def save_steps(season, made, model, entries, games, frozen=()):
    """steps-<season>.json
    models   [{start, trees}], see read_trees. Normally one. If the model is
             ever trained differently, the older one stays for as long as a
             frozen game needs it.
    games    game id -> [which model,
                         the 46 inputs, in the order of "factors" in
                           win-chance-<season>.json, null when not known yet,
                         log-odds of the first estimate,
                         the four big moves from start to there: team strength,
                           players available, scoring margins, back-to-backs,
                         how far each of the seven TOPICS moved the small steps]

    entries holds this run's numbers. A game that has started (its id is in
    frozen) keeps the numbers it had at tip-off, like its win chance. A coming
    game always takes this run's numbers, so its steps stay in step with the
    players file. A game whose steps do not end at its win chance is left
    out, and the app shows only the arrows for it.
    """
    path = os.path.join(FEED, f"steps-{season}.json")
    last = {"models": [], "games": {}}
    if os.path.exists(path):
        with open(path) as fh:
            file = json.load(fh)
        if file.get("version") == VERSION:
            last = file
    models, kept = [], {}
    for g in games:
        tries = [(model, entries[g["id"]])]
        if g["id"] in frozen and g["id"] in last["games"]:
            which, *entry = last["games"][g["id"]]
            tries.insert(0, (last["models"][which], entry))
        for m, entry in tries:
            if abs(last_step(m, entry[0], entry[1]) - g["p"]) < 0.002:
                if m not in models:
                    models.append(m)
                kept[g["id"]] = [models.index(m), *entry]
                break
    with open(path, "w") as fh:
        json.dump({"season": season, "version": VERSION, "made": made, "models": models,
                   "games": kept}, fh, separators=(",", ":"))
    print(path, os.path.getsize(path), f"steps for {len(kept)} of "
          f"{len(games)} games, {len(models)} model(s)", flush=True)


def save_players(made, games, records, values, steps):
    """players-<season>.json, for What if
    slope    log-odds for one point of lineup strength
    slopes   the same with other samples of past games
    games    game id -> {low: value of a bench player, home: [...], away: [...]}
             a player: [id, name, score, likely range from, to, usual minutes,
                        weight in the lineup, value, 1 if out, the value with
                        other samples of past games]
    Only each team's next game, and only this season.
    """
    samples = values.samples(TODAY.isoformat())
    by_id = {r["game_id"]: r for r in records}
    kept = {}
    for g in games:
        lineups = by_id[g["id"]]["lineups"]
        if not lineups:
            continue
        kept[g["id"]] = {"low": round(lineups["home"]["low"], 3)}
        for side, line in lineups.items():
            rows = []
            for p in sorted(line["players"], key=lambda p: -p["usual"]):
                other = [s.get(p["id"], p["value"]) if s else p["value"] for s in samples]
                low, high = np.percentile(other, [10, 90])
                mine = score(p["value"])
                rows.append([p["id"], values.names[p["id"]], mine,
                             min(mine, score(low)), max(mine, score(high)),
                             round(p["usual"], 2), round(p["weight"], 3), round(p["value"], 3),
                             int(p["out"]), [round(v, 1) for v in other]])
            kept[g["id"]][side] = rows
    path = os.path.join(FEED, f"players-{CURRENT}.json")
    with open(path, "w") as fh:
        json.dump({"season": CURRENT, "version": VERSION, "made": made,
                   "slope": round(float(steps["slope"]), 5),
                   "slopes": [round(v, 5) for v in steps["slopes"]], "games": kept},
                  fh, separators=(",", ":"), ensure_ascii=False)
    print(path, os.path.getsize(path), f"players for {len(kept)} games", flush=True)


def app_feed(records, values, names, X, prob, shap_vals, steps, card, report_time):
    """win-chance-<season>.json
    factors  [plain name, meaning, 1 if yes/no]
    p        home team's win chance
    r        1 when both teams had filed their injury report
    x        the 12 largest SHAP values, highest first:
             [factor number, value, SHAP in log-odds]
    report   when the newest injury report was published
    """
    os.makedirs(FEED, exist_ok=True)
    made = NOW.strftime("%Y-%m-%dT%H:%M:%SZ")

    def started(r):
        return str(r["tipoff"])[:16] <= made[:16]
    upcoming = {}                       # team -> tip-off of its next game
    for r in records:
        if r["season"] == CURRENT and not r["played"] and not started(r):
            for t in (r["home"], r["away"]):
                upcoming[t] = min(upcoming.get(t, "9"), str(r["tipoff"]))

    shown = []
    for season in APP_SEASONS:
        path = os.path.join(FEED, f"win-chance-{season}.json")
        before, frozen = {}, {}
        if os.path.exists(path):
            with open(path) as fh:
                last = json.load(fh)
            # A file made by another version of the model: past seasons are
            # worked out once more, by a model that has only seen the
            # seasons before. This season's started games are not: they
            # keep the numbers they were shown with before tip-off, from
            # the older model. Only future games get the new model.
            if last.get("version") == VERSION:
                before = {g["id"]: g for g in last["games"]}
            elif season == CURRENT:
                # The arrows point into the old file's list of factors, so
                # point them at the same factors in this run's list. An
                # arrow whose factor no longer exists is dropped, and
                # check_feed then stops the run rather than mislabel it.
                at = {DISPLAY_NAMES[n]: j for j, n in enumerate(names)}
                for g in last["games"]:
                    g = {**g, "x": [[at[last["factors"][j][0]], v, push]
                                     for j, v, push in g["x"]
                                     if last["factors"][j][0] in at]}
                    frozen[g["id"]] = g
        # A finished season does not change, so its files are written once.
        if season < CURRENT and before and os.path.exists(
                os.path.join(FEED, f"steps-{season}.json")) and all(
                r["game_id"] in before for r in records if r["season"] == season):
            continue
        games, entries, coming = [], {}, []
        for i, r in enumerate(records):
            if r["season"] != season:
                continue
            entries[r["game_id"]] = [
                [None if math.isnan(v) else round(float(v), 5) for v in X[i].astype(np.float32)],
                round(float(steps["start"][i]), 5),
                [round(float(v), 4) for v in steps["moves"][i]],
                [round(float(v), 4) for v in steps["topics"][i]]]
            old = before.get(r["game_id"]) or frozen.get(r["game_id"])
            if old and started(r):
                g = old                 # frozen at tip-off, never rewritten
            elif r["played"] or started(r) or str(r["tipoff"]) in (
                    upcoming.get(r["home"]), upcoming.get(r["away"])):
                # A started game with no frozen numbers (its score has not
                # reached the cache yet, or it was never a next game) is
                # worked out now rather than dropped: a missing game on
                # the Game page is worse than a late number.
                sv = shap_vals[i]
                top = sorted(np.argsort(-np.abs(sv))[:12], key=lambda j: -sv[j])
                g = {"id": r["game_id"], "d": r["date"], "h": r["home"],
                     "a": r["away"], "p": round(float(prob[i]), 3),
                     "r": int(r["report"]),
                     "x": [[int(j), None if math.isnan(X[i, j])
                            else round(float(X[i, j]), 3),
                            round(float(sv[j]), 4)] for j in top]}
            else:
                continue                # not the next game for either team
            games.append(g)
            if not started(r):
                coming.append(g)
            if season == CURRENT and r["home_win"] is not None:
                shown.append((g["p"], r["home_win"], X[i, names.index("elo_home")]
                              > X[i, names.index("elo_away")]))
        with open(path, "w") as fh:
            json.dump({"season": season, "version": VERSION, "made": made,
                       "report": report_time,
                       "factors": [[DISPLAY_NAMES[n], MEANINGS[n],
                                    int(n in FLAGS)] for n in names],
                       "games": games}, fh, separators=(",", ":"))
        print(path, os.path.getsize(path), len(games), flush=True)
        save_steps(season, made, steps["models"][season], entries, games,
                   {g["id"] for g in games} - {g["id"] for g in coming})
        if season == CURRENT:
            save_players(made, coming, records, values, steps)

    # This season counts what the app really showed before each game.
    n = max(1, len(shown))
    card["this_season"] = {
        "label": season_name(CURRENT), "games": len(shown),
        "right": round(sum((p >= .5) == bool(w) for p, w, _ in shown) / n, 3),
        "stronger": round(sum(s == bool(w) for _, w, s in shown) / n, 3),
        "home": round(sum(w for _, w, _ in shown) / n, 3)}
    with open(os.path.join(FEED, "model-card.json"), "w") as fh:
        json.dump({"made": made, **card}, fh, indent=1)


def main():
    data = download()
    records, values = build_records(data)
    names, X, prob, shap_vals, steps, card = train_and_test(records)
    app_feed(records, values, names, X, prob, shap_vals, steps, card,
             data[f"out{CURRENT}"]["report_time"])


if __name__ == "__main__":
    main()
