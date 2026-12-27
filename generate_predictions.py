#!/usr/bin/env python3
"""Win chance for every NBA game, for the main app.

Model
  inputs     schedule, team strength and form, who is out: 45 numbers
  Elo        K=10, home court +40 in the expectation, pregame ratings,
             carried across seasons without regression
  XGBoost    max_depth=2, learning_rate=0.03, 250 trees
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
  steps-<season>.json        the model's trees and each game's inputs, for the
                             Step by step chart on the app's Game page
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
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier
import shap

from feature_names import DISPLAY_NAMES, MEANINGS

BASE = "https://airball-api.onrender.com"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
FEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "app")
SEASONS = list(range(2018, 2027))          # 2018-19 .. 2026-27
FIRST_TESTED = 2020     # the first season with two seasons before it
MODEL = dict(max_depth=2, learning_rate=0.03, n_estimators=250,
             eval_metric="logloss", tree_method="hist", random_state=42)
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

    def of(self, season, team, day):
        """(minutes a game missing, players out, whether the team has filed)"""
        filed = (team, day) in self.lists
        out = self.lists.get((team, day))
        if not filed:                        # the list of the last game before it
            earlier = [d for d in self.dates[season, team] if d < day]
            out = self.lists[team, earlier[-1]] if earlier else []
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
        elo_diff = elo_h + ELO_HOME - elo_a
        h_out, h_out_n, h_filed = out.of(s, home, g["date"])
        a_out, a_out_n, a_filed = out.of(s, away, g["date"])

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
        }
        records.append({
            "date": g["date"], "season": s, "home": home, "away": away,
            "game_id": str(g["game_id"]), "tipoff": g["tipoff"],
            "report": h_filed and a_filed, "played": played,
            "home_win": (1 if hs > as_ else 0) if played else None,
            "feats": feats,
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

    return records


def season_model(season, X, y):
    """The model of one season. It is trained once, on the seasons before it
    (X, y), and saved. After that the saved one is used. To train it again,
    for example after changing MODEL or the inputs, delete the files; a file
    with another number of trees or inputs is replaced by itself."""
    path = os.path.join(FEED, f"model-{season}.json")
    if os.path.exists(path):
        model = XGBClassifier()
        model.load_model(path)
        booster = model.get_booster()
        if (booster.num_boosted_rounds(), booster.num_features()) == (
                MODEL["n_estimators"], X.shape[1]):
            return model
    print(f"training the model of {season_name(season)}", flush=True)
    model = XGBClassifier(**MODEL).fit(X, y)
    os.makedirs(FEED, exist_ok=True)
    model.save_model(path)
    return model


def read_trees(model):
    """The model as plain lists, so that the app can walk through it.

    start   log-odds before the first tree, the same for every game
    trees   one per step. A question is [input number, threshold,
            1 if a missing value goes to the first side, first side, second
            side]. The first side is for a value below the threshold. A side
            is another question or a number: what is added to the log-odds.
    """
    learner = json.loads(model.get_booster().save_raw("json"))["learner"]
    base = float(learner["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        def side(i):
            if t["left_children"][i] < 0:
                return round(t["split_conditions"][i], 5)
            return [t["split_indices"][i], round(t["split_conditions"][i], 5),
                    int(t["default_left"][i]),
                    side(t["left_children"][i]), side(t["right_children"][i])]
        trees.append(side(0))
    return {"start": round(math.log(base / (1 - base)), 5), "trees": trees}


def last_step(model, values):
    """Where the steps end for one game, worked out as the app does it."""
    total = model["start"]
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
    values and trees of the seasons the app shows, and the track record."""
    names = list(records[0]["feats"])
    missing = [n for n in names if n not in OUT_FEATS | STRENGTH | SCHEDULE
               or n not in DISPLAY_NAMES or n not in MEANINGS]
    if missing:
        raise SystemExit(f"features without a group or a name: {missing}")
    X = np.array([[r["feats"][f] for f in names] for r in records], dtype=float)
    y = np.array([-1 if r["home_win"] is None else r["home_win"] for r in records])
    season = np.array([r["season"] for r in records])
    played = y >= 0
    groups = (("Schedule only", SCHEDULE - {"elo_diff_x_rest_adv",
                                            "win_pct_diff_x_rest_adv"}),
              ("Team strength only", STRENGTH),
              ("Strength and schedule", STRENGTH | SCHEDULE),
              ("Everything, with who is out", STRENGTH | SCHEDULE | OUT_FEATS))
    part = {label: np.full(len(y), np.nan) for label, _ in groups}
    shap_vals = np.full(X.shape, np.nan)
    steps = {}
    for s in range(FIRST_TESTED, CURRENT + 1):
        train, test = played & (season < s), season == s
        for label, keep in groups:
            cols = [i for i, n in enumerate(names) if n in keep]
            if len(cols) == len(names):      # the one that everything shows
                model = season_model(s, X[train], y[train])
            else:
                model = XGBClassifier(**MODEL).fit(X[train][:, cols], y[train])
            part[label][test] = model.predict_proba(X[test][:, cols])[:, 1]
        if s in APP_SEASONS:             # the last one fitted has every input
            explain = shap.TreeExplainer(model)
            values = np.asarray(explain.shap_values(X[test]))
            # SHAP must add back up to the prediction, or the arrows are wrong.
            base = float(np.ravel(explain.expected_value)[-1])
            back = 1 / (1 + np.exp(-(base + values.sum(axis=1))))
            if np.abs(back - part[groups[-1][0]][test]).max() > 0.001:
                raise SystemExit("SHAP values do not add up to the predictions")
            shap_vals[test] = values
            steps[s] = read_trees(model)
    prob = part[groups[-1][0]]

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
                     for label, _ in groups]}


def season_name(s):
    return f"{s}-{str(s + 1)[-2:]}"


def save_steps(season, made, model, inputs, games):
    """steps-<season>.json
    models   [{start, trees}], see read_trees. Normally one. If the model is
             ever trained differently, the older one stays for as long as a
             frozen game needs it.
    games    game id -> [which model, the 45 inputs], in the order of
             "factors" in win-chance-<season>.json, null when not known yet

    inputs holds this run's numbers. A game that has started keeps the numbers
    it had at tip-off, like its win chance. A game whose steps do not end at
    its win chance is left out, and the app shows only the arrows for it.
    """
    path = os.path.join(FEED, f"steps-{season}.json")
    last = {"models": [], "games": {}}
    if os.path.exists(path):
        with open(path) as fh:
            last = json.load(fh)
    models, kept = [], {}
    for g in games:
        tries = [(model, inputs[g["id"]])]
        if g["id"] in last["games"]:
            which, values = last["games"][g["id"]]
            tries.insert(0, (last["models"][which], values))
        for m, values in tries:
            if abs(last_step(m, values) - g["p"]) < 0.002:
                if m not in models:
                    models.append(m)
                kept[g["id"]] = [models.index(m), values]
                break
    with open(path, "w") as fh:
        json.dump({"season": season, "made": made, "models": models,
                   "games": kept}, fh, separators=(",", ":"))
    print(path, os.path.getsize(path), f"steps for {len(kept)} of "
          f"{len(games)} games, {len(models)} model(s)", flush=True)


def app_feed(records, names, X, prob, shap_vals, steps, card, report_time):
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
        before = {}
        if os.path.exists(path):
            with open(path) as fh:
                last = json.load(fh)
            # A file without "report" was made with the old injury lists:
            # its played games are worked out once more, by a model that
            # has only seen the seasons before.
            if "report" in last:
                before = {g["id"]: g for g in last["games"]}
        # A finished season does not change, so its files are written once.
        if season < CURRENT and before and os.path.exists(
                os.path.join(FEED, f"steps-{season}.json")) and all(
                r["game_id"] in before for r in records if r["season"] == season):
            continue
        games, inputs = [], {}
        for i, r in enumerate(records):
            if r["season"] != season:
                continue
            inputs[r["game_id"]] = [None if math.isnan(v) else round(float(v), 5)
                                    for v in X[i].astype(np.float32)]
            old = before.get(r["game_id"])
            if old and started(r):
                g = old                 # frozen at tip-off, never rewritten
            elif r["played"] or (not started(r) and str(r["tipoff"]) in
                                 (upcoming[r["home"]], upcoming[r["away"]])):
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
            if season == CURRENT and r["home_win"] is not None:
                shown.append((g["p"], r["home_win"], X[i, names.index("elo_home")]
                              > X[i, names.index("elo_away")]))
        with open(path, "w") as fh:
            json.dump({"season": season, "made": made, "report": report_time,
                       "factors": [[DISPLAY_NAMES[n], MEANINGS[n],
                                    int(n in FLAGS)] for n in names],
                       "games": games}, fh, separators=(",", ":"))
        print(path, os.path.getsize(path), len(games), flush=True)
        save_steps(season, made, steps[season], inputs, games)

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
    records = build_records(data)
    names, X, prob, shap_vals, steps, card = train_and_test(records)
    app_feed(records, names, X, prob, shap_vals, steps, card,
             data[f"out{CURRENT}"]["report_time"])


if __name__ == "__main__":
    main()
