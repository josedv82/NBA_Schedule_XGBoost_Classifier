#!/usr/bin/env python3
"""Generate XGBoost home-win predictions dataset for the website.

Reimplementation (not repo code) of the described full model:
  features   SCHEDULE + FORM + INTERACTIONS + INJURY
  Elo        K=10, home-court +40 in the expectation, pregame ratings,
             carried across seasons without regression
  XGBoost    max_depth=2, learning_rate=0.03, n_estimators=500
  Train      seasons 2018-19 .. 2024-25 (start years 2018..2024)
  Test       2025-26 (start year 2025); also predict 2026-27 played+upcoming
             with the same fitted model (no refit on the test season)

Data: airball_api https://airball-api.onrender.com
  GET /v1/schedule?season=<start year>          one row per team-game
  GET /v1/players/game-logs?season=<start year> minutes baselines for injuries
  GET /nba_injuries?start_date=&end_date=       injury spells (FirstSeen..LastSeen)

Requires: xgboost, scikit-learn, shap, numpy
  (in this workspace: PYTHONPATH=$HOME/.local/lib/python3.12/site-packages)

Injury feature: for each team-game, sum of baseline minutes-per-game over
players with an "Out" spell covering the game date. Baseline = player's mean
minutes in prior appearances that season, else previous season's mean, else
unknown (skipped). Unplayed games today and tomorrow use the newest injury
report (players listed Out only, the same rule as the main app); for later
unplayed games injury status is not yet known, so the injury features are
set to the train-set median for both teams (advantage 0): NaN would be worse
here, because training rows never have NaN injury values, so XGBoost's
learned default direction for NaN is arbitrary and distorts upcoming-game
probabilities.

App feed: docs/app/win-chance-<season>.json for the held-out and current
seasons (played games plus each team's next game only, frozen at tip-off)
and docs/app/model-card.json, for the main app. --fresh downloads the
current season again (past seasons stay cached); --app-only writes only
those three files. check_feed.py stops the scheduled update if the feed
looks wrong.

Form features (win pct, streak, last-10, point diff) use prior games in the
same season only. Upcoming games therefore carry form/Elo frozen at each
team's last played game.

Output: predictions.json next to this script (compact, <2MB).
Responses are cached under .cache/ next to this script (delete to refetch);
the cache survives restarts, which matters because uncached historical
seasons take ~2 minutes each server-side.
"""
import json
import math
import os
import sys
import time
import unicodedata
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
import shap

from feature_names import DISPLAY_NAMES, MEANINGS

BASE = "https://airball-api.onrender.com"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictions.json")
SEASONS = list(range(2018, 2027))          # 2018-19 .. 2026-27
TEST_SEASON = 2025
PREDICT_SEASONS = tuple(range(2018,2027))
ELO_K, ELO_HOME, ELO_START = 10.0, 40.0, 1500.0

# ---- feed for the main app (docs/app/, served at /app/) -------------------
APP_SEASONS = (2025, 2026)      # held-out season and current season only
CURRENT = max(SEASONS)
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

NICKNAME_TO_TRI = {
    "76ers": "PHI", "Blazers": "POR", "Bucks": "MIL", "Bulls": "CHI",
    "Cavaliers": "CLE", "Celtics": "BOS", "Clippers": "LAC", "Grizzlies": "MEM",
    "Hawks": "ATL", "Heat": "MIA", "Hornets": "CHA", "Jazz": "UTA",
    "Kings": "SAC", "Knicks": "NYK", "Lakers": "LAL", "Magic": "ORL",
    "Mavericks": "DAL", "Nets": "BKN", "Nuggets": "DEN", "Pacers": "IND",
    "Pelicans": "NOP", "Pistons": "DET", "Raptors": "TOR", "Rockets": "HOU",
    "Spurs": "SAS", "Suns": "PHX", "Thunder": "OKC", "Timberwolves": "MIN",
    "Warriors": "GSW", "Wizards": "WAS",
}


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


def norm_name(name):
    name = unicodedata.normalize("NFKD", name or "")
    name = "".join(c for c in name if not unicodedata.combining(c))
    return " ".join(name.lower().replace(".", "").replace("'", "").split())


def app_feed(records, prob, X, shap_vals, base, names, model_card):
    """Write docs/app/win-chance-<season>.json and model-card.json.

    Holds played games and each team's next game, nothing later.
    factors  [plain name, meaning, 1 if yes/no]
    p        home team's win chance
    r        1 when the injury report was used
    x        the 12 largest SHAP values, highest first:
             [factor number, value, SHAP in log-odds]
    """
    missing = [n for n in names if n not in OUT_FEATS | STRENGTH | SCHEDULE
               or n not in DISPLAY_NAMES or n not in MEANINGS]
    if missing:
        raise SystemExit(f"features without a group or a name: {missing}")
    if len(shap_vals) != len(records) or len(prob) != len(records):
        raise SystemExit("SHAP rows do not line up with the games")
    # SHAP must add back up to the prediction, or the arrows are wrong.
    back = 1 / (1 + np.exp(-(base + shap_vals.sum(axis=1))))
    if np.abs(back - prob).max() > 0.001:
        raise SystemExit("SHAP values do not add up to the predictions")

    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "docs", "app")
    os.makedirs(folder, exist_ok=True)
    made = NOW.strftime("%Y-%m-%dT%H:%M:%SZ")

    def started(r):
        return str(r["tipoff"])[:16] <= made[:16]
    upcoming = {}                       # team -> tip-off of its next game
    for r in records:
        if r["season"] == CURRENT and not r["played"] and not started(r):
            for t in (r["home"], r["away"]):
                upcoming[t] = min(upcoming.get(t, "9"), str(r["tipoff"]))

    shown = {}
    for season in APP_SEASONS:
        path = os.path.join(folder, f"win-chance-{season}.json")
        before = {}
        if os.path.exists(path):
            with open(path) as fh:
                before = {g["id"]: g for g in json.load(fh)["games"]}
        games = []
        for i, r in enumerate(records):
            if r["season"] != season:
                continue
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
            if r["home_win"] is not None:
                shown.setdefault(season, []).append((g["p"], r["home_win"]))
        with open(path, "w") as fh:
            json.dump({"season": season, "made": made,
                       "factors": [[DISPLAY_NAMES[n], MEANINGS[n],
                                    int(n in FLAGS)] for n in names],
                       "games": games}, fh, separators=(",", ":"))
        print(path, os.path.getsize(path), len(games), flush=True)

    def score(season):
        t = shown.get(season, [])
        n = max(1, len(t))
        return {"label": f"{season}-{str(season + 1)[-2:]}", "games": len(t),
                "right": round(sum((p >= 0.5) == bool(w) for p, w in t) / n, 3),
                "home": round(sum(w for _, w in t) / n, 3)}
    bins = []
    for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01)):
        t = [(p, w) for p, w in shown.get(TEST_SEASON, []) if lo <= p < hi]
        if t:
            bins.append({"said": round(sum(p for p, _ in t) / len(t), 3),
                         "was": round(sum(w for _, w in t) / len(t), 3),
                         "games": len(t)})
    with open(os.path.join(folder, "model-card.json"), "w") as fh:
        json.dump({"made": made, "train": "2018-19 to 2024-25",
                   "last_season": score(TEST_SEASON),
                   "this_season": score(CURRENT),
                   "calibration": bins, "versions": model_card}, fh, indent=1)


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan


def flag(v):
    return 1.0 if v is True else (0.0 if v is False else math.nan)


def main():
    # ---- fetch -------------------------------------------------------------
    jobs = {}
    for s in SEASONS:
        jobs[f"sched{s}"] = (f"/v1/schedule?season={s}", f"sched_{s}.json")
        jobs[f"logs{s}"] = (f"/v1/players/game-logs?season={s}", f"logs_{s}.json")
        jobs[f"inj{s}"] = (
            f"/nba_injuries?start_date={s}-10-01&end_date={s + 1}-06-30",
            f"inj_{s}.json",
        )
    data = {}
    # 2 workers: the free Render instance drops/502s under heavier concurrency
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {k: pool.submit(fetch, p, c) for k, (p, c) in jobs.items()}
        for k, fut in futs.items():
            data[k] = fut.result()
            print(f"got {k}", flush=True)

    # ---- player minutes baselines -----------------------------------------
    # prior_mpg[(season, norm_name, date)] is too granular; instead keep, per
    # (season, name), sorted (date, cumulative prior mean) plus season mean.
    season_mean_mpg = {}      # (season, name) -> mean minutes that season
    appearances = defaultdict(list)  # (season, name) -> [(date, minutes)]
    for s in SEASONS:
        logs = data[f"logs{s}"]["data"]["logs"]
        per_player = defaultdict(list)
        for row in logs:
            if row.get("minutes") is None:
                continue
            per_player[norm_name(row["player_name"])].append(
                (row["date"], float(row["minutes"])))
        for name, apps in per_player.items():
            apps.sort()
            appearances[(s, name)] = apps
            season_mean_mpg[(s, name)] = float(np.mean([m for _, m in apps]))

    def baseline_mpg(season, name, game_date):
        apps = appearances.get((season, name), [])
        prior = [m for d, m in apps if d < game_date]
        if prior:
            return float(np.mean(prior))
        prev = season_mean_mpg.get((season - 1, name))
        return prev  # may be None

    # ---- injury spells: Out only, per team --------------------------------
    spells = defaultdict(list)  # tri -> [(first, last, norm_name, season)]
    for s in SEASONS:
        for row in data[f"inj{s}"]:
            if row.get("Status") != "Out":
                continue
            tri = NICKNAME_TO_TRI.get(row.get("Team") or "")
            if not tri or not row.get("FirstSeen") or not row.get("LastSeen"):
                continue
            spells[tri].append((row["FirstSeen"], row["LastSeen"],
                                norm_name(row.get("Player")), s))

    # Newest listing per team, any status, this season only.
    newest = {}
    for row in data[f"inj{CURRENT}"]:
        tri = NICKNAME_TO_TRI.get(row.get("Team") or "")
        if tri and row.get("LastSeen"):
            newest[tri] = max(newest.get(tri, ""), row["LastSeen"])
    # Two days, as in out_now and the main app: the day after a day without
    # games (25 December, for example) the newest report is two days old.
    report_ok = bool(newest) and \
        max(newest.values()) >= (TODAY - timedelta(days=2)).isoformat()

    def out_now(tri):
        """Out on the team's newest report: the same rule as the main app
        (splitAvailability). Older than two days means nobody is listed."""
        last_report = newest.get(tri, "")
        if last_report < (TODAY - timedelta(days=2)).isoformat():
            return set()
        return {name for _, last, name, s in spells.get(tri, [])
                if s == CURRENT and last >= last_report}

    def out_mpg(tri, season, game_date, now=False):
        players = out_now(tri) if now else {
            name for first, last, name, s in spells.get(tri, [])
            if s == season and first <= game_date <= last}
        total, counted = 0.0, 0
        for name in players:
            mpg = baseline_mpg(season, name, game_date)
            if mpg is not None:
                total += mpg
                counted += 1
        return total, len(players), counted

    # ---- pair team-game rows into games ------------------------------------
    games = []
    for s in SEASONS:
        rows = data[f"sched{s}"]["data"]["games"]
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
            if not {home["team"], away["team"]} <= set(NICKNAME_TO_TRI.values()):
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

    # ---- sequential form / Elo / features ----------------------------------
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

        # Today's and tomorrow's games use the injury report.
        near = (not played and s == CURRENT and report_ok
                and g["date"] <= (TODAY + timedelta(days=1)).isoformat())
        known = played or near
        if played:
            h_out, h_out_n, _ = out_mpg(home, s, g["date"])
            a_out, a_out_n, _ = out_mpg(away, s, g["date"])
        elif near:
            h_out, h_out_n, _ = out_mpg(home, s, g["date"], now=True)
            a_out, a_out_n, _ = out_mpg(away, s, g["date"], now=True)
        else:
            h_out = a_out = math.nan
            h_out_n = a_out_n = math.nan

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
            # INJURY (baseline mpg of players listed Out)
            "out_mpg_home": h_out,
            "out_mpg_away": a_out,
            "injury_advantage_mpg": injury_adv,
            "out_count_diff": (a_out_n - h_out_n) if known else math.nan,
            # INTERACTIONS
            "elo_diff_x_rest_adv": elo_diff / 100.0 * rest_adv,
            "win_pct_diff_x_rest_adv": wp_diff * rest_adv,
            "elo_diff_x_injury_adv": elo_diff / 100.0 * injury_adv / 10.0,
            "rest_adv_x_travel_adv": rest_adv * travel_adv,
            "win_pct_diff_x_streak_diff": wp_diff * (h_streak - a_streak),
        }
        records.append({
            "date": g["date"], "season": s, "home": home, "away": away,
            "game_id": str(g["game_id"]), "tipoff": g["tipoff"], "report": known,
            "played": played, "home_score": hs, "away_score": as_,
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

    # Unplayed games: impute median injury load for both teams (see docstring)
    train_out = [r["feats"][k] for r in records
                 if r["played"] and r["season"] < TEST_SEASON
                 for k in ("out_mpg_home", "out_mpg_away")]
    median_out = float(np.median(train_out))
    print(f"median out_mpg (train): {median_out:.1f}", flush=True)
    for r in records:
        if not r["report"]:
            r["feats"]["out_mpg_home"] = median_out
            r["feats"]["out_mpg_away"] = median_out
            r["feats"]["injury_advantage_mpg"] = 0.0
            r["feats"]["out_count_diff"] = 0.0
            r["feats"]["elo_diff_x_injury_adv"] = 0.0

    feature_names = list(records[0]["feats"].keys())
    X = np.array([[r["feats"][f] for f in feature_names] for r in records],
                 dtype=float)
    y = np.array([r["home_win"] if r["home_win"] is not None else -1
                  for r in records])
    season_arr = np.array([r["season"] for r in records])
    played_arr = np.array([r["played"] for r in records])

    train_mask = played_arr & (season_arr < TEST_SEASON)
    test_mask = played_arr & (season_arr == TEST_SEASON)
    print(f"train n={train_mask.sum()}  test n={test_mask.sum()}", flush=True)

    model = XGBClassifier(max_depth=2, learning_rate=0.03, n_estimators=500,
                          eval_metric="logloss", tree_method="hist",
                          random_state=42)
    model.fit(X[train_mask], y[train_mask])

    pred_all = model.predict_proba(X)[:, 1]
    metrics = {
        "test_season": "2025-26",
        "test_n": int(test_mask.sum()),
        "train_n": int(train_mask.sum()),
        "log_loss": round(float(log_loss(y[test_mask], pred_all[test_mask])), 4),
        "auc": round(float(roc_auc_score(y[test_mask], pred_all[test_mask])), 4),
        "brier": round(float(brier_score_loss(y[test_mask], pred_all[test_mask])), 4),
        "accuracy": round(float(np.mean(
            (pred_all[test_mask] >= 0.5) == y[test_mask])), 4),
        "home_win_rate_test": round(float(np.mean(y[test_mask])), 4),
    }
    print("metrics:", metrics, flush=True)

    # ---- the same model with fewer inputs, for the app's Model page --------
    versions = []
    for label, keep in (("Schedule only", SCHEDULE - {"elo_diff_x_rest_adv",
                                                     "win_pct_diff_x_rest_adv"}),
                        ("Team strength only", STRENGTH),
                        ("Strength and schedule", STRENGTH | SCHEDULE),
                        ("Everything, with who is out",
                         STRENGTH | SCHEDULE | OUT_FEATS)):
        cols = [i for i, n in enumerate(feature_names) if n in keep]
        part = XGBClassifier(max_depth=2, learning_rate=0.03, n_estimators=500,
                             eval_metric="logloss", tree_method="hist",
                             random_state=42)
        part.fit(X[train_mask][:, cols], y[train_mask])
        versions.append({"name": label, "auc": round(float(roc_auc_score(
            y[test_mask],
            part.predict_proba(X[test_mask][:, cols])[:, 1])), 3)})

    # ---- SHAP for predicted seasons ----------------------------------------
    pred_idx = [i for i, r in enumerate(records) if r["season"] in PREDICT_SEASONS]
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X[pred_idx])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[-1]
    shap_vals = np.asarray(shap_vals)
    print(f"shap shape {shap_vals.shape}", flush=True)
    app_feed(records, pred_all, X, shap_vals,
             float(np.ravel(explainer.expected_value)[-1]),
             feature_names, versions)
    if "--app-only" in sys.argv:
        return

    out_games = []
    for row_pos, i in enumerate(pred_idx):
        r = records[i]
        sv = shap_vals[row_pos]
        # Largest contributions either way, then sorted signed
        # (strongest push to a home win first) for display. Selecting
        # by signed value alone drops every negative contribution.
        top = np.argsort(-np.abs(sv))[:12]
        top = top[np.argsort(-sv[top])]
        shap_top = [{
            "f": feature_names[j],
            "v": (None if math.isnan(X[i, j]) else round(float(X[i, j]), 3)),
            "s": round(float(sv[j]), 4),
        } for j in top]
        out_games.append({
            "date": r["date"],
            "season": f"{r['season']}-{str(r['season'] + 1)[-2:]}",
            "split": ("current" if r["season"]==2026 and r["played"] else "upcoming" if r["season"]==2026 else "test" if r["season"]==2025 else "validation" if r["season"]==2024 else "train"),
            "home": r["home"],
            "away": r["away"],
            "pred_home": round(float(pred_all[i]), 4),
            "actual": ({"home_score": r["home_score"],
                        "away_score": r["away_score"],
                        "home_win": bool(r["home_win"])}
                       if r["played"] else None),
            "shap": shap_top,
        })

    payload = {
        "meta": {
            "generated": date.today().isoformat(),
            "model": "XGBoost max_depth=2 learning_rate=0.03 n_estimators=500; "
                     "features SCHEDULE+FORM+INTERACTIONS+INJURY; "
                     "Elo K=10 home+40 pregame, carried across seasons",
            "train_seasons": "2018-19..2024-25",
            "test_season": "2025-26",
            "predict_seasons": [f"{s}-{str(s+1)[-2:]}" for s in PREDICT_SEASONS],
            "split_note": "Trained on 2018-19 to 2024-25 (2024-25 was the validation season for model choices and is included in the final fit). 2025-26 is held out: the model never saw it in training. 2026-27 is current/upcoming. Earlier seasons shown are in-sample training predictions, not held-out evidence.",
            "note": "2026-27 predicted with the model fitted on <2025-26 (no refit). "
                    "Injury features for unplayed games are set to the train median "
                    "for both teams (advantage 0; status not yet known); "
                    "form/Elo for upcoming games frozen at last played game. "
                    "SHAP values are log-odds contributions, top 12 by magnitude, "
                    "sorted signed for display.",
            "metrics": metrics,
            "features": feature_names,
            "games": len(out_games),
        },
        "games": out_games,
    }
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
    os.makedirs(outdir, exist_ok=True)
    files=[]
    for s in PREDICT_SEASONS:
        label=f"{s}-{str(s+1)[-2:]}"
        gs=[g for g in out_games if g["season"]==label]
        fn=f"predictions-{s}.json"; files.append(fn)
        with open(os.path.join(outdir,fn),"w") as fh:
            json.dump({"season":label,"games":gs},fh,separators=(",",":"))
        print(fn, os.path.getsize(os.path.join(outdir,fn)), len(gs), flush=True)
    payload["meta"]["files"]=files
    payload["games"]=[]
    with open(os.path.join(outdir,"predictions.json"),"w") as fh:
        json.dump(payload,fh,separators=(",",":"))
    size = os.path.getsize(os.path.join(outdir,"predictions.json"))
    by_season = defaultdict(lambda: [0, 0])
    for g in out_games:
        by_season[g["season"]][0] += 1
        by_season[g["season"]][1] += int(g["actual"] is not None)
    print(f"wrote {OUT}: {size} bytes, {len(out_games)} games {dict(by_season)}",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
