"""The 45 inputs of the published win-chance model, one row per game.

Same rules as generate_predictions.py in this repo, read from the airball API's
season files. Everything is taken from games before the one being predicted.
"""
import math
from collections import defaultdict
import numpy as np
import pandas as pd

ELO_K, ELO_HOME, ELO_START = 10.0, 40.0, 1500.0

AVAILABILITY = ["out_mpg_home", "out_mpg_away", "injury_advantage_mpg",
                "out_count_diff", "elo_diff_x_injury_adv"]
STRENGTH = ["win_pct_before_home", "win_pct_before_away", "win_pct_diff",
            "streak_home", "streak_away", "streak_diff", "last10_win_pct_diff",
            "margin_per_game_diff", "elo_home", "elo_away", "elo_diff_home_adj",
            "win_pct_diff_x_streak_diff"]
SCHEDULE = ["rest_advantage_days", "rest_days_home", "rest_days_away",
            "back_to_back_home", "back_to_back_away", "travel_1000km_home",
            "travel_1000km_away", "travel_advantage_1000km", "tz_change_home",
            "tz_change_away", "tz_advantage_hours", "games_prev7_diff",
            "games_prev14_diff", "b2b_prev14_diff", "cum_travel_7d_diff_1000km",
            "cum_travel_14d_diff_1000km", "three_in_four_home", "three_in_four_away",
            "four_in_six_home", "four_in_six_away", "venue_elevation_1000m",
            "elevation_change_home_1000m", "elevation_change_away_1000m",
            "high_altitude_venue", "neutral_site", "rest_adv_x_travel_adv"]
SCHEDULE_X_STRENGTH = ["elo_diff_x_rest_adv", "win_pct_diff_x_rest_adv"]
# Column order matters a little to XGBoost, so it is the model's own.
ORDER = SCHEDULE[:25] + STRENGTH[:11] + AVAILABILITY[:4] + SCHEDULE_X_STRENGTH \
    + ["elo_diff_x_injury_adv", "rest_adv_x_travel_adv", "win_pct_diff_x_streak_diff"]

TEAMS = set("ATL BKN BOS CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL "
            "PHI PHX POR SAC SAS TOR UTA WAS".split())


def out_lists(cache, season, g_league=False):
    """Who was out for each game, from the last official report before it:
    {(team, date): {player: reason}}.

    Players with the G League team are not injured, so they are left out unless
    asked for. A team that sent no list for a game is not in the result (13
    cases since December 2018). The files come from airball: nba_injury_report(season = 2025)."""
    r = pd.read_csv(f"{cache}/injury_report_{season}.csv", low_memory=False)
    lists = {key: {} for key in zip(r.Team[r.Filed], r.Date[r.Filed])}
    for x in r[r.Filed & r.Status.eq("Out") & (g_league | r.Type.ne("g_league"))].itertuples():
        player = x.Player if math.isnan(x.PlayerID) else int(x.PlayerID)
        lists[x.Team, x.Date][player] = x.Reason
    return lists


def build(cache, seasons, last_day):
    """cache: folder with features_, player_logs_ and injury_report_<season>.csv."""
    # Usual minutes: this season's games so far, otherwise last season's average.
    played, season_mean = {}, {}
    for s in seasons:
        logs = pd.read_csv(f"{cache}/player_logs_{s}.csv").dropna(subset=["minutes"])
        for pid, g in logs.groupby("player_id"):
            played[s, pid] = (g.game_date.to_numpy(str), g.minutes.to_numpy(float))
            season_mean[s, pid] = float(g.minutes.mean())

    def usual_minutes(s, pid, day):
        if (s, pid) in played:
            dates, minutes = played[s, pid]
            before = minutes[dates < day]
            if len(before):
                return float(before.mean())
        return season_mean.get((s - 1, pid))

    listed_out = {s: out_lists(cache, s) for s in seasons}
    filed = {s: defaultdict(list) for s in seasons}
    for s in seasons:
        for team, day in sorted(listed_out[s]):
            filed[s][team].append(day)

    def minutes_out(s, team, day):
        """Usual minutes of the players on the list for this game, and how many they are.
        Without a list for this game, the team's previous one counts."""
        known = [d for d in filed[s][team] if d <= day]
        if not known:
            return 0.0, 0
        out = listed_out[s][team, known[-1]]
        usual = [usual_minutes(s, player, day) for player in out]
        return sum(m for m in usual if m is not None), len(out)

    pairs = []
    for s in seasons:
        d = pd.read_csv(f"{cache}/features_{s}.csv", low_memory=False)
        d = d[d.score_for.notna() & (d.Date <= last_day)]
        for _, two in d.groupby("game_id_espn", sort=False):
            rows = two.to_dict("records")
            home = next((r for r in rows if r["Location"] == "Home"), None)
            if len(rows) != 2 or home is None:
                continue
            away = rows[1] if rows[0] is home else rows[0]
            if {home["team_tricode"], away["team_tricode"]} <= TEAMS:
                pairs.append((str(home["tipoff_utc"]), home["Date"], s, home, away))
    pairs.sort(key=lambda p: (p[0], p[1]))

    elo = defaultdict(lambda: ELO_START)
    form = defaultdict(lambda: {"won": [], "margin": 0.0, "streak": 0})

    def state(s, team):
        f = form[s, team]
        n = len(f["won"])
        if not n:
            return math.nan, 0.0, math.nan, math.nan
        return sum(f["won"]) / n, float(f["streak"]), float(np.mean(f["won"][-10:])), f["margin"] / n

    def km(r, k):
        return float(r[k]) / 1000.0

    out = []
    for _, day, s, h, a in pairs:
        ht, at = h["team_tricode"], a["team_tricode"]
        hw, hs, hl, hm = state(s, ht)
        aw, as_, al, am = state(s, at)
        ed = elo[ht] + ELO_HOME - elo[at]
        ho, hn = minutes_out(s, ht, day)
        ao, an = minutes_out(s, at, day)
        rest, trip = float(h["rest_advantage_days"]), km(h, "travel_advantage_km")
        x = {
            "rest_advantage_days": rest, "rest_days_home": h["Rest"], "rest_days_away": a["Rest"],
            "back_to_back_home": h["is_back_to_back"], "back_to_back_away": a["is_back_to_back"],
            "travel_1000km_home": km(h, "Distance_direct_km"), "travel_1000km_away": km(a, "Distance_direct_km"),
            "travel_advantage_1000km": trip,
            "tz_change_home": h["Shift (hrs)"], "tz_change_away": a["Shift (hrs)"],
            "tz_advantage_hours": h["tz_advantage_hours"],
            "games_prev7_diff": h["games_in_prev_7d_incl"] - a["games_in_prev_7d_incl"],
            "games_prev14_diff": h["games_in_prev_14d_incl"] - a["games_in_prev_14d_incl"],
            "b2b_prev14_diff": h["back_to_backs_in_prev_14d"] - a["back_to_backs_in_prev_14d"],
            "cum_travel_7d_diff_1000km": km(h, "cumulative_travel_km_7d") - km(a, "cumulative_travel_km_7d"),
            "cum_travel_14d_diff_1000km": km(h, "cumulative_travel_km_14d") - km(a, "cumulative_travel_km_14d"),
            "three_in_four_home": h["is_three_in_four"], "three_in_four_away": a["is_three_in_four"],
            "four_in_six_home": h["is_four_in_six"], "four_in_six_away": a["is_four_in_six"],
            "venue_elevation_1000m": km(h, "venue_elevation_m"),
            "elevation_change_home_1000m": km(h, "elevation_change_m"),
            "elevation_change_away_1000m": km(a, "elevation_change_m"),
            "high_altitude_venue": h["is_high_altitude_venue"], "neutral_site": h["is_neutral_site"],
            "win_pct_before_home": hw, "win_pct_before_away": aw, "win_pct_diff": hw - aw,
            "streak_home": hs, "streak_away": as_, "streak_diff": hs - as_,
            "last10_win_pct_diff": hl - al, "margin_per_game_diff": hm - am,
            "elo_home": elo[ht], "elo_away": elo[at], "elo_diff_home_adj": ed,
            "out_mpg_home": ho, "out_mpg_away": ao, "injury_advantage_mpg": ao - ho,
            "out_count_diff": an - hn,
            "elo_diff_x_rest_adv": ed / 100 * rest, "win_pct_diff_x_rest_adv": (hw - aw) * rest,
            "elo_diff_x_injury_adv": ed / 100 * (ao - ho) / 10,
            "rest_adv_x_travel_adv": rest * trip,
            "win_pct_diff_x_streak_diff": (hw - aw) * (hs - as_)}
        margin = h["score_for"] - h["score_against"]
        won = int(margin > 0)
        out.append({"season": s, "date": day, "home": ht, "away": at, "phase": h["season_phase"],
                    "margin": margin, "home_win": won,
                    **{k: (math.nan if v is None else float(v)) for k, v in x.items()}})
        # The result is only used after the row is written.
        for team, w, m in ((ht, won, margin), (at, 1 - won, -margin)):
            f = form[s, team]
            f["won"].append(w)
            f["margin"] += m
            up = f["streak"]
            f["streak"] = (up + 1 if up > 0 else 1) if w else (up - 1 if up < 0 else -1)
        step = ELO_K * (won - 1 / (1 + 10 ** (-ed / 400)))
        elo[ht] += step
        elo[at] -= step
    return pd.DataFrame(out)
