"""Every number in the paper, from data/games.csv.gz to results/results.json.

    python analysis.py            about a minute on two cores
"""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import DMatrix, XGBClassifier
from forecast_inputs import (AVAILABILITY, ORDER, SCHEDULE, SCHEDULE_X_STRENGTH, STRENGTH)

warnings.filterwarnings("ignore", category=RuntimeWarning)
TEST_SEASONS = range(2020, 2027)            # 2020-21 to 2026-27
REST = ["b2b34", "b2b", "t34", "rest2", "rest3", "rest4"]
TRIP = ["travelled", "east1", "east2", "east3", "west1", "west2", "west3"]


# ---------- the sample ----------
def rest_category(d, s):
    r = d["rest_days_" + s]
    return np.select(
        [(d["b2b_" + s] == 1) & (d["third_in_four_" + s] == 1), d["b2b_" + s] == 1,
         d["third_in_four_" + s] == 1, r <= 1, r == 2, r == 3],
        ["b2b34", "b2b", "t34", "rest1", "rest2", "rest3"], "rest4")


def effect_sample(d):
    """Season games, without neutral venues and the home team's first game."""
    d = d[d.game_no_h.notna()]
    count = {"games": len(d), "neutral": int(d.neutral.eq(True).sum()),
             "first_home_games": int((d.neutral.eq(False) & d.game_no_h.eq(1)).sum())}
    d = d[d.neutral.eq(False) & d.game_no_h.gt(1)].reset_index(drop=True)
    d["cat_h"], d["cat_a"] = rest_category(d, "h"), rest_category(d, "a")
    d["win"] = (d.margin > 0).astype(int)
    count.update(used=len(d), phases=d.phase.value_counts().to_dict())
    return d, count


def situations(d):
    """Home minus visitor, 1 if the team was in that situation."""
    x = {k: d.cat_h.eq(k) * 1.0 - d.cat_a.eq(k) for k in REST}
    x["travelled"] = d.travelled_h - d.travelled_a
    for z in (1, 2, 3):
        x[f"east{z}"] = d.zones_h.eq(z) * 1.0 - d.zones_a.eq(z)
        x[f"west{z}"] = d.zones_h.eq(-z) * 1.0 - d.zones_a.eq(-z)
    return pd.DataFrame(x)[REST + TRIP].astype(float)


# ---------- points: least squares with a strength per team and season ----------
def strengths(d):
    h = pd.get_dummies(d.season.astype(str) + d.home).astype(float)
    a = pd.get_dummies(d.season.astype(str) + d.away).astype(float)
    return h.sub(a, fill_value=0).fillna(0).to_numpy()


def points(x, d, y="margin", S=None):
    S = strengths(d) if S is None else S
    Z = np.hstack([x.to_numpy(float), np.ones((len(d), 1)), S])
    v = d[y].to_numpy(float)
    P = np.linalg.pinv(Z.T @ Z)
    b = P @ Z.T @ v
    r = v - Z @ b
    k, df = x.shape[1], len(v) - np.linalg.matrix_rank(Z)
    se = np.sqrt(np.diag(P)[:k] * (r @ r) / df)
    u = pd.factorize(d.date)[0]                       # the same, clustered by date
    G = u.max() + 1
    score = np.zeros((G, Z.shape[1]))
    np.add.at(score, u, Z * r[:, None])
    se_date = np.sqrt(np.diag(P @ (score.T @ score) @ P)[:k] * G / (G - 1))
    t = pd.DataFrame({"b": b[:k], "se": se, "se_date": se_date}, index=x.columns)
    t["lo"], t["hi"], t["t"] = t.b - 1.96 * se, t.b + 1.96 * se, t.b / se
    return {"table": t, "home": b[k], "rss": r @ r, "df": df,
            "sd": (r @ r / df) ** 0.5, "r2": 1 - r @ r / ((v - v.mean()) @ (v - v.mean()))}


def f_test(d, x, names):
    full, less = points(x, d), points(x.drop(columns=names), d)
    F = (less["rss"] - full["rss"]) / len(names) / (full["rss"] / full["df"])
    return {"F": F, "p": float(f_dist.sf(F, len(names), full["df"]))}


# ---------- forecasts ----------
def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def week_draws(dates, n, seed=1):
    """Resamples whole weeks. Returns the week of each game and the draws."""
    weeks, w = np.unique(pd.to_datetime(dates).dt.strftime("%G-%V"), return_inverse=True)
    return w, np.random.default_rng(seed).integers(0, len(weeks), (n, len(weeks)))


def gain(a, b, dates, keep=None):
    """Cut in log loss from forecast a to forecast b, with a 95% interval."""
    w, draw = week_draws(dates, 10000)
    keep = np.ones(len(a), bool) if keep is None else keep
    diff = np.bincount(w[keep], (a - b)[keep], draw.shape[1])
    n = np.bincount(w[keep], minlength=draw.shape[1])
    v = diff[draw].sum(1) / n[draw].sum(1)
    return {"gain": (a - b)[keep].mean(), "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5)}


def trees():
    return XGBClassifier(max_depth=2, learning_rate=0.03, n_estimators=500,
                         eval_metric="logloss", tree_method="hist", random_state=42)


def big_comparison(d):
    """XGBoost and logistic regression on every group of inputs, season by season."""
    groups = {"schedule": SCHEDULE, "strength": STRENGTH,
              "strength+schedule": STRENGTH + SCHEDULE + SCHEDULE_X_STRENGTH,
              "strength+availability": STRENGTH + AVAILABILITY,
              "all": STRENGTH + SCHEDULE + SCHEDULE_X_STRENGTH + AVAILABILITY}
    parts = []
    for t in TEST_SEASONS:
        tr, te = d[d.season < t], d[d.season == t]
        p = pd.DataFrame({"season": t, "date": te.date, "y": te.home_win,
                          "home rate|xgb": tr.home_win.mean()})
        p["home rate|logistic"] = p["home rate|xgb"]
        for g, want in groups.items():
            c = [k for k in ORDER if k in want]
            p[g + "|xgb"] = trees().fit(tr[c].to_numpy(), tr.home_win).predict_proba(te[c].to_numpy())[:, 1]
            mid = tr[c].median()
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
            m.fit(tr[c].fillna(mid), tr.home_win)
            p[g + "|logistic"] = m.predict_proba(te[c].fillna(mid))[:, 1]
        parts.append(p)
    q = pd.concat(parts, ignore_index=True)
    models = [c for c in q if "|" in c]
    ll = {m: log_loss(q.y, q[m]).to_numpy() for m in models}

    def score(s):
        return {m: {"log_loss": ll[m][s.index].mean(),
                    "auc": roc_auc_score(s.y, s[m]) if s[m].nunique() > 1 else 0.5,
                    "right": ((s[m] >= 0.5) == s.y).mean()} for m in models}

    out = {"games": len(q), "home_won": q.y.mean(), "pooled": score(q),
           "by_season": {str(t): score(q[q.season == t]) for t in TEST_SEASONS}}
    out["pooled"]["home rate|xgb"]["auc"] = out["pooled"]["home rate|logistic"]["auc"] = 0.5
    steps = [("strength", "strength+schedule"), ("strength", "strength+availability"),
             ("strength+availability", "all")]
    out["gains"] = {f"{a} -> {b}|{k}": gain(ll[f"{a}|{k}"], ll[f"{b}|{k}"], q.date)
                    for a, b in steps for k in ("xgb", "logistic")}
    # What the published model leans on, seasons it was not trained on.
    tr, te = d[d.season < 2025], d[d.season >= 2025]
    shap = trees().fit(tr[ORDER].to_numpy(), tr.home_win).get_booster().predict(
        DMatrix(te[ORDER].to_numpy()), pred_contribs=True)[:, :-1]
    push = {n: float(np.abs(shap[:, [ORDER.index(k) for k in c]].sum(1)).mean())
            for n, c in (("strength", STRENGTH), ("availability", AVAILABILITY),
                         ("schedule", SCHEDULE + SCHEDULE_X_STRENGTH))}
    out["shap_share"] = {k: v / sum(push.values()) for k, v in push.items()}
    return out


def one_question(e):
    """No schedule, all of it, or one flag: which team is on a back-to-back."""
    base = ["elo_diff_home_adj", "margin_per_game_diff", "win_pct_diff", "last10_win_pct_diff"]
    e = e.copy()
    e[base] = e[base].fillna(0)
    e["out"] = e.injury_advantage_mpg.fillna(0) / 48
    e["flag"] = e.b2b_h - e.b2b_a
    every = [k for k in SCHEDULE if k != "neutral_site"]      # no neutral venues in this sample
    sets = {"S": base, "S+schedule": base + every, "S+flag": base + ["flag"],
            "SA": base + ["out"], "SA+schedule": base + ["out"] + every, "SA+flag": base + ["out", "flag"]}
    te = e[e.season.isin(TEST_SEASONS)]
    p = pd.DataFrame(index=te.index)
    for k, c in sets.items():
        for t in TEST_SEASONS:
            tr, x = e[e.season < t], e[e.season == t]
            mid = tr[c].median()
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(C=0.1 if "schedule" in k else 1e3, max_iter=4000))
            m.fit(tr[c].fillna(mid), tr.win)
            p.loc[x.index, k] = m.predict_proba(x[c].fillna(mid))[:, 1]
    ll = {k: log_loss(te.win, p[k]).to_numpy() for k in sets}
    one = te.flag.ne(0).to_numpy()
    out = {"games": len(te), "auc": {k: roc_auc_score(te.win, p[k]) for k in sets},
           "log_loss": {k: v.mean() for k, v in ll.items()},
           "gains": {f"{a} -> {b}": gain(ll[a], ll[b], te.date)
                     for a, b in (("S", "S+schedule"), ("S", "S+flag"), ("S", "SA"),
                                  ("SA", "SA+schedule"), ("SA", "SA+flag"))},
           "flag_gain_by_season": {str(t): (ll["SA"] - ll["SA+flag"])[te.season == t].mean() for t in TEST_SEASONS},
           "flag_gain_by_season_strength_only": {str(t): (ll["S"] - ll["S+flag"])[te.season == t].mean() for t in TEST_SEASONS},
           "one_team_share": one.mean(),
           "flag_gain_one_team": gain(ll["SA"], ll["SA+flag"], te.date, one),
           "flag_gain_other_games": gain(ll["SA"], ll["SA+flag"], te.date, ~one), "groups": {}}
    for name, v in (("home", 1), ("visitor", -1), ("same", 0)):
        s = te.flag.eq(v)
        won = te.win[s].mean()
        half = 1.96 * (won * (1 - won) / s.sum()) ** 0.5
        out["groups"][name] = {"games": int(s.sum()), "won": won, "lo": won - half, "hi": won + half,
                               "without": p.SA[s].mean(), "with_flag": p["SA+flag"][s].mean()}
    return out


# ---------- the two case studies ----------
FORM = ["elo", "average_margin", "streak", "last_ten"]
OUT = ["listed_out", "sat_out"]
LOAD = ["games_7", "games_14", "km", "altitude"]


def confounders(d):
    """What else could make a tired night look bad. Home minus visitor, always."""
    f = lambda s: s.fillna(0)               # first game of a season, or one missing box score
    return pd.DataFrame({
        "elo": (d.elo_home - d.elo_away) / 100, "average_margin": f(d.margin_per_game_diff),
        "streak": f(d.streak_diff), "last_ten": f(d.last10_win_pct_diff),
        "listed_out": (d.out_mpg_home - d.out_mpg_away) / 48,
        "sat_out": f(d.missing_gs_h - d.missing_gs_a) / 10,
        "games_7": f(d.games_prev7_diff), "games_14": f(d.games_prev14_diff),
        "km": (f(d.km_h) - f(d.km_a)) / 1000,
        "altitude": f(d.elevation_change_home_1000m) - f(d.elevation_change_away_1000m)})


def by_team(e, *columns):
    """Two rows per game, one for each team, with signs turned to that team's side."""
    def side(s, o, sign):
        long = {"h": "home", "a": "away"}
        return pd.DataFrame({
            "season": e.season, "date": e.date, "team": e[long[s]], "opponent": e[long[o]], "at_home": int(s == "h"),
            "margin": sign * e.margin, "won": (sign * e.margin > 0).astype(int),
            "b2b": e["b2b_" + s], "other_b2b": e["b2b_" + o], "elo_gap": sign * (e.elo_home - e.elo_away),
            "opponent_elo": e["elo_" + long[o]], "sat_out": e["missing_gs_" + s], "listed_out": e[f"out_mpg_{long[s]}"] / 48,
            "streak": e["streak_" + long[s]], **{k: sign * v for c in columns for k, v in c.items()}})
    t = pd.concat([side("h", "a", 1), side("a", "h", -1)], ignore_index=True)
    t["tired_only"] = (t.b2b.eq(1) & t.other_b2b.eq(0)).astype(int)
    t["fresh_only"] = (t.b2b.eq(0) & t.other_b2b.eq(1)).astype(int)
    return t.sort_values(["team", "date"]).reset_index(drop=True)


def parts(e, x, c):
    """Splits every margin into what the full model gives to each cause."""
    X = x.join(c)
    S = strengths(e)
    Z = np.hstack([X.to_numpy(float), np.ones((len(e), 1)), S])
    v = e.margin.to_numpy(float)
    b = np.linalg.pinv(Z.T @ Z) @ Z.T @ v
    B, home, theta = pd.Series(b[:X.shape[1]], X.columns), b[X.shape[1]], b[X.shape[1] + 1:]
    some = lambda names: X[names] @ B[names]
    return {"p_opponent": S @ theta + home, "p_form": some(FORM), "p_out": some(OUT),
            "p_load": some([k for k in REST + TRIP if k not in ("b2b34", "b2b")] + LOAD),
            "p_b2b": some(["b2b34", "b2b"]), "p_left": v - Z @ b}


def cases(e, x, main_):
    """San Antonio 2022-23 and Brooklyn, each picked by a rule and not by eye."""
    c = confounders(e)
    held = points(x.join(c), e)["table"]
    B2B = ["b2b34", "b2b"]
    t = by_team(e, {"net": x[B2B] @ main_["table"].b[B2B], "net_held": x[B2B] @ held.b[B2B]}, parts(e, x, c))
    PARTS = ["margin", "p_opponent", "p_form", "p_out", "p_load", "p_b2b", "p_left"]
    out = {}

    # The league's cost again, one group of confounders at a time.
    steps, so_far = {}, []
    for name, names in (("form", FORM), ("load", LOAD), ("listed", OUT[:1]), ("sat", OUT[1:])):
        so_far = so_far + names
        steps[name] = points(x.join(c[so_far]), e)["table"].loc[B2B]
    out["league"] = {"steps": steps, "held": held}

    # 1. The team-season to which back-to-backs were least kind, and the kindest that year.
    s = t.groupby(["season", "team"]).agg(
        games=("won", "size"), won=("won", "sum"), margin=("margin", "mean"), b2b=("b2b", "sum"),
        other_b2b=("other_b2b", "sum"), tired_only=("tired_only", "sum"),
        fresh_only=("fresh_only", "sum"), net=("net", "sum"), net_held=("net_held", "sum"))
    season, worst = s.net.idxmin()
    best = s.loc[season].net.idxmax()
    a, b = s.loc[(season, worst)], s.loc[(season, best)]
    apart = b.margin * b.games - a.margin * a.games
    q = t[t.season.eq(season) & t.team.eq(worst)]
    rec = q.groupby("tired_only").agg(games=("won", "size"), won=("won", "sum"), margin=("margin", "mean"),
                                      at_home=("at_home", "sum"))
    past = s[s.index.get_level_values(0) < 2026]
    gap = q.groupby("tired_only")[PARTS].mean()
    out["heaviest"] = {
        "season": season, "team": worst, "kindest": best, worst: a, best: b, "schedule_gap": b.net - a.net,
        "schedule_gap_held": b.net_held - a.net_held, "points_apart": apart, "share": (b.net - a.net) / apart,
        "wins": (b.net - a.net) * 0.39894 / main_["sd"], "record_when_only_team_tired": rec,
        "why_worse": gap.loc[1] - gap.loc[0], "within_10": past.net.abs().lt(10).mean(),
        "still_first_when_held": s.net_held.idxmin()[1] == worst and s.net_held.idxmin()[0] == season,
        "team_seasons": [{"season": int(k[0]), "team": k[1], "net": v} for k, v in past.net.items()],
        "season_games": q[["date", "opponent", "at_home", "margin", "tired_only", "fresh_only"]].to_dict("records")}

    # 2. The team whose back-to-backs differ most from the league's, among all 30.
    teams = sorted(e.home.unique())
    own = lambda d, k: d.home.eq(k) * d.b2b_h * 1.0 - d.away.eq(k) * d.b2b_a
    one = lambda y: y.drop(columns=B2B).assign(any=y.b2b34 + y.b2b)

    def extra(d, k, names=(), S=None, more=None):
        y = one(situations(d)).join(confounders(d)[list(names)]).assign(own=own(d, k))
        return points(y if more is None else y.assign(level=more), d, S=S)["table"].loc["own"]

    ALL = FORM + LOAD + OUT
    raw = pd.DataFrame({k: extra(e, k) for k in teams}).T
    every = pd.DataFrame({k: extra(e, k, ALL) for k in teams}).T
    k, other = raw.t.abs().idxmax(), raw.b.idxmax()
    steps, so_far = {"none": raw.loc[k]}, []
    for name, names in (("form", FORM[:2]), ("momentum", FORM[2:]), ("load", LOAD), ("listed", OUT[:1]), ("sat", OUT[1:])):
        so_far = so_far + names
        steps[name] = extra(e, k, so_far)
    steps["pregame_only"] = extra(e, k, ALL, S=np.zeros((len(e), 1)), more=e.home.eq(k) * 1.0 - e.away.eq(k))
    drop = {str(v): extra(e[e.season.ne(v)].reset_index(drop=True), k, ALL).b for v in range(2018, 2026)}

    full = points(one(x).join(c).join(pd.DataFrame({m: own(e, m) for m in teams})), e)
    less = points(one(x).join(c), e)
    F = (less["rss"] - full["rss"]) / 29 / (full["rss"] / full["df"])
    halves = []
    for years in ([2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025]):
        d = e[e.season.isin(years)].reset_index(drop=True)
        halves.append(pd.Series({m: extra(d, m, ALL).b for m in teams}))
    r = np.corrcoef(*halves)[0, 1]
    z, w = np.arctanh(r), 1.96 / np.sqrt(27)

    # Thirty teams that all react alike: how far out is the most extreme one by luck?
    Z = np.hstack([one(x).join(c).to_numpy(float), np.ones((len(e), 1)), strengths(e)])
    O = np.column_stack([own(e, m) for m in teams])
    O = O - Z @ (np.linalg.pinv(Z.T @ Z) @ (Z.T @ O))
    size = np.sqrt((O ** 2).sum(0))
    rng = np.random.default_rng(1)
    corr = (O / size).T @ (O / size)
    luck = np.abs(rng.multivariate_normal(np.zeros(30), corr, 100000))
    top_t, top_points = luck.max(1), (luck * full["sd"] / size).max(1)

    show = {}
    for m in (k, other):
        q = t[t.team.eq(m) & t.season.le(2025)]
        mean = q.groupby("b2b")[PARTS].mean()
        show[m] = {"extra": every.loc[m], "why_worse": mean.loc[1] - mean.loc[0],
                   "record": q.groupby("b2b").agg(
                       games=("won", "size"), won=("won", "sum"), margin=("margin", "mean"), at_home=("at_home", "mean"),
                       elo_gap=("elo_gap", "mean"), opponent_elo=("opponent_elo", "mean"), streak=("streak", "mean"),
                       sat_out=("sat_out", "mean"), listed_out=("listed_out", "mean"), other_b2b=("other_b2b", "mean"),
                       heavy_losses=("margin", lambda v: (v <= -20).mean())),
                   "by_season": {str(v): {"rested": g[g.b2b.eq(0)].margin.mean(), "b2b": g[g.b2b.eq(1)].margin.mean(),
                                          "games_b2b": int(g.b2b.sum())} for v, g in q.groupby("season")}}
    now = t[t.team.eq(k) & t.season.eq(2026)].groupby("b2b").agg(
        games=("won", "size"), won=("won", "sum"), margin=("margin", "mean"))
    out["outlier"] = {"team": k, "opposite": other, "teams": show, "this_season": now, "steps": steps,
                      "still_first_when_held": every.t.abs().idxmax() == k, "without_season": drop,
                      "all_teams": every, "chance_any_of_30": (top_t >= abs(every.t[k])).mean(),
                      "typical_most_extreme": np.median(top_points),
                      "teams_differ": {"F": F, "p": float(f_dist.sf(F, 29, full["df"]))},
                      "halves_r": r, "halves_lo": np.tanh(z - w), "halves_hi": np.tanh(z + w),
                      "early": halves[0], "late": halves[1]}
    return out


# ---------- everything ----------
def main():
    d = pd.read_csv("data/games.csv.gz")
    e, count = effect_sample(d)
    x = situations(e)
    R = {"sample": count}
    R["sample"].update(
        home_won=e.win.mean(), margin=e.margin.mean(),
        b2b_home=e.b2b_h.mean(), b2b_visitor=e.b2b_a.mean(), b2b_one_team=e.b2b_h.ne(e.b2b_a).mean(),
        travelled_home=e.travelled_h.mean(), travelled_visitor=e.travelled_a.mean())

    main_ = points(x, e)
    R["cost"] = {"table": main_["table"], "home": main_["home"], "sd": main_["sd"],
                 "r2": main_["r2"], "r2_without": points(x[[]], e)["r2"],
                 "all_terms": f_test(e, x, REST + TRIP), "trip_terms": f_test(e, x, TRIP),
                 "max_se_change": (main_["table"].se - main_["table"].se_date).abs().max(),
                 "km": points(x[REST].assign(km=(e.km_h - e.km_a) / 1000), e)["table"].loc["km"]}
    calm = e[~e.season.isin([2019, 2020])].reset_index(drop=True)
    elo = ((e.elo_home - e.elo_away) / 100).rename("elo")
    side = pd.DataFrame({f"{k}_{s}": e["cat_" + s].eq(k) * 1.0 for k in ("b2b34", "b2b") for s in "ha"}
                        | {"east_h": e.zones_h.gt(0) * 1.0, "east_a": e.zones_a.gt(0) * 1.0,
                           "west_h": e.zones_h.lt(0) * 1.0, "west_a": e.zones_a.lt(0) * 1.0,
                           "trav_h": e.travelled_h, "trav_a": e.travelled_a})
    R["checks"] = {"without_covid": points(situations(calm), calm)["table"],
                   "with_elo": points(x.join(elo), e, S=np.zeros((len(e), 1)))["table"],
                   "by_side": points(side, e)["table"]}

    # How much of it is players sitting out. The injury archive starts on 17 Dec 2018.
    a = e[e.date >= "2018-12-17"].reset_index(drop=True)
    a["out"] = (a.out_mpg_home - a.out_mpg_away) / 48
    xa = situations(a)
    total, direct = points(xa, a)["table"], points(xa.join(a["out"]), a)["table"]
    R["players_out"] = {"games": len(a), "extra_out_b2b34": points(xa, a, y="out")["table"].b["b2b34"],
                        "cost_per_player": -direct.b["out"], "cost": -total.b["b2b34"],
                        "cost_same_players": -direct.b["b2b34"],
                        "share": 1 - direct.b["b2b34"] / total.b["b2b34"]}

    # Win chance of two equal teams.
    import statsmodels.api as sm
    z = pd.DataFrame({"home": 1.0, "elo": elo, "b2b34": x.b2b34, "b2b": x.b2b})
    fit = sm.Logit(e.win, z).fit(disp=0)
    ci = fit.conf_int()
    chance = lambda v: float(1 / (1 + np.exp(-v)))
    c, t = fit.params["home"], fit.params["b2b34"]
    per_100 = points(elo.to_frame(), e, S=np.zeros((len(e), 1)))["table"].b["elo"]
    R["win_chance"] = {"coefficients": fit.params, "points_per_100_elo": per_100, "equal": chance(c),
                       "home_tired": [chance(c + v) for v in (t, *ci.loc["b2b34"])],
                       "visitor_tired": [chance(c - v) for v in (t, *ci.loc["b2b34"][::-1])]}

    # The density index.
    late = e[e.season >= 2024].reset_index(drop=True)
    den = lambda q, n: points(((q[f"density_{n}_h"] - q[f"density_{n}_a"]) / 10).to_frame("d"), q)
    R["density"] = {f"{n}|{k}": den(q, n)["table"].loc["d"] for n, k, q in (
        ("original", "all", e), ("current", "all", e), ("original", "late", late), ("to2024", "late", late))}
    R["density"]["r2"] = den(e, "current")["r2"] - main_table_r2(e)

    # What back-to-backs add up to over a season.
    cost = main_["table"].b[["b2b34", "b2b"]]
    net = x[["b2b34", "b2b"]] @ cost
    s = pd.concat([pd.DataFrame({"season": e.season, "team": e.home, "v": net}),
                   pd.DataFrame({"season": e.season, "team": e.away, "v": -net})])
    s = s[s.season.between(2021, 2025)].groupby(["season", "team"]).v.sum()
    R["season_total"] = {"largest": s.abs().max(), "sd": s.std(),
                         "wins": s.abs().max() * 0.39894 / main_["sd"]}

    R["cases"] = cases(e, x, main_)
    R["forecast"] = big_comparison(d)
    R["one_question"] = one_question(e)
    with open("results/results.json", "w") as fh:
        json.dump(plain(R), fh, indent=1)
    return R


def main_table_r2(e):
    return points(pd.DataFrame(index=e.index), e)["r2"]


def plain(v):
    """Plain, rounded numbers for the JSON file."""
    if isinstance(v, pd.DataFrame):
        return {k: plain(r) for k, r in v.iterrows()}
    if isinstance(v, pd.Series):
        v = v.to_dict()
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(f"{v:.6g}")
    return v


if __name__ == "__main__":
    main()
    print("results/results.json written")
