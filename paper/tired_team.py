"""What changes when a team is tired, and how steady the cost is.

    python tired_team.py            a few seconds, writes results/tired.json
"""
import json
import numpy as np
import pandas as pd
from analysis import (REST, TRIP, FORM, LOAD, OUT, confounders, effect_sample, plain, points, situations, strengths)

B2B = ["b2b34", "b2b"]
NAMES = {"rtg": "Points per 100 possessions", "efg": "Effective field goal %", "fg2": "Two-point %", "fg3": "Three-point %",
         "a3": "Share of shots that are threes", "tov": "Turnovers per 100 plays", "orb": "Offensive rebounds, % of misses",
         "ftr": "Free throws made per 100 shots", "ft": "Free throw %", "pace": "Possessions per 48 minutes"}


def one(x):
    """The two kinds of back-to-back as one."""
    return x.drop(columns=B2B).assign(b2b=x.b2b34 + x.b2b)


def any_b2b(e, more=None, S=None, y="margin"):
    x = one(situations(e))
    return points(x if more is None else x.join(more), e, y=y, S=S)["table"].loc["b2b"]


# ---------- box score: attack and defence apart ----------
def two_rows(e, box):
    """One row per team and game, seen from the attack."""
    b = box.set_index(["date", "team"])
    ok = [(d, h) in b.index and (d, a) in b.index for d, h, a in zip(e.date, e.home, e.away)]
    e = e[ok].reset_index(drop=True)
    side = {"h": e.home, "a": e.away}
    B = {s: b.loc[list(zip(e.date, t))].reset_index(drop=True).astype(float) for s, t in side.items()}
    trips = {s: q.fga + 0.44 * q.fta - q.oreb + q.tov for s, q in B.items()}
    poss = (trips["h"] + trips["a"]) / 2
    out = []
    for s, o in (("h", "a"), ("a", "h")):
        q, r = B[s], B[o]
        x = pd.DataFrame({
            "game": e.index, "att": e.season.astype(str) + side[s], "dfn": e.season.astype(str) + side[o], "home": float(s == "h"),
            "rtg": 100 * q.points / poss, "efg": 100 * (q.fgm + 0.5 * q.fg3m) / q.fga, "fg2": 100 * (q.fgm - q.fg3m) / (q.fga - q.fg3a),
            "fg3": 100 * q.fg3m / q.fg3a, "a3": 100 * q.fg3a / q.fga, "tov": 100 * q.tov / (q.fga + 0.44 * q.fta + q.tov),
            "orb": 100 * q.oreb / (q.oreb + r.dreb), "ftr": 100 * q.ftm / q.fga, "ft": 100 * q.ftm / q.fta.clip(lower=1),
            "pace": 48 * poss / (q.minutes.clip(lower=240) / 5)})
        for t, u in (("A", s), ("D", o)):
            for k in REST:
                x[f"{t}_{k}"] = e["cat_" + u].eq(k) * 1.0
            x[f"{t}_b2b"] += x.pop(f"{t}_b2b34")
            x[f"{t}_travelled"] = e["travelled_" + u]
            for z in (1, 2, 3):
                x[f"{t}_east{z}"], x[f"{t}_west{z}"] = e["zones_" + u].eq(z) * 1.0, e["zones_" + u].eq(-z) * 1.0
            x[f"{t}_missing"] = e["missing_gs_" + u].fillna(0) / 10
        out.append(x)
    return pd.concat(out, ignore_index=True)


def box_score(L, missing):
    """Least squares with a strength for each attack and each defence, clustered by game."""
    c = [k for k in L if k[:2] in ("A_", "D_") and (missing or not k.endswith("missing"))]
    c = ["A_b2b", "D_b2b", "home"] + [k for k in c if k not in ("A_b2b", "D_b2b")]
    X = np.hstack([L[c].to_numpy(float), pd.get_dummies(L.att).to_numpy(float), pd.get_dummies(L.dfn).to_numpy(float)])
    P = np.linalg.pinv(X.T @ X)
    G = L.game.max() + 1
    out = {}
    for y in NAMES:
        v = L[y].to_numpy(float)
        b = P @ (X.T @ v)
        r = v - X @ b
        S = np.zeros((G, X.shape[1]))
        np.add.at(S, L.game.to_numpy(), X * r[:, None])
        se = np.sqrt(np.diag(P @ (S.T @ S) @ P) * G / (G - 1))
        out[y] = {"mean": v.mean(), "sd": v.std()} | {
            n: {"b": b[i], "lo": b[i] - 1.96 * se[i], "hi": b[i] + 1.96 * se[i], "t": b[i] / se[i]}
            for i, n in enumerate(("attack", "defence", "home"))}
    return out


# ---------- season by season ----------
def season_by_season(e):
    out = {}
    for s in sorted(e.season.unique()):
        q = e[e.season.eq(s)].reset_index(drop=True)
        x = one(situations(q))
        fit = points(x.assign(home=1.0), q)              # home advantage as a column, so that it gets an interval
        t = fit["table"]
        h = points(x, q)
        Z = np.hstack([x.to_numpy(float), np.ones((len(q), 1)), strengths(q)])
        se = (np.linalg.pinv(Z.T @ Z)[x.shape[1], x.shape[1]] * h["rss"] / h["df"]) ** 0.5
        r = t.loc["b2b"]
        out[str(s)] = {"games": len(q), "cost": -r.b, "lo": -r.hi, "hi": -r.lo, "home": h["home"],
                       "home_lo": h["home"] - 1.96 * se, "home_hi": h["home"] + 1.96 * se}
    x = one(situations(e))
    t = points(x.assign(trend=x.b2b * (e.season - 2022) / 4), e)["table"].loc["trend"]
    out["trend_per_4_seasons"] = -t[["b", "hi", "lo"]].set_axis(["b", "lo", "hi"])
    Z = np.hstack([x.to_numpy(float), np.ones((len(e), 1)), strengths(e)])
    h = points(x, e)
    se = (np.linalg.pinv(Z.T @ Z)[x.shape[1], x.shape[1]] * h["rss"] / h["df"]) ** 0.5
    out["all"] = {"cost": -h["table"].b["b2b"], "lo": -h["table"].hi["b2b"], "hi": -h["table"].lo["b2b"],
                  "home": h["home"], "home_lo": h["home"] - 1.96 * se, "home_hi": h["home"] + 1.96 * se}
    return out


# ---------- the same question asked in other ways ----------
def other_ways(e):
    cost = lambda r: {"b": -r.b, "lo": -r.hi, "hi": -r.lo}
    c = confounders(e)
    elo = c[["elo"]]
    none = np.zeros((len(e), 1))
    part = lambda k: e[k].reset_index(drop=True)
    capped = e.assign(capped=e.margin.clip(-20, 20))
    side = pd.DataFrame({"home": e.b2b_h * -1.0, "visitor": e.b2b_a * 1.0})
    rest = one(situations(e)).drop(columns="b2b")
    s = points(side.join(rest), e)["table"]
    both = points(side.join(rest).assign(both=e.b2b_h * e.b2b_a * 1.0), e)["table"].loc["both"]
    split = lambda r: {"b": r.b, "lo": r.lo, "hi": r.hi}
    return {"main": cost(any_b2b(e)), "held": cost(any_b2b(e, c)),
            "elo": cost(any_b2b(e, elo, S=none)),
            "without_covid": cost(any_b2b(part(~e.season.isin([2019, 2020])))),
            "regular_only": cost(any_b2b(part(e.phase.eq("regular")))),
            "capped": cost(any_b2b(capped, y="capped")),
            "first_half": cost(any_b2b(part(e.game_no_h.le(41)))), "second_half": cost(any_b2b(part(e.game_no_h.gt(41)))),
            "home": split(s.loc["home"]), "visitor": split(s.loc["visitor"]), "both": split(both), "games": {
                "both": int((e.b2b_h * e.b2b_a).sum()), "first_half": int(e.game_no_h.le(41).sum())}}


# ---------- does it matter what happened the night before? ----------
def night_before(e, box, starters):
    x = one(situations(e))
    y = (pd.to_datetime(e.date) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    m = pd.concat([pd.DataFrame({"date": e.date, "team": e[t], "m": e.margin.abs()}) for t in ("home", "away")]).set_index(["date", "team"]).m
    mins = box.set_index(["date", "team"]).minutes
    last = lambda s, t: s.reindex(pd.MultiIndex.from_arrays([y, e[t]])).to_numpy()
    tired = {k: e["b2b_" + k].eq(1).to_numpy() for k in "ha"}
    top = {k: np.where(tired[k], last(starters, t), np.nan) for k, t in (("h", "home"), ("a", "away"))}
    mid = np.nanmean(np.r_[top["h"], top["a"]])
    long = {k: np.where(tired[k], np.nan_to_num(last(mins, t)) >= 255, False) for k, t in (("h", "home"), ("a", "away"))}
    margin = {k: np.where(tired[k], last(m, t), np.nan) for k, t in (("h", "home"), ("a", "away"))}
    tests = {
        "overtime": {k: long[k] * 1.0 for k in "ha"},
        "close": {k: np.nan_to_num(margin[k] <= 5) * 1.0 for k in "ha"},
        "blowout": {k: np.nan_to_num(margin[k] >= 20) * 1.0 for k in "ha"},
        "trip": {k: tired[k] * e["travelled_" + k].to_numpy(float) for k in "ha"},
        "starters_5_min": {k: np.nan_to_num(top[k] - mid) / 5 for k in "ha"}}
    out = {"starters_minutes": mid}
    for n, v in tests.items():
        r = points(x.assign(z=v["h"] - v["a"]), e)["table"].loc["z"]
        out[n] = {"nights": int((v["h"] != 0).sum() + (v["a"] != 0).sum()), "b": -r.b, "lo": -r.hi, "hi": -r.lo}
    return out


def main():
    e, _ = effect_sample(pd.read_csv("data/games.csv.gz"))
    box = pd.read_csv("data/team_games.csv.gz")
    L = two_rows(e, box)
    pd_ = {"games": L.game.nunique(), "names": NAMES, "box": box_score(L, False), "box_same_players": box_score(L, True),
           "seasons": season_by_season(e), "other_ways": other_ways(e),
           "night_before": night_before(e, box, box.set_index(["date", "team"]).top5_minutes)}
    count = {k: {s: int(e["cat_" + s].eq(k).sum()) for s in "ha"} for k in ["b2b34", "b2b", "t34", "rest1", "rest2", "rest3", "rest4"]}
    pd_["situations"] = count
    with open("results/tired.json", "w") as fh:
        json.dump(plain(pd_), fh, indent=1)
    return pd_


if __name__ == "__main__":
    main()
