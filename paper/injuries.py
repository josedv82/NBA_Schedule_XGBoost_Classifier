"""Injuries: does the schedule raise the risk, and can risk be ranked before a game?

    python injuries.py            results/injuries.json, under a minute
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from analysis import plain

REST = ["b2b34", "b2b", "t34", "rest2", "rest3"]
KNOWN = ["usual_minutes", "game_no", "this_season", "last_season"]      # before the game


def odds(d, columns, y):
    X = sm.add_constant(d[columns].astype(float))
    m = sm.Logit(d[y], X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.player.to_numpy()})
    t = np.exp(pd.concat([m.params, m.conf_int()], axis=1))
    t.columns = ["or", "lo", "hi"]
    return t


def rate(d, by, y="long_injury", n=2000):
    """Injuries per 1,000 player-games, with intervals from resampling players."""
    k = d.groupby(["player", by], observed=True)[y].agg(["sum", "size"]).unstack(fill_value=0)
    hit, size = k["sum"].to_numpy(float), k["size"].to_numpy(float)
    rng = np.random.default_rng(1)
    w = rng.multinomial(len(k), np.full(len(k), 1 / len(k)), n)
    b = (w @ hit) / (w @ size) * 1000
    return {str(c): {"games": size[:, i].sum(), "injuries": hit[:, i].sum(), "rate": hit[:, i].sum() / size[:, i].sum() * 1000,
                     "lo": np.percentile(b[:, i], 2.5), "hi": np.percentile(b[:, i], 97.5)}
            for i, c in enumerate(k["sum"].columns)}


def forecast(d, columns, groups=True):
    """Each season from 2021-22 on, predicted from the seasons before it."""
    out = []
    for y in range(2021, 2027):
        past, now = d[d.season < y], d[d.season == y]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1)).fit(past[columns], past.long_injury)
        out.append(now.assign(p=m.predict_proba(now[columns])[:, 1]))
    t = pd.concat(out)
    if groups:
        t["fifth"] = t.groupby("season").p.transform(lambda v: pd.qcut(v, 5, labels=False)) + 1
    return t


def forecast_auc(d, columns):
    t = forecast(d, columns, groups=False)
    return roc_auc_score(t.long_injury, t.p)


def more(d):
    """Age, workload and short absences. From each team's 13th game, so four weeks of play lie behind."""
    d = d[(d.game_no > 12) & d.age.notna()].reset_index(drop=True)
    d["age_5"], d["week"], d["month"] = d.age / 5, d.minutes_7 / 30, d.minutes_28 / 120
    for new, old in (("short", "short_injuries_28"), ("long", "long_injuries_28"), ("other", "other_absences_28")):
        d[new] = d[old].gt(0).astype(int)
    base = ["minutes_10", "half_season", "this_season", "last_season", "any_b2b", "at_home", "age_5"]
    m = odds(d, base + ["short", "long", "other", "week", "month"], "long_injury")
    out = {"player_games": len(d), "injuries": d.long_injury.sum(), "odds": m,
           "by_short": rate(d.assign(k=d.short_injuries_28.clip(upper=2)), "k"),
           "short_over_14": odds(d, base + ["short", "long", "other"], "over_14").loc["short"],
           "short_by_season": {str(y): g.groupby("short").long_injury.mean().mul(1000) for y, g in d.groupby("season")},
           "same_part": d[d.long_injury.eq(1)].same_part.mean()}

    # The last week against the four-week average.
    w = d[d.minutes_28 > 0].assign(ratio=lambda q: q.minutes_7 / (q.minutes_28 / 4))
    w["spike"] = w.ratio.gt(1.5).astype(int)
    w["k"] = pd.cut(w.ratio, [-1, 0.8, 1, 1.3, 1.5, 9], labels=["under 0.8", "0.8 to 1.0", "1.0 to 1.3", "1.3 to 1.5", "over 1.5"]).astype(str)
    out["by_ratio"], out["spike"] = rate(w, "k"), odds(w, base + ["spike"], "long_injury").loc["spike"]
    out["spike_muscle"] = odds(w, base + ["spike"], "muscle").loc["spike"]
    b = d[d.any_b2b.eq(1) & d.minutes_1.gt(0)].assign(night=lambda q: q.minutes_1 / 10)
    out["night_before"] = odds(b, [k for k in base if k != "any_b2b"] + ["night"], "long_injury").loc["night"]

    d["k"] = pd.cut(d.age, [17, 23, 26, 29, 32, 50], labels=["up to 23", "23 to 26", "26 to 29", "29 to 32", "over 32"]).astype(str)
    out["by_age"], out["strain_by_age"] = rate(d, "k"), rate(d, "k", y="muscle")
    out["strain_age"] = odds(d, base, "muscle").loc["age_5"]

    out["auc"] = {k: forecast_auc(d, KNOWN + v) for k, v in {
        "four_facts": [], "with_age": ["age"], "with_workload": ["minutes_7", "minutes_28"], "with_short": ["short", "long", "other"]}.items()}
    t = forecast(d, KNOWN + ["short", "long", "other"])
    out["fifths_with_short"] = t.groupby("fifth").long_injury.mean() * 1000
    out["fifths_four_facts"] = forecast(d, KNOWN).groupby("fifth").long_injury.mean() * 1000
    return out


def main():
    d = pd.read_csv("data/player_games.csv.gz")
    everyone = {"player_games": len(d), "injuries": d.long_injury.sum()}
    d = d[d.usual_minutes >= 15].reset_index(drop=True)
    for k in REST:
        d[k] = d.rest.isin(["rest3", "rest4"]) if k == "rest3" else d.rest.eq(k)
        d[k] = d[k].astype(int)
    d["any_b2b"] = d.b2b34 + d.b2b
    d["away"] = 1 - d.at_home
    d["minutes_10"], d["half_season"] = d.usual_minutes / 10, d.game_no / 41
    d["this_season"], d["last_season"] = d.injuries_this_season.clip(upper=2), d.injuries_last_season.clip(upper=2)
    d["over_14"] = (d.injury_listed.eq(1) & d.days_to_next.gt(14)).astype(int)
    d["muscle"] = (d.long_injury.eq(1) & d.strain.eq(1)).astype(int)
    d["not_sore"] = (d.long_injury.eq(1) & d.sore_only.eq(0)).astype(int)
    d["density_10"] = d.density / 10
    other = ["away", "travelled", "minutes_10", "half_season", "this_season", "last_season"]
    gone = d[d.missed_next.eq(1) & d.days_to_next.gt(7)]
    R = {"everyone": everyone, "player_games": len(d), "injuries": d.long_injury.sum(), "players": d.player.nunique(),
         "rate": d.long_injury.mean() * 1000, "long_absences": len(gone), "long_absences_on_list": gone.on_list.mean(),
         "by_rest": rate(d.assign(rest=d.rest.replace({"rest4": "rest3"})), "rest"),
         "by_history": rate(d, "last_season"), "by_minutes": rate(d.assign(m=pd.cut(d.usual_minutes, [14, 20, 25, 30, 48]).astype(str)), "m"),
         "odds": odds(d, REST + other, "long_injury"), "any_b2b": odds(d, ["any_b2b"] + REST[2:] + other, "long_injury").loc["any_b2b"],
         "density": odds(d, ["density_10", "minutes_10", "half_season", "this_season", "last_season"], "long_injury").loc["density_10"]}
    for y in ("over_14", "muscle", "not_sore"):
        R[y] = {"injuries": d[y].sum(), **odds(d, ["any_b2b"] + REST[2:] + other, y).loc["any_b2b"].to_dict()}

    # A normal season for one team: back-to-backs, regulars on the floor, and what the worst case would add.
    full = d[d.season.between(2021, 2025)].drop_duplicates(["season", "team", "date"])
    b2b = full.groupby(["season", "team"]).any_b2b.sum().mean()
    per_game = len(d) / len(d.drop_duplicates(["team", "date"]))
    R["team"] = {"b2b": b2b, "regulars": per_game, "worst_case": b2b * per_game * d.long_injury.mean() * (R["any_b2b"]["hi"] - 1),
                 "long_injuries_in_82": 82 * per_game * d.long_injury.mean()}

    t = forecast(d, KNOWN)
    t = t.sort_values(["player", "season", "date"])
    g = t.groupby(["player", "season"])
    t["next_10"] = g.long_injury.transform(lambda v: v[::-1].rolling(10, min_periods=1).max()[::-1])
    whole = t[t.days_left.ge(30)]           # his team still had about ten games or more to play
    top = t[t.fifth.eq(5)]
    R["risk"] = {"player_games": len(t), "injuries": t.long_injury.sum(), "expected": t.p.sum(),
                 "auc": roc_auc_score(t.long_injury, t.p), "fifths": rate(t, "fifth"),
                 "next_10": whole.groupby("fifth").next_10.mean(), "caught_by_top": top.long_injury.sum() / t.long_injury.sum(),
                 "games_off_per_injury": 1 / top.long_injury.mean(), "times": top.long_injury.mean() / t[t.fifth.eq(1)].long_injury.mean()}
    R["risk"]["auc_schedule_only"] = forecast_auc(d, REST + ["away", "travelled"])
    R["risk"]["auc_with_schedule"] = forecast_auc(d, KNOWN + REST + ["away", "travelled"])
    R["more"] = more(d)
    with open("results/injuries.json", "w") as fh:
        json.dump(plain(R), fh, indent=1)
    print("results/injuries.json written")


if __name__ == "__main__":
    main()
