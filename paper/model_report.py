"""How the forecast model works and how well it does.

    python model_report.py          about a minute, writes results/model.json and results/forecasts.csv.gz
"""
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import DMatrix, XGBClassifier
from analysis import TEST_SEASONS, log_loss, plain, trees, week_draws
from forecast_inputs import AVAILABILITY, ORDER, SCHEDULE, SCHEDULE_X_STRENGTH, STRENGTH

warnings.filterwarnings("ignore")
RESAMPLES = 2000
GROUP = {k: "strength" for k in STRENGTH} | {k: "availability" for k in AVAILABILITY} | {
    k: "schedule" for k in SCHEDULE + SCHEDULE_X_STRENGTH}


def forecasts(d):
    """The full model and its logistic twin, every season forecast from earlier ones only."""
    parts = []
    for t in TEST_SEASONS:
        tr, te = d[d.season < t], d[d.season == t]
        mid = tr[ORDER].median()
        lg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)).fit(tr[ORDER].fillna(mid), tr.home_win)
        parts.append(pd.DataFrame({
            "season": t, "date": te.date, "phase": te.phase, "home": te.home, "away": te.away, "home_win": te.home_win,
            "trained_on": len(tr), "xgboost": trees().fit(tr[ORDER].to_numpy(), tr.home_win).predict_proba(te[ORDER].to_numpy())[:, 1],
            "logistic": lg.predict_proba(te[ORDER].fillna(mid))[:, 1], "always_home": tr.home_win.mean()}))
    return pd.concat(parts, ignore_index=True)


def auc(y, p):
    """The same as scikit-learn's, but quick enough for thousands of resamples."""
    r = pd.Series(p).rank().to_numpy()
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def score(q, m):
    y, p = q.home_win.to_numpy(), q[m].to_numpy()
    return {"log_loss": log_loss(y, p).mean(), "auc": auc(y, p) if q[m].nunique() > len(TEST_SEASONS) else 0.5,
            "brier": ((p - y) ** 2).mean(), "right": ((p >= 0.5) == y).mean()}


def with_interval(q, m):
    """Each measure with a 95% interval from resampling whole weeks."""
    w, draw = week_draws(q.date, RESAMPLES)
    games = [np.flatnonzero(w == k) for k in range(draw.shape[1])]
    y, p = q.home_win.to_numpy(), q[m].to_numpy()
    flat = q[m].nunique() <= len(TEST_SEASONS)
    rows = []
    for one in draw:
        i = np.concatenate([games[k] for k in one])
        rows.append((log_loss(y[i], p[i]).mean(), 0.5 if flat else auc(y[i], p[i]), ((p[i] - y[i]) ** 2).mean(), ((p[i] >= 0.5) == y[i]).mean()))
    lo, hi = np.percentile(rows, [2.5, 97.5], axis=0)
    return {k: {"b": v, "lo": lo[j], "hi": hi[j]} for j, (k, v) in enumerate(score(q, m).items())}


def calibration(q, m):
    """What was said against what happened, in ten equal groups, and the slope of a refit."""
    g = q.assign(k=pd.qcut(q[m], 10, labels=False)).groupby("k")
    t = g.agg(games=("home_win", "size"), said=(m, "mean"), won=("home_win", "mean")).reset_index(drop=True)
    half = 1.96 * np.sqrt(t.won * (1 - t.won) / t.games)
    lo = np.log(q[m] / (1 - q[m]))
    fit = sm.Logit(q.home_win, sm.add_constant(lo)).fit(disp=0)
    ci = fit.conf_int().to_numpy()
    return {"groups": t.assign(lo=t.won - half, hi=t.won + half).to_dict("records"),
            "slope": fit.params.iloc[1], "slope_lo": ci[1, 0], "slope_hi": ci[1, 1], "said": q[m].mean(), "won": q.home_win.mean(),
            "largest_gap": (t.won - t.said).abs().max(), "average_gap": ((t.won - t.said).abs() * t.games).sum() / t.games.sum()}


def confidence(q, m):
    """How often the favourite won, by how sure the forecast was."""
    sure = np.maximum(q[m], 1 - q[m])
    right = ((q[m] >= 0.5) == q.home_win).astype(float)
    k = pd.cut(sure, [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 1], right=False)
    t = pd.DataFrame({"k": k.astype(str), "sure": sure, "right": right}).groupby("k").agg(
        games=("right", "size"), said=("sure", "mean"), right=("right", "mean")).reset_index()
    half = 1.96 * np.sqrt(t.right * (1 - t.right) / t.games)
    return t.assign(lo=t.right - half, hi=t.right + half, share=t.games / len(q)).to_dict("records")


def simple_rules(d):
    """What a fan could do without a model."""
    t = d[d.season.isin(TEST_SEASONS)]
    y = t.home_win.to_numpy()
    better = np.where(t.win_pct_diff.fillna(0) == 0, 1, t.win_pct_diff.fillna(0) > 0)
    return {"home": y.mean(), "better_record": (better == y).mean(), "higher_elo": ((t.elo_diff_home_adj > 0) == y).mean()}


def shap_values(d):
    """The published model on seasons it was not trained on."""
    tr, te = d[d.season < 2025], d[d.season >= 2025].reset_index(drop=True)
    model = trees().fit(tr[ORDER].to_numpy(), tr.home_win)
    s = model.get_booster().predict(DMatrix(te[ORDER].to_numpy()), pred_contribs=True)
    s, base = pd.DataFrame(s[:, :-1], columns=ORDER), float(s[0, -1])
    size = s.abs().mean().sort_values(ascending=False)
    out = {"games": len(te), "base": base, "importance": size.to_dict(),
           "schedule_inputs_in_top_10": int(sum(GROUP[k] == "schedule" for k in size.index[:10])), "strips": []}
    for k in size.index[:12]:
        v, z = s[k], te[k]
        rank = z.rank(pct=True).fillna(0.5)
        b = np.clip(np.floor(v / 0.04).astype(int), -25, 25)
        g = pd.DataFrame({"b": b, "r": rank}).groupby("b").agg(n=("r", "size"), r=("r", "mean")).reset_index()
        out["strips"].append({"k": k, "group": GROUP[k], "size": size[k], "bins": g.round(3).to_dict("records")})
    push = {g: s[[k for k in ORDER if GROUP[k] == g]].sum(axis=1) for g in ("strength", "availability", "schedule")}
    lo = {g: v.abs().mean() for g, v in push.items()}
    out["group_push"] = lo
    # In percentage points, by taking the group out of the forecast.
    total = base + s.sum(axis=1)
    chance = lambda v: 1 / (1 + np.exp(-v))
    out["group_points"] = {g: float((chance(total) - chance(total - v)).abs().mean() * 100) for g, v in push.items()}
    return out


def worked_example(d):
    """Of the games with one tired team on the last day of the data, the one between the two closest records."""
    tr, te = d[d.season < 2026], d[d.season == 2026]
    te = te[te.date.eq(te.date.max()) & te.b2b_h.ne(te.b2b_a)]
    i = te.win_pct_diff.abs().idxmin()
    g, x = te.loc[i], te.loc[[i], ORDER].to_numpy()
    model = trees().fit(tr[ORDER].to_numpy(), tr.home_win)
    booster = model.get_booster()
    s = booster.predict(DMatrix(x), pred_contribs=True)[0]
    push = pd.Series(s[:-1], ORDER)
    chance = lambda v: float(1 / (1 + np.exp(-v)))
    path = [0] + sorted({int(round(v)) for v in np.r_[np.arange(1, 21), np.geomspace(21, 500, 60)]})
    col = {k: [ORDER.index(c) for c in ORDER if GROUP[c] == k] for k in ("strength", "availability", "schedule")}
    line = [{"n": 0, "p": chance(base_margin(model)), **{k: 0.0 for k in col}}]
    for n in path[1:]:                                              # the same forecast, stopped after n trees
        v = booster.predict(DMatrix(x), pred_contribs=True, iteration_range=(0, n))[0]
        line.append({"n": n, "p": chance(v.sum()), **{k: float(v[c].sum()) for k, c in col.items()}})
    t = booster.trees_to_dataframe()
    name = lambda f: ORDER[int(f[1:])] if f.startswith("f") else f
    first = t[t.Tree.eq(0)][["ID", "Feature", "Split", "Yes", "No", "Gain", "Cover"]].assign(Feature=lambda q: q.Feature.map(name))
    used = t[t.Feature.ne("Leaf")].Feature.map(name)
    groups = {k: float(s[:-1][c].sum()) for k, c in col.items()}
    total = float(s.sum())
    return {"date": g.date, "home": g.home, "away": g.away, "margin": g.margin, "b2b_home": g.b2b_h, "b2b_away": g.b2b_a,
            "trained_on": len(tr), "p": chance(total), "average": chance(s[-1]), "base": float(s[-1]), "line": line, "groups": groups,
            "without_schedule": chance(total - groups["schedule"]),
            "inputs": [{"k": k, "value": float(g[k]), "push": float(v)} for k, v in push.sort_values(key=np.abs, ascending=False).items()],
            "first_tree": [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in first.to_dict("records")],
            "splits": {"all": len(used), "schedule": int(used.map(GROUP).eq("schedule").sum()), "most_used": used.value_counts().head(5).to_dict()}}


def base_margin(model):
    b = json.loads(model.get_booster().save_config())["learner"]["learner_model_param"]["base_score"]
    p = float(b.strip("[]"))
    return np.log(p / (1 - p))


def other_settings(d):
    """Would other tree settings have changed the story?"""
    out = []
    for depth, rate, n in ((1, 0.03, 500), (2, 0.03, 250), (2, 0.03, 500), (2, 0.03, 1000), (3, 0.03, 250), (3, 0.03, 500), (4, 0.03, 250), (4, 0.03, 500)):
        r = {}
        for name, want in (("all", ORDER), ("no_schedule", [k for k in ORDER if GROUP[k] != "schedule"])):
            y, p = [], []
            for t in TEST_SEASONS:
                tr, te = d[d.season < t], d[d.season == t]
                m = XGBClassifier(max_depth=depth, learning_rate=rate, n_estimators=n, eval_metric="logloss", tree_method="hist", random_state=42)
                p.append(m.fit(tr[want].to_numpy(), tr.home_win).predict_proba(te[want].to_numpy())[:, 1])
                y.append(te.home_win.to_numpy())
            y, p = np.concatenate(y), np.concatenate(p)
            r[name] = {"log_loss": log_loss(y, p).mean(), "auc": roc_auc_score(y, p)}
        out.append({"depth": depth, "rate": rate, "trees": n, **r})
    return out


def main():
    d = pd.read_csv("data/games.csv.gz")
    q = forecasts(d)
    q.round(5).to_csv("results/forecasts.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    R = {"games": len(q), "inputs": {g: sum(v == g for v in GROUP.values()) for g in ("strength", "availability", "schedule")}}
    R["pooled"] = {m: with_interval(q, m) for m in ("xgboost", "logistic", "always_home")}
    R["by_season"] = {str(t): {"games": int(q.season.eq(t).sum()), "trained_on": int(q[q.season.eq(t)].trained_on.iloc[0]),
                               **{m: with_interval(q[q.season.eq(t)].reset_index(drop=True), m) for m in ("xgboost", "logistic", "always_home")}}
                      for t in TEST_SEASONS}
    R["phases"] = {str(k): {"games": len(g), "xgboost": score(g, "xgboost"), "logistic": score(g, "logistic")} for k, g in q.groupby("phase")}
    R["calibration"] = {m: calibration(q, m) for m in ("xgboost", "logistic")}
    R["confidence"] = {m: confidence(q, m) for m in ("xgboost", "logistic")}
    R["simple_rules"] = simple_rules(d)
    R["agree"] = {"r": q.xgboost.corr(q.logistic), "same_pick": ((q.xgboost >= .5) == (q.logistic >= .5)).mean()}
    R["shap"] = shap_values(d)
    R["example"] = worked_example(d)
    R["other_settings"] = other_settings(d)
    with open("results/model.json", "w") as fh:
        json.dump(plain(R), fh, indent=1)


if __name__ == "__main__":
    main()
