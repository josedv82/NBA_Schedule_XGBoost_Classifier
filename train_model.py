"""Schedule win probability, done honestly. See README for results.

Rules that do not move:
- Outcome columns are the label source only, never features.
- Strength (win %, streak, Elo) uses games BEFORE tip-off only.
- Injury availability uses the latest report published for that
  game day (prepare_injuries.py); spell end dates are never read.
- Time-based split: last season is the test set, the season before
  it is validation (Elo constants, XGBoost tuning and calibration
  are chosen there, never on test). One row per game, home view.
- Ablation on the same split: form only, schedule only, both,
  and the full model with injuries and interactions.
"""
import argparse, itertools, json, math, os
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

OUTCOME = ["score_for", "score_against", "margin", "result", "W/L"]
SCHEDULE = ["Rest", "rest_advantage_days", "hours_since_prev_tipoff",
    "Distance_km", "travel_advantage_km", "Shift (hrs)",
    "tz_advantage_hours", "games_in_prev_7d_incl",
    "games_in_prev_14d_incl", "back_to_backs_in_prev_14d",
    "is_back_to_back", "is_three_in_four", "is_four_in_six",
    "cumulative_travel_km_7d", "cumulative_travel_km_14d",
    "venue_elevation_m", "elevation_change_m", "is_high_altitude_venue"]
FORM = ["win_pct_before", "opp_win_pct_before", "streak_before",
        "opp_streak_before", "elo_diff", "elo_home"]
INTERACTIONS = ["rest_deficit_x_travel", "eastward_shift",
    "westward_shift", "altitude_x_rest_deficit", "density_x_travel",
    "b2b_x_travel"]
INJURY = ["out_mpg_diff", "key_out_diff", "home_out_mpg", "away_out_mpg"]

def add_strength(df):
    df = df.sort_values(["Season", "Team", "Date"]).copy()
    df["won"] = (df["W/L"] == "W").astype(float)
    g = df.groupby(["Season", "Team"])["won"]
    df["win_pct_before"] = g.transform(
        lambda s: s.shift(1).expanding().mean())
    def streak(s):
        out, cur = [], 0
        for v in s.shift(1):
            if pd.isna(v):
                out.append(0); continue
            cur = cur + 1 if v == 1 else cur - 1
            if (cur > 0 and v == 0) or (cur < 0 and v == 1):
                cur = 1 if v == 1 else -1
            out.append(cur)
        return pd.Series(out, index=s.index)
    df["streak_before"] = g.transform(streak)
    return df

def home_rows(df):
    opp = df[["Season", "Date", "Team", "win_pct_before",
              "streak_before"]].rename(columns={
        "Team": "Opponent", "win_pct_before": "opp_win_pct_before",
        "streak_before": "opp_streak_before"})
    df = df.merge(opp, on=["Season", "Date", "Opponent"], how="left")
    home = df[df["Location"] == "Home"].copy()
    home["label"] = home["won"]
    return home.dropna(subset=["label"]).sort_values(
        ["Date", "Team"]).reset_index(drop=True)

def run_elo(home, k, home_adv, regress=0.25):
    """Pre-game Elo diff/home rating per game; update after result.

    Margin-of-victory multiplier log(|margin|+1). Ratings regress
    25% toward 1500 each new season. Constants chosen on the
    validation season only (see main).
    """
    ratings, diffs, homes, season = {}, [], [], None
    for r in home.itertuples():
        if season is not None and r.Season != season:
            ratings = {t: 1500 + (1 - regress) * (v - 1500)
                       for t, v in ratings.items()}
        season = r.Season
        rh = ratings.get(r.Team, 1500.0)
        ra = ratings.get(r.Opponent, 1500.0)
        diffs.append(rh + home_adv - ra); homes.append(rh)
        exp_h = 1 / (1 + 10 ** (-(rh + home_adv - ra) / 400))
        mov = math.log(abs(r.margin) + 1) if pd.notna(r.margin) else 1
        delta = k * mov * (r.label - exp_h)
        ratings[r.Team] = rh + delta
        ratings[r.Opponent] = ra - delta
    return np.array(diffs), np.array(homes)

def add_interactions(df):
    deficit = (-df["rest_advantage_days"]).clip(lower=0)
    df["rest_deficit_x_travel"] = deficit * df["Distance_km"] / 1000
    df["eastward_shift"] = df["Shift (hrs)"].clip(lower=0)
    df["westward_shift"] = (-df["Shift (hrs)"]).clip(lower=0)
    df["altitude_x_rest_deficit"] = (
        df["venue_elevation_m"] / 1000 * deficit)
    df["density_x_travel"] = (df["games_in_prev_7d_incl"] *
        df["cumulative_travel_km_7d"] / 1000)
    df["b2b_x_travel"] = (pd.to_numeric(df["is_back_to_back"],
        errors="coerce") * df["Distance_km"] / 1000)
    return df

def add_injuries(df, path):
    if not path or not os.path.exists(path):
        print("no injury_features.csv: injury features missing")
        for c in INJURY:
            df[c] = np.nan
        return df
    inj = pd.read_csv(path, parse_dates=["Date"])
    for side, key in [("home", "Team"), ("away", "Opponent")]:
        m = inj.rename(columns={"Team": key, "out_mpg": f"{side}_out_mpg",
                                "key_out_mpg": f"{side}_key_out"})
        df = df.merge(m[["Date", key, f"{side}_out_mpg",
                         f"{side}_key_out"]],
                      on=["Date", key], how="left")
    # No report row for a team-game means nobody listed, except
    # before Dec 2018 where the archive has not started: leave NaN.
    covered = df["Date"] >= "2018-12-17"
    for c in ["home_out_mpg", "away_out_mpg", "home_key_out",
              "away_key_out"]:
        df.loc[covered, c] = df.loc[covered, c].fillna(0)
    df["out_mpg_diff"] = df["away_out_mpg"] - df["home_out_mpg"]
    df["key_out_diff"] = df["away_key_out"] - df["home_key_out"]
    return df

def evaluate(name, y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = pd.cut(p, [0, .3, .4, .5, .6, .7, 1])
    cal = pd.DataFrame({"p": p, "y": y}).groupby(
        bins, observed=True).agg(n=("y", "size"),
        predicted=("p", "mean"), actual=("y", "mean"))
    res = {"logloss": float(log_loss(y, p)),
           "brier": float(brier_score_loss(y, p)),
           "auc": float(roc_auc_score(y, p)), "n": int(len(y)),
           "calibration": cal.round(3).reset_index(drop=True)
           .to_dict("records")}
    print(f"{name}: logloss={res['logloss']:.4f} "
          f"brier={res['brier']:.4f} auc={res['auc']:.4f} n={len(y)}")
    return res

def fit_xgb(X, y, params):
    m = XGBClassifier(subsample=0.9, colsample_bytree=0.9,
                      eval_metric="logloss", random_state=42, **params)
    return m.fit(X, y)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="airball_features.csv")
    ap.add_argument("--injuries", default="injury_features.csv")
    ap.add_argument("--test-season", type=int, default=None)
    a = ap.parse_args()
    raw = pd.read_csv(a.data, parse_dates=["Date"])
    raw["Season"] = raw["Season"].astype(str).str.slice(0, 4).astype(int)
    df = home_rows(add_strength(raw))
    test_season = a.test_season or int(df["Season"].max())
    val_season = test_season - 1

    # Elo constants on validation season only.
    best = None
    for k, ha in itertools.product([10, 15, 20, 25, 30],
                                   [40, 60, 80, 100]):
        diff, _ = run_elo(df, k, ha)
        p = 1 / (1 + 10 ** (-diff / 400))
        m = df["Season"] == val_season
        ll = log_loss(df.loc[m, "label"], np.clip(p[m], 1e-6, 1-1e-6))
        if best is None or ll < best[0]:
            best = (ll, k, ha)
    _, k, ha = best
    print(f"Elo chosen on {val_season}: K={k} home_adv={ha} "
          f"val logloss={best[0]:.4f}")
    df["elo_diff"], df["elo_home"] = run_elo(df, k, ha)
    df = add_injuries(add_interactions(df), a.injuries)
    for c in SCHEDULE + FORM + INTERACTIONS + INJURY:
        if c in df:
            df[c] = pd.to_numeric(df[c].replace(
                {"TRUE": 1, "FALSE": 0, True: 1, False: 0}),
                errors="coerce")
    assert not set(SCHEDULE + FORM) & set(OUTCOME)
    tr = df[df.Season < test_season]
    va = df[df.Season == val_season]
    trv = df[df.Season < val_season]
    te = df[df.Season == test_season]
    print(f"train {len(tr)} (<{test_season}), validation {len(va)} "
          f"({val_season}), test {len(te)} ({test_season})")

    # Tuning on validation, full feature set.
    full = SCHEDULE + FORM + INTERACTIONS + INJURY
    best = None
    for depth, lr, n in itertools.product([2, 3, 4],
                                          [0.03, 0.05, 0.1],
                                          [300, 500]):
        m = fit_xgb(trv[full], trv.label,
                    dict(max_depth=depth, learning_rate=lr,
                         n_estimators=n))
        ll = log_loss(va.label, m.predict_proba(va[full])[:, 1])
        if best is None or ll < best[0]:
            best = (ll, dict(max_depth=depth, learning_rate=lr,
                             n_estimators=n))
    params = best[1]
    print(f"XGBoost chosen on validation: {params} "
          f"val logloss={best[0]:.4f}")

    results = {"test_season": test_season, "validation_season":
        val_season, "train_n": int(len(tr)), "test_n": int(len(te)),
        "elo": {"k": k, "home_adv": ha, "season_regression": 0.25},
        "xgboost_params": params, "variants": {}}
    results["variants"]["always_home"] = evaluate(
        "always home", te.label, np.full(len(te), tr.label.mean()))
    variants = {"form_only": FORM, "schedule_only": SCHEDULE,
                "schedule_plus_form": SCHEDULE + FORM,
                "full": full,
                "full_minus_injuries": SCHEDULE + FORM + INTERACTIONS}
    for name, feats in variants.items():
        m = fit_xgb(tr[feats], tr.label, params)
        results["variants"][name] = evaluate(
            name, te.label, m.predict_proba(te[feats])[:, 1])
        if name == "full":
            imp = sorted(zip(feats, m.feature_importances_),
                         key=lambda t: -t[1])
            results["feature_importance"] = [
                {"feature": f, "importance": float(v)} for f, v in imp]
            print("top features:", [(f, round(v, 3)) for f, v in imp[:8]])
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        tr[full].fillna(tr[full].median()), tr.label)
    results["variants"]["logistic_full"] = evaluate(
        "logistic full", te.label,
        lr.predict_proba(te[full].fillna(tr[full].median()))[:, 1])

    # Calibration fit on validation predictions (model trained
    # before validation), applied to test predictions (final model).
    mv = fit_xgb(trv[full], trv.label, params)
    p_val = mv.predict_proba(va[full])[:, 1]
    mf = fit_xgb(tr[full], tr.label, params)
    p_test = mf.predict_proba(te[full])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, va.label)
    results["variants"]["full_isotonic"] = evaluate(
        "full isotonic-calibrated", te.label, iso.predict(p_test))
    platt = LogisticRegression().fit(
        np.log(np.clip(p_val, 1e-6, 1-1e-6) /
               (1 - np.clip(p_val, 1e-6, 1-1e-6))).reshape(-1, 1),
        va.label)
    logit = np.log(np.clip(p_test, 1e-6, 1-1e-6) /
                   (1 - np.clip(p_test, 1e-6, 1-1e-6)))
    results["variants"]["full_platt"] = evaluate(
        "full Platt-calibrated", te.label,
        platt.predict_proba(logit.reshape(-1, 1))[:, 1])
    json.dump(results, open("results.json", "w"), indent=2)
    print("results.json written")

if __name__ == "__main__":
    main()
