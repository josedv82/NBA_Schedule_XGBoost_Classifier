"""Schedule-only win probability, done honestly.

Features come from airball 2.0.0 (prepare_data.R). Rules:
- Outcome columns (score_for/against, margin, result, W/L) are the
  label source only, never features.
- Team strength (win % before tip-off, streak) is computed strictly
  from games BEFORE the current one. The 2021 version included the
  current game in win %; that leaked the answer.
- Validation is time-based: train on earlier seasons, test on the
  last season. No random split (it puts future games in training
  and both rows of the same game on opposite sides).
- One row per game from the home team's perspective, so the two
  mirrored rows of a game cannot split across train/test.
- Report log loss, Brier, AUC and a calibration table, against two
  baselines: always-home and a logistic regression on the same
  features. A model that cannot beat those is not a model.
"""
import argparse, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

OUTCOME = ["score_for", "score_against", "margin", "result", "W/L"]
# airball pre-game schedule features (advantage columns are already
# opponent-relative and antisymmetric)
FEATURES = ["Rest", "rest_advantage_days", "hours_since_prev_tipoff",
            "Distance_km", "travel_advantage_km", "Shift (hrs)",
            "tz_advantage_hours", "games_in_prev_7d_incl",
            "games_in_prev_14d_incl", "back_to_backs_in_prev_14d",
            "is_back_to_back", "is_three_in_four", "is_four_in_six",
            "cumulative_travel_km_7d", "cumulative_travel_km_14d",
            "venue_elevation_m", "elevation_change_m",
            "is_high_altitude_venue", "win_pct_before",
            "opp_win_pct_before", "streak_before", "opp_streak_before"]

def add_strength(df):
    """Win % and streak from prior games only, per team-season."""
    df = df.sort_values(["Season", "Team", "Date"]).copy()
    df["won"] = (df["W/L"] == "W").astype(float)
    g = df.groupby(["Season", "Team"])["won"]
    df["win_pct_before"] = g.transform(
        lambda s: s.shift(1).expanding().mean())
    def streak(s):
        out, cur = [], 0
        for v in s.shift(1):
            cur = cur + 1 if v == 1 else (cur - 1 if v == 0 else 0)
            if (cur > 0 and v == 0) or (cur < 0 and v == 1):
                cur = 1 if v == 1 else -1
            out.append(cur)
        return pd.Series(out, index=s.index)
    df["streak_before"] = g.transform(streak)
    return df

def home_rows(df):
    """Join opponent strength, keep home rows: one row per game."""
    if "game_key" in df.columns and df["game_key"].notna().all():
        opp = df[["game_key", "team_tricode", "win_pct_before",
                  "streak_before"]].rename(columns={
            "team_tricode": "opponent_tricode",
            "win_pct_before": "opp_win_pct_before",
            "streak_before": "opp_streak_before"})
        df = df.merge(opp, on=["game_key", "opponent_tricode"],
                      how="left")
    else:
        opp = df[["Season", "Date", "Team", "win_pct_before",
                  "streak_before"]].rename(columns={
            "Team": "Opponent", "win_pct_before": "opp_win_pct_before",
            "streak_before": "opp_streak_before"})
        df = df.merge(opp, on=["Season", "Date", "Opponent"], how="left")
    home = df[df["Location"] == "Home"].copy()
    home["label"] = home["won"]
    return home.dropna(subset=["label"])

def evaluate(name, y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = pd.cut(p, [0, .3, .4, .5, .6, .7, 1])
    cal = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    print(f"\n{name}: logloss={log_loss(y, p):.4f} "
          f"brier={brier_score_loss(y, p):.4f} auc={roc_auc_score(y, p):.4f}")
    print(cal.round(3).to_string())
    return {"logloss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="airball_features.csv")
    ap.add_argument("--test-season", type=int, default=None,
                    help="start year held out (default: last season)")
    a = ap.parse_args()
    raw = pd.read_csv(a.data)
    # airball Season is "2019-20"; model splits on the start year.
    raw["Season"] = raw["Season"].astype(str).str.slice(0, 4).astype(int)
    df = home_rows(add_strength(raw))
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        print("features absent from this export, dropped:", missing)
    feats = [c for c in FEATURES if c in df.columns]
    assert not set(feats) & set(OUTCOME), "outcome leakage"
    test_season = a.test_season or int(df["Season"].max())
    print(f"train {(df.Season < test_season).sum()} games "
          f"(<{test_season}), test {(df.Season == test_season).sum()} "
          f"games ({test_season}-{test_season+1})")
    for c in feats:
        df[c] = pd.to_numeric(df[c].replace(
            {"TRUE": 1, "FALSE": 0, True: 1, False: 0}), errors="coerce")
    tr, te = df[df.Season < test_season], df[df.Season == test_season]
    Xtr, Xte = tr[feats], te[feats]
    results = {}
    results["always_home"] = evaluate(
        "baseline always-home (train rate)", te.label,
        np.full(len(te), tr.label.mean()))
    lr = LogisticRegression(max_iter=1000).fit(
        Xtr.fillna(Xtr.median()), tr.label)
    results["logistic"] = evaluate(
        "baseline logistic", te.label,
        lr.predict_proba(Xte.fillna(Xtr.median()))[:, 1])
    xgb = XGBClassifier(n_estimators=400, max_depth=3,
                        learning_rate=0.05, subsample=0.9,
                        colsample_bytree=0.9, eval_metric="logloss",
                        random_state=42)
    xgb.fit(Xtr, tr.label)
    results["xgboost"] = evaluate(
        "xgboost", te.label, xgb.predict_proba(Xte)[:, 1])
    imp = sorted(zip(feats, xgb.feature_importances_),
                 key=lambda t: -t[1])
    print("\nfeature importance (gain-based, rough):")
    for f, v in imp:
        print(f"  {f}: {v:.3f}")
    json.dump({"test_season": test_season, "results": results,
               "features": feats}, open("results.json", "w"), indent=2)

if __name__ == "__main__":
    main()
