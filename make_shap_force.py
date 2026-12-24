"""SHAP force plot for one specific test-season game.

Refits the full model exactly as train_model.py / make_shap.py do
(same split, same validation-chosen params from results.json), then
picks the test-season game where the prediction was closest to a
coin flip but schedule/injury features still pushed noticeably --
the kind of game where the force plot actually shows something.
Needs airball_features.csv and injury_features.csv.

    python make_shap_force.py   # writes shap_force.svg, prints game
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import train_model as tm
CREAM, INK, MUTED, BRICK, BLUE = "#faf5ea", "#26221c", "#6f675a", "#a63d2a", "#31597a"
NAMES = {
    "elo_diff": "Elo difference", "elo_home": "Home Elo",
    "out_mpg_diff": "Minutes out, difference",
    "opp_win_pct_before": "Opponent win % before",
    "away_out_mpg": "Away minutes out",
    "back_to_backs_in_prev_14d": "Back-to-backs, previous 14d",
    "is_high_altitude_venue": "High-altitude venue",
    "win_pct_before": "Win % before",
    "key_out_diff": "Key players out, difference",
    "home_out_mpg": "Home minutes out",
    "rest_advantage_days": "Rest advantage (days)",
    "hours_since_prev_tipoff": "Hours since previous tip-off",
    "altitude_x_rest_deficit": "Altitude x rest deficit",
    "density_x_travel": "Density x travel",
    "games_in_prev_14d_incl": "Games, previous 14d",
    "cumulative_travel_km_7d": "Travel, previous 7d (km)",
    "cumulative_travel_km_14d": "Travel, previous 14d (km)",
    "is_back_to_back": "Back-to-back",
    "venue_elevation_m": "Venue elevation (m)",
    "b2b_x_travel": "Back-to-back x travel",
    "Distance_km": "Travel into game (km)",
    "streak_before": "Streak before",
    "westward_shift": "Westward shift (hrs)",
    "games_in_prev_7d_incl": "Games, previous 7d",
    "opp_streak_before": "Opponent streak before",
    "elevation_change_m": "Elevation change (m)",
    "travel_advantage_km": "Travel advantage (km)",
    "Rest": "Rest (days)", "Shift (hrs)": "Time-zone shift (hrs)",
    "tz_advantage_hours": "Time-zone advantage (hrs)",
    "is_four_in_six": "4-in-6", "is_three_in_four": "3-in-4",
    "rest_deficit_x_travel": "Rest deficit x travel",
    "eastward_shift": "Eastward shift (hrs)",
}

R = json.load(open("results.json"))
raw = pd.read_csv("airball_features.csv", parse_dates=["Date"])
raw["Season"] = raw["Season"].astype(str).str.slice(0, 4).astype(int)
df = tm.home_rows(tm.add_strength(raw))
df["elo_diff"], df["elo_home"] = tm.run_elo(
    df, R["elo"]["k"], R["elo"]["home_adv"])
df = tm.add_injuries(tm.add_interactions(df), "injury_features.csv")
full = tm.SCHEDULE + tm.FORM + tm.INTERACTIONS + tm.INJURY
for c in full:
    df[c] = pd.to_numeric(df[c].replace(
        {"TRUE": 1, "FALSE": 0, True: 1, False: 0}), errors="coerce")
tr = df[df.Season < R["test_season"]]
te = df[df.Season == R["test_season"]].reset_index(drop=True)
model = tm.fit_xgb(tr[full], tr.label, R["xgboost_params"])
proba = model.predict_proba(te[full])[:, 1]
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(te[full])
base = float(np.atleast_1d(explainer.expected_value)[0])

# Interesting game: prediction near 50%, but non-Elo features
# (schedule + injuries) push at least 0.25 log-odds in total.
non_elo = [j for j, c in enumerate(full)
           if c not in ("elo_diff", "elo_home", "win_pct_before",
                        "opp_win_pct_before", "streak_before",
                        "opp_streak_before")]
push = np.abs(sv[:, non_elo]).sum(axis=1)
score = np.abs(proba - 0.5) - 0.15 * np.minimum(push, 1.0)
# avoid games where the minutes-out sum is an outlier artefact
score = score + np.where(te["out_mpg_diff"].abs() > 60, 10, 0)
i = int(np.argmin(score + np.where(push < 0.25, 10, 0)))
g = te.iloc[i]
vals, contribs = te[full].iloc[i], sv[i]
order = np.argsort(-np.abs(contribs))[:10]
pred = float(proba[i])
print(f"{g.Date.date()} {g.Opponent} at {g.Team} "
      f"pred_home={pred:.3f} actual={g.result} base={base:.3f}")
for j in order:
    print(f"  {full[j]}={vals.iloc[j]} shap={contribs[j]:+.3f}")
json.dump({"date": str(g.Date.date()), "home": g.Team,
           "away": g.Opponent, "pred_home": pred,
           "actual": str(g.result)}, open("shap_force_game.json", "w"))

plt.rcParams.update({
    "figure.facecolor": CREAM, "axes.facecolor": CREAM,
    "savefig.facecolor": CREAM, "text.color": INK,
    "axes.edgecolor": "#ddd3c0", "font.family": "DejaVu Sans",
    "font.size": 10})
fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=200)
# Waterfall from base: biggest pushes first, red toward home win,
# blue toward away win. Labels staggered to avoid collisions.
start = base
for k, j in enumerate(order):
    c = contribs[j]
    ax.barh(0, c, left=start, height=0.42,
            color=BRICK if c > 0 else BLUE, edgecolor=CREAM)
    if k < 5:
        v = vals.iloc[j]
        vtxt = f"{v:,.0f}" if abs(v) >= 10 else f"{v:.2g}"
        y = 0.36 + 0.22 * (k % 2)
        mid = start + c / 2
        ax.text(mid, y, f"{NAMES.get(full[j], full[j])}\n{vtxt}",
                ha="center", va="bottom", fontsize=8)
        ax.plot([mid, mid], [0.21, y - 0.03], color=MUTED, lw=0.8)
    start += c
ax.axvline(base, color=MUTED, lw=1, ls="--")
ax.axvline(start, color=INK, lw=1.6)
ax.text(base, -0.42, f"base {1/(1+np.exp(-base)):.0%}",
        ha="center", va="top", fontsize=9, color=MUTED)
ax.text(start, -0.42, f"prediction {pred:.0%} home",
        ha="center", va="top", fontsize=9.5, fontweight="bold")
ax.set_ylim(-0.75, 1.25)
ax.set_yticks([])
ax.set_xlabel("Log-odds toward a home win (top 10 features)")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.grid(True, axis="x", color="#ddd3c0", linewidth=0.7)
ax.set_axisbelow(True)
ax.set_title("SHAP force plot, one game", loc="left", fontsize=14,
             fontweight="bold", family="DejaVu Serif", pad=34)
ax.text(0, 1.08,
        f"{g.Opponent} at {g.Team}, {g.Date.date()}. "
        f"Model said {pred:.0%} home; result {g.result}.\n"
        "Red pushes toward home, blue toward away.",
        transform=ax.transAxes, fontsize=9.5, color=MUTED, va="top")
fig.tight_layout()
fig.savefig("shap_force.svg")
print("wrote shap_force.svg")
