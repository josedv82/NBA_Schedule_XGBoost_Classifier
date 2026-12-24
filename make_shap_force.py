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
from feature_names import display_name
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

# Original-style force plot: vertical feature list, red arrows
# right (winning), blue arrows left (losing), sorted by SHAP.
RED, BLUE2, TEAL = "#d92323", "#0b84d8", "#008080"
order_all = np.argsort(-contribs)
fig, ax = plt.subplots(figsize=(9.2, 11.2), dpi=200)
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
labels=[]
for row, j in enumerate(order_all):
    c = contribs[j]; y = len(order_all) - 1 - row
    v = vals.iloc[j]
    vtxt = f"{v:,.0f}" if abs(v) >= 10 else f"{v:.2g}"
    labels.append(f"{display_name(full[j])} = {vtxt}")
    if abs(c) < 1e-9:
        continue
    col = RED if c > 0 else BLUE2
    head = min(0.018, abs(c)) * (1 if c > 0 else -1)
    ax.barh(y, c - head, height=0.62, color=col)
    ax.plot([c - head, c, c - head], [y - 0.31, y, y + 0.31],
            color=col, lw=0)
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon([[c - head, y - 0.31], [c, y],
                          [c - head, y + 0.31]], closed=True, color=col))
ax.set_ylim(-0.7, len(order_all) - 0.3)
lim = max(abs(contribs)) * 1.25
ax.set_xlim(-lim, lim)
ax.set_yticks(range(len(order_all)))
ax.set_yticklabels(list(reversed(labels)), fontsize=8.5)
ax.axvline(0, color="#999999", lw=0.8)
ax.set_xlabel("SHAP Contribution", fontsize=11, labelpad=52)
ax.tick_params(axis="x", pad=6)
ax.grid(True, color="#dddddd", linewidth=0.6)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_color("#666666")
home_win = pred >= 0.5
actual_win = str(g.result).startswith("W")
fig.text(0.13, 0.965, f"{g.Team} vs {g.Opponent}", fontsize=16,
         fontweight="bold", va="top")
fig.text(0.13, 0.94, f"Location: Home | Date: {g.Date:%-m/%-d/%Y}",
         fontsize=13, fontweight="bold", va="top")
fig.text(0.13, 0.918,
         f"Predicted = {g.Team} to {'WIN' if home_win else 'LOSE'}\n"
         f"Outcome = {'WIN' if actual_win else 'LOSS'}",
         fontsize=11, fontweight="bold", color="#8b0000", va="top")
# grey losing/winning band under axis
from matplotlib.patches import Rectangle
band = Rectangle((0, -0.075), 1, 0.032, transform=ax.transAxes,
                 facecolor="#cccccc", edgecolor="none", clip_on=False,
                 zorder=5)
ax.add_patch(band)
ax.annotate("", xy=(0.02, -0.059), xytext=(0.10, -0.059), zorder=6,
            xycoords=ax.transAxes,
            arrowprops=dict(arrowstyle="->", color=BLUE2, lw=1.6))
ax.text(0.46, -0.059, "losing", transform=ax.transAxes, color=BLUE2,
        fontsize=12, ha="right", va="center", zorder=6)
ax.text(0.54, -0.059, "winning", transform=ax.transAxes, color="#c2185b",
        fontsize=12, ha="left", va="center", zorder=6)
ax.annotate("", xy=(0.98, -0.059), xytext=(0.90, -0.059), zorder=6,
            xycoords=ax.transAxes,
            arrowprops=dict(arrowstyle="->", color="#c2185b", lw=1.6))
fig.text(0.97, 0.012, f"Probability: W: {pred:.2f} | L: {1-pred:.2f}",
         fontsize=13, color=TEAL, ha="right")
fig.subplots_adjust(left=0.30, right=0.97, top=0.895, bottom=0.13)
fig.savefig("shap_force.svg")
fig.savefig("shap_force.png")
print("wrote shap_force.svg/png")
