"""SHAP summary for the current full model.

Refits the full model exactly as train_model.py does (same split,
same validation-chosen params from results.json), then SHAP values
on the held-out test season. Needs airball_features.csv and
injury_features.csv from prepare_data.R / prepare_injuries.py.

    python make_shap.py   # writes shap.svg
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
te = df[df.Season == R["test_season"]]
model = tm.fit_xgb(tr[full], tr.label, R["xgboost_params"])
print("refit full model, test n =", len(te))

sv = shap.TreeExplainer(model).shap_values(te[full])
order = np.argsort(-np.abs(sv).mean(axis=0))[:12][::-1]

plt.rcParams.update({
    "figure.facecolor": CREAM, "axes.facecolor": CREAM,
    "savefig.facecolor": CREAM, "text.color": INK,
    "axes.edgecolor": "#ddd3c0", "font.family": "DejaVu Sans",
    "font.size": 10})
fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=200)
rng = np.random.default_rng(42)
for row, j in enumerate(order):
    vals = te[full[j]].to_numpy(dtype=float)
    lo, hi = np.nanpercentile(vals, [2, 98])
    norm = np.clip((vals - lo) / max(hi - lo, 1e-9), 0, 1)
    jitter = rng.normal(0, 0.13, len(vals))
    ax.scatter(sv[:, j], row + jitter, c=norm, cmap="RdBu_r",
               s=7, alpha=0.55, linewidths=0, rasterized=True)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([NAMES.get(full[j], full[j]) for j in order])
ax.axvline(0, color=MUTED, linewidth=1)
ax.grid(True, axis="x", color="#ddd3c0", linewidth=0.7)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_xlabel("SHAP value (log-odds, toward a home win)")
ax.set_title("SHAP, full model", loc="left", fontsize=14,
             fontweight="bold", family="DejaVu Serif", pad=22)
ax.text(0, 1.04, "Test season 2025-26. Each dot is one game. "
        "Red: high feature value, blue: low.",
        transform=ax.transAxes, fontsize=9.5, color=MUTED)
fig.tight_layout(); fig.savefig("shap.svg")
print("wrote shap.svg")
