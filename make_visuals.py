"""Regenerate README visuals from results.json (current model only).

Run after train_model.py:  python make_visuals.py
Writes calibration.svg, ablation.svg, feature_importance.svg.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CREAM = "#faf5ea"
INK = "#26221c"
MUTED = "#6f675a"
BRICK = "#a63d2a"
BLUE = "#31597a"
GREEN = "#4d6b4f"
GRID = "#ddd3c0"

plt.rcParams.update({
    "figure.facecolor": CREAM, "axes.facecolor": CREAM,
    "savefig.facecolor": CREAM, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "font.family": "DejaVu Sans", "font.size": 10,
})

with open("results.json") as f:
    R = json.load(f)
V = R["variants"]


def style(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold",
                 family="DejaVu Serif", pad=22)
    ax.text(0, 1.04, subtitle, transform=ax.transAxes,
            fontsize=9.5, color=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


# --- calibration: full model ---
cal = V["full"]["calibration"]
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
ax.plot([0.1, 0.9], [0.1, 0.9], color=MUTED, linewidth=1,
        linestyle="--", label="perfectly calibrated")
ax.plot([c["predicted"] for c in cal], [c["actual"] for c in cal],
        color=BRICK, linewidth=2, marker="o", markersize=6,
        label="full model")
for c in cal:
    ax.annotate(f"n={c['n']}", (c["predicted"], c["actual"]),
                textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=8, color=MUTED)
ax.set_xlim(0.1, 0.9); ax.set_ylim(0.1, 0.9)
ax.set_xlabel("Predicted home-win probability")
ax.set_ylabel("Actual home-win rate")
style(ax, "Calibration, full model",
      f"Test season 2025-26, {R['test_n']:,} games. Bins by predicted probability.")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("calibration.svg"); plt.close(fig)

# --- ablation: log loss and AUC ---
rows = [
    ("Always home", "always_home"),
    ("Schedule only", "schedule_only"),
    ("Form only (Elo, win %, streak)", "form_only"),
    ("Schedule + form", "schedule_plus_form"),
    ("Full: + injury availability", "full"),
    ("Logistic, full features", "logistic_full"),
]
labels = [r[0] for r in rows][::-1]
ll = [V[r[1]]["logloss"] for r in rows][::-1]
auc = [V[r[1]]["auc"] for r in rows][::-1]
colors = [BRICK if k == "full" else BLUE if k == "schedule_only"
          else "#b8ab90" for _, k in rows][::-1]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 4.2), dpi=200,
                             sharey=True)
a1.barh(labels, ll, color=colors, height=0.62)
for i, v in enumerate(ll):
    a1.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
a1.set_xlim(0.55, 0.73); a1.set_xlabel("Log loss (lower is better)")
style(a1, "What each piece adds", "Same split, same tuning, features removed.")

a2.barh(labels, auc, color=colors, height=0.62)
for i, v in enumerate(auc):
    a2.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9)
a2.set_xlim(0.45, 0.80); a2.set_xlabel("AUC (higher is better)")
a2.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
style(a2, "", "Test season 2025-26.")
fig.tight_layout(); fig.savefig("ablation.svg"); plt.close(fig)

# --- feature importance, top 12, grouped by type ---
NAMES = {
    "elo_diff": ("Elo difference", "form"),
    "elo_home": ("Home Elo", "form"),
    "out_mpg_diff": ("Minutes out, difference", "injury"),
    "opp_win_pct_before": ("Opponent win % before", "form"),
    "away_out_mpg": ("Away minutes out", "injury"),
    "back_to_backs_in_prev_14d": ("Back-to-backs, previous 14d", "schedule"),
    "is_high_altitude_venue": ("High-altitude venue", "schedule"),
    "win_pct_before": ("Win % before", "form"),
    "key_out_diff": ("Key players out, difference", "injury"),
    "home_out_mpg": ("Home minutes out", "injury"),
    "rest_advantage_days": ("Rest advantage (days)", "schedule"),
    "hours_since_prev_tipoff": ("Hours since previous tip-off", "schedule"),
    "is_three_in_four": ("3-in-4", "schedule"),
    "is_four_in_six": ("4-in-6", "schedule"),
    "is_back_to_back": ("Back-to-back", "schedule"),
    "venue_elevation_m": ("Venue elevation (m)", "schedule"),
    "Distance_km": ("Travel into game (km)", "schedule"),
    "cumulative_travel_km_7d": ("Travel, previous 7d (km)", "schedule"),
    "cumulative_travel_km_14d": ("Travel, previous 14d (km)", "schedule"),
    "games_in_prev_7d_incl": ("Games, previous 7d", "schedule"),
    "games_in_prev_14d_incl": ("Games, previous 14d", "schedule"),
    "streak_before": ("Streak before", "form"),
    "opp_streak_before": ("Opponent streak before", "form"),
}
GROUP_COLOR = {"form": BLUE, "injury": BRICK, "schedule": GREEN}
top = R["feature_importance"][:12][::-1]
fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
ax.barh([NAMES[t["feature"]][0] for t in top],
        [t["importance"] for t in top],
        color=[GROUP_COLOR[NAMES[t["feature"]][1]] for t in top],
        height=0.62)
for i, t in enumerate(top):
    ax.text(t["importance"] + 0.004, i, f"{t['importance']:.3f}",
            va="center", fontsize=9)
ax.set_xlim(0, 0.25)
ax.set_xlabel("XGBoost gain importance (share)")
style(ax, "What the model leans on",
      "Top 12, full model. Blue strength, red availability, green schedule.")
fig.tight_layout(); fig.savefig("feature_importance.svg"); plt.close(fig)
print("wrote calibration.svg ablation.svg feature_importance.svg")
