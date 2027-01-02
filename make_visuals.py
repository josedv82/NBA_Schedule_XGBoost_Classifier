#!/usr/bin/env python3
"""Draws the pictures of the README from the files in docs/app/.

    pip install matplotlib
    python make_visuals.py

Nothing is trained or downloaded. The README shows the code of each picture
under it. If you change a function here, change it there too.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))

CREAM, INK, MUTED, GRID = "#faf5ea", "#26221c", "#6f675a", "#e4dbc8"
RED, BLUE, SAND = "#b23a24", "#1f6aa5", "#b8ab90"

plt.rcParams.update({
    "figure.facecolor": CREAM, "axes.facecolor": CREAM, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "font.size": 11, "figure.dpi": 200})


def load(name):
    with open(os.path.join(HERE, "docs", "app", f"{name}.json")) as fh:
        return json.load(fh)


def title(ax, text, small):
    ax.set_title(text, loc="left", fontsize=15, fontweight="bold", pad=30)
    ax.annotate(small, (0, 1), (0, 12), xycoords="axes fraction",
                textcoords="offset points", fontsize=10, color=MUTED)


def banner():
    """One dot for each game of 2025-26, stacked by the home team's chance."""
    fig = plt.figure(figsize=(12.8, 3.6))
    ax = fig.add_axes([0.45, 0.17, 0.52, 0.72])
    stack, dots = {}, []
    for g in load("win-chance-2025")["games"]:
        x = int(g["p"] * 50)
        stack[x] = stack.get(x, 0) + 1
        dots.append(((x + .5) / 50, stack[x], RED if x >= 25 else BLUE))
    x, y, color = zip(*dots)
    ax.scatter(x, y, s=8, lw=0, c=color)
    ax.axvline(.5, color=MUTED, lw=1)
    ax.set(xlim=(0, 1), ylim=(0, max(stack.values()) + 2), yticks=[])
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.spines["left"].set_visible(False)
    ax.text(.01, .93, "Visitors favoured", transform=ax.transAxes, weight="bold")
    ax.text(.99, .93, "Home team favoured", transform=ax.transAxes, weight="bold", ha="right")
    fig.text(.04, .60, "NBA win chance", fontsize=34, weight="bold")
    fig.text(.04, .36, "Who wins tonight, from what is\nknown before tip-off.",
             fontsize=15, color=MUTED, linespacing=1.4)
    fig.text(.04, .13, "Each dot is a game of 2025-26, placed by\nthe home team's win chance.",
             fontsize=10, color=MUTED, linespacing=1.4)
    return fig


def picks_the_winner():
    card = load("model-card")
    rows = card["seasons"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for key, label, color in (("right", "This model", RED),
                              ("stronger", "Always the stronger team", BLUE),
                              ("home", "Always the home team", SAND)):
        values = [100 * r[key] for r in rows]
        ax.plot(values, color=color, lw=2, marker="o", ms=8, mec=CREAM, mew=1.5)
        ax.annotate(f"{label}\n{100 * card['all'][key]:.1f}% overall", (len(rows) - 1, values[-1]),
                    (14, 0), textcoords="offset points", va="center", fontsize=10)
    ax.set_xticks(range(len(rows)), [r["label"] for r in rows])
    ax.set(ylim=(50, 72), yticks=range(50, 75, 5))
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="y")
    title(ax, "How often it picks the winner",
          f"{card['all']['games']:,} games, {card['all']['label']}. The axis starts at 50%.")
    return fig


def calibration():
    bins = load("model-card")["calibration"]
    said, was = [100 * b["said"] for b in bins], [100 * b["was"] for b in bins]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.plot([10, 90], [10, 90], color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(83, 86, "perfect", color=MUTED, ha="right", fontsize=10)
    ax.plot(said, was, color=RED, lw=2, marker="o", ms=9, mec=CREAM, mew=1.5)
    for b, x, y in zip(bins, said, was):
        ax.annotate(f"{y:.0f}%", (x, y), (10, -13), textcoords="offset points", weight="bold")
        ax.annotate(f"{b['games']:,} games", (x, y), (10, -25),
                    textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.set(xlim=(10, 92), ylim=(10, 92), xlabel="The model said", ylabel="The home team won")
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.grid()
    title(ax, "When it says 65%, is it 65%?", "Games grouped by the home team's win chance.")
    return fig


def what_each_piece_adds():
    rows = load("model-card")["versions"][::-1]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, r in enumerate(rows):
        color = RED if i == 0 else BLUE if r["name"] == "Schedule only" else SAND
        ax.barh(i, r["auc"] - .5, left=.5, height=.5, color=color)
        ax.text(r["auc"] + .003, i, f"{r['auc']:.3f}", va="center", weight="bold")
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows])
    ax.set(xlim=(.5, .75), xlabel="AUC. 0.5 is a coin flip, 1 is perfect")
    ax.grid(axis="x")
    title(ax, "What each piece adds", "The same 7,776 games, by models that see only this.")
    return fig


def feature_importance():
    feed = load("win-chance-2025")
    total = {}
    for g in feed["games"]:
        for i, value, push in g["x"]:
            total[i] = total.get(i, 0) + abs(push) / len(feed["games"])
    top = sorted(total, key=total.get)[-10:]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([feed["factors"][i][0] for i in top], [total[i] for i in top], height=.55, color=RED)
    for y, i in enumerate(top):
        ax.text(total[i] + .006, y, f"{total[i]:.2f}", va="center", weight="bold")
    ax.set(xlim=(0, .6), xlabel="Average push in a game, either way (log-odds)")
    ax.grid(axis="x")
    title(ax, "What the model leans on", "2025-26, the ten biggest of 46 inputs.")
    return fig


def shap_all_games():
    feed = load("win-chance-2025")
    points = {}
    for g in feed["games"]:
        for i, value, push in g["x"]:
            if value is not None:
                points.setdefault(i, []).append((value, push))
    top = sorted(points, key=lambda i: sum(abs(p) for _, p in points[i]))[-10:]
    colors = LinearSegmentedColormap.from_list("", [BLUE, "#cfc8ba", RED])
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for y, i in enumerate(top):
        order = sorted(v for v, _ in points[i])
        rank = {v: (order.index(v) + len(order) - order[::-1].index(v)) / 2 / len(order)
                for v in set(order)}
        column, dots = {}, []           # dots with the same push sit side by side
        for value, push in points[i]:
            x = round(push / .012)
            k = column[x] = column.get(x, -1) + 1
            away = (k + 1) // 2 * (-1) ** k * .028
            dots.append((push, y + max(-.4, min(.4, away)), rank[value]))
        x, height, color = zip(*dots)
        ax.scatter(x, height, s=5, lw=0, c=color, cmap=colors, vmin=0, vmax=1)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(top)), [feed["factors"][i][0] for i in top])
    ax.set_xlabel("Helps the visitors  ←   push (log-odds)   →  Helps the home team")
    ax.grid(axis="x")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=colors), ax=ax, ticks=[0, 1], aspect=30, pad=.02)
    bar.ax.set_yticklabels(["low", "high"])
    bar.outline.set_visible(False)
    title(ax, "Every game of 2025-26", "Each dot is a game. The colour is the value of the input.")
    return fig


def shap_one_game(home="GSW", away="DEN", date="2026-12-25"):
    feed = load("win-chance-2026")
    g = next(g for g in feed["games"] if (g["h"], g["a"], g["d"]) == (home, away, date))
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for y, (i, value, push) in enumerate(g["x"][::-1]):
        ax.annotate("", (push, y), (0, y), arrowprops=dict(
            arrowstyle="simple,head_length=.5,head_width=1.1,tail_width=1.1",
            color=RED if push > 0 else BLUE, lw=0, shrinkA=0, shrinkB=0))
        ax.annotate(f"{push:+.3f}", (push, y), (6 if push > 0 else -6, 0), va="center",
                    textcoords="offset points", ha="left" if push > 0 else "right", fontsize=9.5)
    names = []
    for i, value, push in g["x"][::-1]:
        name, meaning, yes_no = feed["factors"][i]
        shown = "?" if value is None else ("no", "yes")[int(value)] if yes_no else f"{round(value, 1) + 0:,}"
        names.append(f"{name} = {shown}")
    ax.set_yticks(range(len(names)), names)
    edge = 1.25 * max(abs(x[2]) for x in g["x"])
    ax.set(xlim=(-edge, edge), ylim=(-.7, len(names) - .3),
           xlabel=f"Helps {away}  ←   push (log-odds)   →  Helps {home}")
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(axis="x")
    title(ax, f"{away} at {home}, {date}",
          f"{home} {100 * g['p']:.0f}%, {away} {100 - 100 * g['p']:.0f}%. "
          "The 12 inputs that moved it most.")
    return fig


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "images"), exist_ok=True)
    for draw in (banner, picks_the_winner, calibration, what_each_piece_adds,
                 feature_importance, shap_all_games, shap_one_game):
        path = os.path.join(HERE, "images", draw.__name__.replace("_", "-") + ".png")
        fit = {} if draw is banner else {"bbox_inches": "tight", "pad_inches": .25}
        draw().savefig(path, **fit)
        print(path)
