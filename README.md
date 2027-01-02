<p align="center"><img src="images/banner.png" width="100%" alt="NBA win chance. Who wins tonight, from what is known before tip-off. Each dot is a game of 2025-26, placed by the home team's win chance." /></p>

# NBA win chance

<p>
<a href="https://github.com/josedv82/NBA_Schedule_XGBoost_Classifier/actions/workflows/win-chance.yml"><img src="https://github.com/josedv82/NBA_Schedule_XGBoost_Classifier/actions/workflows/win-chance.yml/badge.svg" alt="Update win chance" /></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-b23a24" alt="MIT licence" /></a>
<a href="https://josedv82.github.io/NBA-Game-Density-App/web/"><img src="https://img.shields.io/badge/see_it_in-the_app-1f6aa5" alt="See it in the app" /></a>
</p>

The home team's chance of winning, from what is known before tip-off: how good
both teams are, their schedule, who is out, and how good the players who are left
are. No betting lines and no tracking data.

It started with one question: how much does the schedule decide who wins? On
its own, very little.

**[How good is it?](#how-good-is-it)** ·
**[How sure is it?](#how-sure-is-it-about-one-game)** ·
**[What affects a prediction?](#what-affects-a-prediction)** ·
**[Use the predictions](#use-the-predictions)** ·
**[How it works](#how-it-works)** ·
**[Run it](#run-it)** ·
**[What it can't do](#what-it-cant-do)**

The code of every picture and table is under it. Run this once first, then any of
them. It reads the files this repo publishes:

<details>
<summary><b>Set-up for the pictures</b></summary>

```python
# pip install matplotlib
import json, math, urllib.request
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FILES = "https://josedv82.github.io/NBA_Schedule_XGBoost_Classifier/app/"

def load(name):
    return json.load(urllib.request.urlopen(f"{FILES}{name}.json"))

CREAM, INK, MUTED, GRID = "#faf5ea", "#26221c", "#6f675a", "#e4dbc8"
RED, BLUE, SAND = "#b23a24", "#1f6aa5", "#b8ab90"

plt.rcParams.update({
    "figure.facecolor": CREAM, "axes.facecolor": CREAM, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "font.size": 11, "figure.dpi": 200})

def title(ax, text, small):
    ax.set_title(text, loc="left", fontsize=15, fontweight="bold", pad=30)
    ax.annotate(small, (0, 1), (0, 12), xycoords="axes fraction",
                textcoords="offset points", fontsize=10, color=MUTED)

def likely(share, games):
    """95% range of a share, from the number of games (Wilson)."""
    z = 1.96
    middle = (share + z * z / 2 / games) / (1 + z * z / games)
    half = z * math.sqrt(share * (1 - share) / games + z * z / 4 / games ** 2) / (1 + z * z / games)
    return middle - half, middle + half
```

</details>

## How good is it?

Each season is predicted by a model that has only seen the seasons before it. Over
six seasons it picked the winner in 66.4% of games. Always picking the stronger
team, by Elo, gets 62.5%.

Another set of games would give slightly different numbers, so the
pictures show a likely range. Over all 7,776 games it is 65.3 to 67.4% for the model
and 61.4 to 63.6% for the stronger team. One season alone is only good to about 2.5
points either way, so don't read much into the ups and downs. The model was ahead
in all six.

<p align="center"><img src="images/picks-the-winner.png" width="820" alt="Line chart of six seasons. The model picks the winner in 66.4 percent of 7,776 games, always picking the stronger team 62.5 percent, always the home team 55.4 percent. The model is ahead in every season." /></p>

<details>
<summary><b>Code for this picture</b></summary>

```python
def picks_the_winner():
    card = load("model-card")
    rows = card["seasons"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for key, label, color in (("right", "This model", RED),
                              ("stronger", "Always the stronger team", BLUE),
                              ("home", "Always the home team", SAND)):
        values = [100 * r[key] for r in rows]
        ax.plot(values, color=color, lw=2, marker="o", ms=8, mec=CREAM, mew=1.5)
        if key != "home":
            low, high = zip(*[likely(r[key], r["games"]) for r in rows])
            ax.fill_between(range(len(rows)), [100 * v for v in low], [100 * v for v in high],
                            color=color, alpha=.13, lw=0)
        ax.annotate(f"{label}\n{100 * card['all'][key]:.1f}% overall", (len(rows) - 1, values[-1]),
                    (14, 0), textcoords="offset points", va="center", fontsize=10)
    ax.set_xticks(range(len(rows)), [r["label"] for r in rows])
    ax.set(ylim=(50, 72), yticks=range(50, 75, 5))
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="y")
    title(ax, "How often it picks the winner",
          f"{card['all']['games']:,} games, {card['all']['label']}. Bands: 95% likely range. The axis starts at 50%.")
    return fig

picks_the_winner()
plt.show()
```

</details>

When it gives the home team 65%, the home team wins 65% of the time. Five of the
six groups fit what the model said. It is a little too sure of big home favourites:
it says 79.5%, and they win 77.5%, with a likely range of 75.6 to 79.3%.

<p align="center"><img src="images/calibration.png" width="640" alt="Calibration chart with six groups of games. All are close to the perfect line, from 22 percent said and 23 percent won, to 80 percent said and 78 percent won." /></p>

<details>
<summary><b>Code for this picture</b></summary>

```python
def calibration():
    bins = load("model-card")["calibration"]
    said, was = [100 * b["said"] for b in bins], [100 * b["was"] for b in bins]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.plot([10, 90], [10, 90], color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(83, 86, "perfect", color=MUTED, ha="right", fontsize=10)
    for b, x in zip(bins, said):
        ax.plot([x, x], [100 * v for v in likely(b["was"], b["games"])], color=RED,
                lw=5, alpha=.35, solid_capstyle="butt")
    ax.plot(said, was, color=RED, lw=0, marker="o", ms=8, mec=CREAM, mew=1.5)
    for b, x, y in zip(bins, said, was):
        ax.annotate(f"{y:.0f}%", (x, y), (10, -13), textcoords="offset points", weight="bold")
        ax.annotate(f"{b['games']:,} games", (x, y), (10, -25),
                    textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.set(xlim=(10, 92), ylim=(10, 92), xlabel="The model said", ylabel="The home team won")
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.grid()
    title(ax, "When it says 65%, is it 65%?", "Games grouped by the home team's win chance. Bars: 95% likely range.")
    return fig

calibration()
plt.show()
```

</details>

The schedule alone is close to a coin flip, and adds almost nothing once you know
how strong the teams are. Who is out adds more, and so does how good the
available players are.

<p align="center"><img src="images/what-each-piece-adds.png" width="820" alt="Bar chart of AUC. Schedule only 0.542, team strength only 0.682, strength and schedule 0.685, with who is out 0.700, with how good they are 0.715." /></p>

<details>
<summary><b>Code for this picture</b></summary>

```python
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

what_each_piece_adds()
plt.show()
```

</details>

These are the numbers of 2 January 2027. The app keeps them up to date, under
[League, Model](https://josedv82.github.io/NBA-Game-Density-App/web/?view=league&tab=model).

## How sure is it about one game?

A win chance is not a pick. One game in three is close to a coin flip, and even the
big favourites lose almost one game in four.

<p align="center"><img src="images/how-sure-it-is.png" width="820" alt="Stacked bars. Favourites given 50 to 60 percent won 55 percent of their games, 60 to 70 percent won 65 percent, 70 percent or more won 77 percent." /></p>

<details>
<summary><b>Code for this picture</b></summary>

```python
def how_sure_it_is():
    bins = load("model-card")["calibration"]
    total = sum(b["games"] for b in bins)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    # A home team at 35% is the same as a favourite at 65%, so the groups pair up.
    for y, (low, high) in enumerate(((0, 5), (1, 4), (2, 3))):
        games = bins[low]["games"] + bins[high]["games"]
        won = (bins[low]["games"] * (1 - bins[low]["was"])
               + bins[high]["games"] * bins[high]["was"]) / games
        ax.barh(y, 100 * won, height=.5, color=RED)
        ax.barh(y, 100 - 100 * won, left=100 * won, height=.5, color=SAND, alpha=.45)
        ax.text(2, y, f"won {100 * won:.0f}%", va="center", color="white", weight="bold")
        ax.text(98, y, f"lost {100 - 100 * won:.0f}%", va="center", ha="right", weight="bold")
        ax.text(102, y, f"{100 * games / total:.0f}% of games", va="center", color=MUTED)
    ax.set_yticks(range(3), ["70% or more", "60 to 70%", "50 to 60%"])
    ax.set(xlim=(0, 100), xticks=[], ylabel="Favourite's win chance")
    ax.spines[["left", "bottom"]].set_visible(False)
    title(ax, "How often the favourite wins", f"{total:,} games, by how sure the model was.")
    return fig

how_sure_it_is()
plt.show()
```

</details>

The win chance itself is an estimate too. How good a player is can't be known exactly,
so the model's player values are worked out again 40 times with other samples of past
games. The bars show where the win chance lands in 80% of them, on average about
11 points from end to end.

<p align="center"><img src="images/upcoming-games.png" width="820" alt="Win chance and likely range of the next game of each team on 2 January 2027. Most ranges are about 11 points wide, and a few cross 50 percent." /></p>

<details>
<summary><b>Code for this picture</b></summary>

```python
def upcoming_games():
    players = load("players-2026")
    games = [g for g in load("win-chance-2026")["games"] if g["id"] in players["games"]][::-1]

    def strength(team, low, sample=None):
        """The available players, weighted by minutes. sample picks one of 40
        other estimates of how good each player is."""
        here = [(p[6], p[7] if sample is None else p[9][sample]) for p in team if not p[8]]
        minutes = sum(weight for weight, _ in here)
        bench = max(0, 200 - minutes)
        return 5 * (sum(w * v for w, v in here) + bench * low) / (minutes + bench)

    fig, ax = plt.subplots(figsize=(9, 1.2 + .34 * len(games)))
    for y, g in enumerate(games):
        line = players["games"][g["id"]]

        def gap(sample=None):
            return (strength(line["home"], line["low"], sample)
                    - strength(line["away"], line["low"], sample))
        start = math.log(g["p"] / (1 - g["p"])) - players["slope"] * gap()
        other = sorted(100 / (1 + math.exp(-start - slope * gap(k)))
                       for k, slope in enumerate(players["slopes"]))
        low, high = other[len(other) // 10], other[-len(other) // 10 - 1]
        color = RED if g["p"] >= .5 else BLUE
        ax.plot([low, high], [y, y], color=color, lw=6, alpha=.3, solid_capstyle="butt")
        ax.plot(100 * g["p"], y, color=color, marker="o", ms=8, mec=CREAM, mew=1.5)
        ax.text(101, y, f"{100 * g['p']:.0f}%  ({low:.0f} to {high:.0f}%)", va="center", fontsize=10)
    ax.axvline(50, color=MUTED, lw=1)
    ax.set_yticks(range(len(games)), [f"{g['a']} at {g['h']}" for g in games])
    ax.set(xlim=(0, 100), ylim=(-.7, len(games) - .3), xlabel="Home team's win chance")
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="x")
    title(ax, f"Each team's next game, as of {players['made'][:10]}",
          "Bars: 80% likely range, from how sure we are of each player's level.")
    return fig

upcoming_games()
plt.show()
```

</details>

The code draws the games coming up when you run it. The picture is from 2 January 2027.

**How to read a win chance**

- **56% means** that of 100 games like this one, the home team wins about 56 and loses
  about 44. A favourite that loses doesn't make the model wrong.
- **A range that crosses 50%** means the model can't really tell who the favourite is.
- **The real range is wider.** The bars only cover how good the players are. They leave
  out late injury news and everything else the model doesn't know.

## What affects a prediction?

Every input pushes a prediction towards one team or the other. These are its SHAP
values, in log-odds: near 50%, a push of 0.1 is about 2.5 points.

### One game

Denver at Golden State on 25 December 2026, as it stood at tip-off.

<p align="center"><img src="images/shap-one-game.png" width="820" alt="Arrows for the 12 inputs with the biggest impact on Denver at Golden State. Golden State 46 percent, Denver 54 percent. The players available and the Elo difference push most, both for Denver." /></p>

<details>
<summary><b>Code for this picture</b></summary>

```python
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
          "The 12 inputs with the biggest impact.")
    return fig

shap_one_game()
plt.show()
```

</details>

### A whole season

The files have the 12 biggest pushes of each game. In the next two pictures a
smaller one is left out, which changes little.

<p align="center"><img src="images/feature-importance.png" width="820" alt="Bar chart of the average push of the ten biggest inputs. Players available 0.54, scoring margin 0.18, Elo difference 0.16, and the rest 0.08 or less." /></p>

<details>
<summary><b>Code for this picture</b></summary>

```python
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

feature_importance()
plt.show()
```

</details>

<p align="center"><img src="images/shap-all-games.png" width="820" alt="One dot for each game and input in 2025-26. Better available players, a better margin and a higher Elo push towards the home team. Back-to-backs push a little against the team that plays one." /></p>

<details>
<summary><b>Code for this picture</b></summary>

```python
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

shap_all_games()
plt.show()
```

</details>

## Use the predictions

One file per season, updated seven times a day from October to June. The games of
26 December 2026:

| date | away | home | home win chance | helps the home team most | helps the visitors most |
|:---|:---|:---|:---|:---|:---|
| 2026-12-26 | POR | WAS | 25.2% | Home back-to-back (+0.04) | Players available, difference (points) (-0.77) |
| 2026-12-26 | CHA | ATL | 73.9% | Players available, difference (points) (+0.46) | Away back-to-back (-0.05) |
| 2026-12-26 | IND | UTA | 52.6% | Players available, difference (points) (+0.12) | Scoring margin difference (-0.20) |
| 2026-12-26 | NOP | BKN | 48.8% | Scoring margin difference (+0.06) | Players available, difference (points) (-0.37) |
| 2026-12-26 | TOR | ORL | 58.5% | Players available, difference (points) (+0.15) | Home minutes unavailable (-0.13) |
| 2026-12-26 | DET | CHI | 48.3% | Availability advantage (minutes) (+0.04) | Elo difference (incl. 40 for home) (-0.18) |
| 2026-12-26 | PHX | DAL | 52.7% | Scoring margin difference (+0.12) | Players available, difference (points) (-0.20) |
| 2026-12-26 | MEM | LAC | 28.1% | Home back-to-back (+0.04) | Players available, difference (points) (-0.69) |

<details>
<summary><b>Code for this table</b></summary>

```python
# pip install pandas requests tabulate
import pandas as pd, requests

url = "https://josedv82.github.io/NBA_Schedule_XGBoost_Classifier/app/win-chance-2026.json"
feed = requests.get(url).json()
names = [f[0] for f in feed["factors"]]

# x has the 12 inputs with the biggest impact, from the biggest push for the
# home team to the biggest push for the visitors: [input, value, push]
games = pd.DataFrame([
    {"date": g["d"], "away": g["a"], "home": g["h"], "home win chance": f"{g['p']:.1%}",
     "helps the home team most": f"{names[g['x'][0][0]]} ({g['x'][0][2]:+.2f})",
     "helps the visitors most": f"{names[g['x'][-1][0]]} ({g['x'][-1][2]:+.2f})"}
    for g in feed["games"] if g["d"] == "2026-12-26"])
print(games.to_markdown(index=False))
```

</details>

<details>
<summary><b>All 12 pushes of each game, one column for each input</b></summary>

```python
# after the code above
pd.DataFrame([
    {"date": g["d"], "away": g["a"], "home": g["h"], "home win chance": g["p"],
     **{names[i]: push for i, value, push in g["x"]}}
    for g in feed["games"] if g["d"] == "2026-12-26"
]).fillna("")
```

</details>

Above 0 helps the home team, below 0 the visitors. The file has the games played
and each team's next one. A prediction stays as it was once the game starts. If a
team has not sent its injury report yet, the model uses the list from its last game.

## How it works

1. **A first estimate** from four things: how strong the teams are (Elo), how good
   the available players are, how much they win by, and who plays the second night
   of a back-to-back. This is a logistic regression.
2. **250 small corrections** from 45 inputs: XGBoost, trees of one or two
   questions. In most games they change the first estimate by less than 3 points.

How good a player is comes from his box scores and from how his team's games went
when he played, see [players.py](players.py). The app shows it as a score from 40
to 99, where 75 is an average player, with a likely range.

So a star who is out counts for more than a bench player with the same minutes.

## One model

The trained model is saved here, one file per season:
[`docs/app/model-2026.json`](docs/app/model-2026.json). The app and the glasses app
both use it. It is trained once, on the seasons before, and then only read. The
first estimate is inside the same file.

Two more files let the app work with the model itself:

- `steps-2026.json` has the first estimate and the 250 small trees as plain
  numbers, and the 46 inputs of every game. It is behind
  [Step by step](https://josedv82.github.io/NBA-Game-Density-App/web/?view=game&win=steps).
- `players-2026.json` has the players of each team's next game, with their scores
  and usual minutes. It is behind
  [What if](https://josedv82.github.io/NBA-Game-Density-App/web/?view=game&win=whatif).

The formats are described in `read_trees`, `save_steps` and `save_players` in
`generate_predictions.py`.

## Run it

```sh
pip install -r requirements-app.txt
python generate_predictions.py --fresh
python check_feed.py
```

To draw the pictures of this page again, banner included:

```sh
pip install matplotlib
python make_visuals.py
```

## What it can't do

- It doesn't know about matchups or a coach's plans.
- Box scores miss most of what a player does on defence, so good defenders can
  score too low.
- Its Elo carries over from last season. The Elo in the app starts again every
  October, so the two are about 80 points apart.
- Travel is a straight line from arena to arena.

## More

- [VARIABLES.md](VARIABLES.md): the 46 inputs in plain words
- [make_visuals.py](make_visuals.py): draws the pictures of this page
- `NBA_Schedule_xgboost.ipynb` and `Airball_Download.Rmd` are the old 2021
  version. Don't use their numbers

The schedule comes from [airball](https://github.com/josedv82/airball), the
injury reports from [airball_api](https://github.com/josedv82/airball_api). You
can see the predictions in
[NBA Schedule Density](https://josedv82.github.io/NBA-Game-Density-App/web/).
MIT licence.
