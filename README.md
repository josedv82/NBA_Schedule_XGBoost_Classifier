# NBA win chance

The home team's chance of winning, from what is known before tip-off: how good
both teams are, their schedule, who is out, and how good the players who are left
are. No betting lines and no tracking data.

<p><img src="images/win-chance.PNG" width="720" alt="Win chance card. Denver 57 percent, Golden State 43 percent, with arrows for the five things that moved the prediction most." /></p>

It started with one question: how much does the schedule decide who wins? On
its own, very little.

## How good is it?

<p><img src="images/track-record.PNG" width="820" alt="The model picked the winner in 66 percent of 7,776 games. Always picking the stronger team gets 63 percent. When it says 65 percent, the home team wins 65 percent of the time." /></p>

Each season is predicted by a model that has only seen the seasons before it.
Numbers of 25 December 2026. They are kept up to date in the app, under
[League, Model](https://josedv82.github.io/NBA-Game-Density-App/web/?view=league&tab=model).

## Use the predictions

One file per season, updated seven times a day from October to June:

```python
import pandas as pd, requests

url = "https://josedv82.github.io/NBA_Schedule_XGBoost_Classifier/app/win-chance-2026.json"
feed = requests.get(url).json()
names = [f[0] for f in feed["factors"]]

pd.DataFrame([
    {"date": g["d"], "away": g["a"], "home": g["h"], "home win chance": g["p"],
     **{names[i]: push for i, value, push in g["x"]}}
    for g in feed["games"] if g["d"] == "2026-12-26"
]).fillna("")
```

Each row is a game, and each column after the win chance is something that moved
it. Scroll the table sideways.

<table>
<tr><th nowrap>date</th><th nowrap>away</th><th nowrap>home</th><th nowrap>home win chance</th><th nowrap>Home back-to-back</th><th nowrap>Availability advantage (minutes)</th><th nowrap>Home minutes unavailable</th><th nowrap>Travel previous 14 days, difference (1,000 km)</th><th nowrap>Away win % before</th><th nowrap>Elo difference x availability advantage</th><th nowrap>Games previous 7 days, difference</th><th nowrap>Rest advantage x travel advantage</th><th nowrap>Away back-to-back</th><th nowrap>Scoring margin difference</th><th nowrap>Elo difference (incl. home advantage)</th><th nowrap>Players available, difference (points)</th><th nowrap>Home Elo (model)</th><th nowrap>Travel previous 7 days, difference (1,000 km)</th><th nowrap>Venue elevation (1,000 m)</th><th nowrap>Away Elo (model)</th><th nowrap>Home travel into game (1,000 km)</th></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>POR</td><td nowrap>WAS</td><td nowrap align="right">0.308</td><td nowrap align="right">0.0374</td><td nowrap align="right">0.0279</td><td nowrap align="right">0.0184</td><td nowrap align="right">0.0091</td><td nowrap align="right">0.0033</td><td nowrap align="right">0.0017</td><td nowrap align="right">-0.0036</td><td nowrap align="right">-0.0081</td><td nowrap align="right">-0.0465</td><td nowrap align="right">-0.2444</td><td nowrap align="right">-0.2720</td><td nowrap align="right">-0.6008</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>CHA</td><td nowrap>ATL</td><td nowrap align="right">0.639</td><td nowrap align="right">0.0374</td><td nowrap align="right">-0.1355</td><td nowrap align="right">0.0197</td><td nowrap align="right">-0.0264</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">-0.0036</td><td nowrap align="right">-0.0060</td><td nowrap align="right">-0.0465</td><td nowrap align="right">0.1929</td><td nowrap align="right">0.1313</td><td nowrap align="right">0.1278</td><td nowrap align="right">0.0121</td><td nowrap align="right">-0.0038</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>IND</td><td nowrap>UTA</td><td nowrap align="right">0.521</td><td nowrap align="right">0.0374</td><td nowrap align="right">0.0428</td><td nowrap align="right">0.0200</td><td nowrap align="right">-0.0067</td><td nowrap align="right">0.0033</td><td nowrap align="right"></td><td nowrap align="right">0.0131</td><td nowrap align="right">-0.0081</td><td nowrap align="right">-0.0465</td><td nowrap align="right">-0.1979</td><td nowrap align="right">-0.1320</td><td nowrap align="right">0.0820</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">0.0109</td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>NOP</td><td nowrap>BKN</td><td nowrap align="right">0.614</td><td nowrap align="right">0.0374</td><td nowrap align="right">0.0283</td><td nowrap align="right">0.0192</td><td nowrap align="right">0.0091</td><td nowrap align="right">0.0031</td><td nowrap align="right"></td><td nowrap align="right">-0.0045</td><td nowrap align="right">-0.0081</td><td nowrap align="right">-0.0465</td><td nowrap align="right">0.0585</td><td nowrap align="right">-0.0059</td><td nowrap align="right">0.1186</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">-0.0097</td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>TOR</td><td nowrap>ORL</td><td nowrap align="right">0.616</td><td nowrap align="right">0.0374</td><td nowrap align="right">0.0246</td><td nowrap align="right">-0.1430</td><td nowrap align="right">0.0071</td><td nowrap align="right">-0.0053</td><td nowrap align="right"></td><td nowrap align="right">0.0114</td><td nowrap align="right">-0.0067</td><td nowrap align="right">-0.0465</td><td nowrap align="right">0.0441</td><td nowrap align="right">0.0524</td><td nowrap align="right">0.2339</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">-0.0060</td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>DET</td><td nowrap>CHI</td><td nowrap align="right">0.485</td><td nowrap align="right">0.0374</td><td nowrap align="right">-0.0908</td><td nowrap align="right">0.0146</td><td nowrap align="right">-0.0264</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">0.0131</td><td nowrap align="right">-0.0062</td><td nowrap align="right">-0.0465</td><td nowrap align="right">-0.1665</td><td nowrap align="right">-0.1817</td><td nowrap align="right">0.1330</td><td nowrap align="right"></td><td nowrap align="right">-0.0038</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">-0.0043</td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>PHX</td><td nowrap>DAL</td><td nowrap align="right">0.570</td><td nowrap align="right">0.0374</td><td nowrap align="right">-0.0106</td><td nowrap align="right">0.0146</td><td nowrap align="right">-0.0143</td><td nowrap align="right">0.0037</td><td nowrap align="right"></td><td nowrap align="right">0.0131</td><td nowrap align="right">-0.0081</td><td nowrap align="right">-0.0465</td><td nowrap align="right">0.1185</td><td nowrap align="right">-0.0542</td><td nowrap align="right">-0.0318</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">-0.0044</td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>MEM</td><td nowrap>LAC</td><td nowrap align="right">0.351</td><td nowrap align="right">0.0374</td><td nowrap align="right">-0.0106</td><td nowrap align="right">0.0127</td><td nowrap align="right">-0.0143</td><td nowrap align="right">0.0079</td><td nowrap align="right"></td><td nowrap align="right">-0.0033</td><td nowrap align="right">-0.0081</td><td nowrap align="right">-0.0465</td><td nowrap align="right">-0.4034</td><td nowrap align="right">0.0083</td><td nowrap align="right">-0.4647</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">0.0018</td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
</table>

Above 0 helps the home team, below 0 the visitors. An empty cell was not among
the 12 that moved that game most. The file has the games played and each team's
next one. A prediction stays as it was once the game starts. If a team has not
sent its injury report yet, the model uses the list from its last game.

## How it works

1. **A first estimate** from four things: how strong the teams are (Elo), how good
   the available players are, how much they win by, and who plays the second night
   of a back-to-back. This is a logistic regression.
2. **250 small corrections** from 45 inputs: XGBoost, trees of one or two
   questions. In most games they move the first estimate by less than 3 points.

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

## What it can't do

- It doesn't know about matchups or a coach's plans.
- Box scores miss most of what a player does on defence, so good defenders can
  score too low.
- Its Elo carries over from last season. The Elo in the app starts again every
  October, so the two are about 80 points apart.
- Travel is a straight line from arena to arena.

## More

- [VARIABLES.md](VARIABLES.md): the 46 inputs in plain words
- `NBA_Schedule_xgboost.ipynb` and `Airball_Download.Rmd` are the old 2021
  version. Don't use their numbers

The schedule comes from [airball](https://github.com/josedv82/airball), the
injury reports from [airball_api](https://github.com/josedv82/airball_api). You
can see the predictions in
[NBA Schedule Density](https://josedv82.github.io/NBA-Game-Density-App/web/).
MIT licence.
