# NBA win chance

The home team's chance of winning, from what is known before tip-off: how good
both teams are, their schedule, and who is out. No betting lines and no
tracking data.

<p><img src="images/win-chance.png" width="720" alt="Win chance card. Denver 65 percent, Golden State 35 percent, with arrows for the five things that moved the prediction most." /></p>

It started with one question: how much does the schedule decide who wins? On
its own, very little.

## How good is it?

<p><img src="images/track-record.png" width="820" alt="The model picked the winner in 66 percent of 7,776 games. Always picking the stronger team gets 63 percent. When it says 65 percent, the home team wins 64 percent of the time." /></p>

Each season is predicted by a model that has only seen the seasons before it.
Numbers of 25 December 2026. They are kept up to date in the app, under
[League, Model](https://josedv82.github.io/NBA-Game-Density-App/web/?view=league&tab=model).

The full study, with every test, is in [RESULTS.md](RESULTS.md).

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
<tr><th nowrap>date</th><th nowrap>away</th><th nowrap>home</th><th nowrap>home win chance</th><th nowrap>Availability advantage (minutes)</th><th nowrap>Elo difference x availability advantage</th><th nowrap>Home minutes unavailable</th><th nowrap>Last-10 win % difference</th><th nowrap>Games previous 7 days, difference</th><th nowrap>Rest advantage x travel advantage</th><th nowrap>Away rest (days)</th><th nowrap>Win % difference</th><th nowrap>Home win % before</th><th nowrap>Home Elo (model)</th><th nowrap>Elo difference (incl. home advantage)</th><th nowrap>Scoring margin difference</th><th nowrap>Home rest (days)</th><th nowrap>Back-to-backs previous 14 days, difference</th><th nowrap>Away Elo (model)</th><th nowrap>Away minutes unavailable</th><th nowrap>Win % difference x streak difference</th><th nowrap>Travel previous 14 days, difference (1,000 km)</th><th nowrap>Home travel into game (1,000 km)</th></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>POR</td><td nowrap>WAS</td><td nowrap align="right">0.316</td><td nowrap align="right">0.0900</td><td nowrap align="right">0.0232</td><td nowrap align="right">0.0182</td><td nowrap align="right">0.0107</td><td nowrap align="right">-0.0114</td><td nowrap align="right">-0.0134</td><td nowrap align="right">-0.0136</td><td nowrap align="right">-0.0198</td><td nowrap align="right">-0.0549</td><td nowrap align="right">-0.0809</td><td nowrap align="right">-0.4572</td><td nowrap align="right">-0.4922</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>CHA</td><td nowrap>ATL</td><td nowrap align="right">0.665</td><td nowrap align="right">-0.2747</td><td nowrap align="right"></td><td nowrap align="right">0.0122</td><td nowrap align="right"></td><td nowrap align="right">-0.0121</td><td nowrap align="right">-0.0130</td><td nowrap align="right">-0.0181</td><td nowrap align="right">0.1096</td><td nowrap align="right">0.0159</td><td nowrap align="right">0.0542</td><td nowrap align="right">0.2160</td><td nowrap align="right">0.3784</td><td nowrap align="right">0.0098</td><td nowrap align="right">-0.0142</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>IND</td><td nowrap>UTA</td><td nowrap align="right">0.408</td><td nowrap align="right">0.0899</td><td nowrap align="right">0.0230</td><td nowrap align="right">0.0188</td><td nowrap align="right"></td><td nowrap align="right">0.0436</td><td nowrap align="right">-0.0155</td><td nowrap align="right">-0.0136</td><td nowrap align="right">-0.0198</td><td nowrap align="right">-0.0594</td><td nowrap align="right">-0.0830</td><td nowrap align="right">-0.2389</td><td nowrap align="right">-0.3593</td><td nowrap align="right"></td><td nowrap align="right">0.0260</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>NOP</td><td nowrap>BKN</td><td nowrap align="right">0.557</td><td nowrap align="right">0.0705</td><td nowrap align="right">-0.0136</td><td nowrap align="right">0.0235</td><td nowrap align="right"></td><td nowrap align="right">-0.0105</td><td nowrap align="right">-0.0155</td><td nowrap align="right">-0.0132</td><td nowrap align="right">-0.0338</td><td nowrap align="right">-0.0623</td><td nowrap align="right">-0.0699</td><td nowrap align="right">-0.0581</td><td nowrap align="right">0.1140</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">0.0674</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>TOR</td><td nowrap>ORL</td><td nowrap align="right">0.594</td><td nowrap align="right">0.0416</td><td nowrap align="right"></td><td nowrap align="right">-0.1680</td><td nowrap align="right"></td><td nowrap align="right">0.0436</td><td nowrap align="right">-0.0125</td><td nowrap align="right">-0.0136</td><td nowrap align="right">-0.0394</td><td nowrap align="right">0.0162</td><td nowrap align="right"></td><td nowrap align="right">0.0886</td><td nowrap align="right">0.0803</td><td nowrap align="right"></td><td nowrap align="right">0.0388</td><td nowrap align="right"></td><td nowrap align="right">0.0443</td><td nowrap align="right">0.0115</td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>DET</td><td nowrap>CHI</td><td nowrap align="right">0.358</td><td nowrap align="right">-0.1166</td><td nowrap align="right">-0.0437</td><td nowrap align="right">0.0219</td><td nowrap align="right"></td><td nowrap align="right">0.0436</td><td nowrap align="right">-0.0130</td><td nowrap align="right">-0.0157</td><td nowrap align="right">-0.0204</td><td nowrap align="right">0.0162</td><td nowrap align="right">-0.0878</td><td nowrap align="right">-0.2515</td><td nowrap align="right">-0.3128</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">-0.0147</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>PHX</td><td nowrap>DAL</td><td nowrap align="right">0.602</td><td nowrap align="right">-0.0357</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">0.0436</td><td nowrap align="right">-0.0130</td><td nowrap align="right">-0.0146</td><td nowrap align="right">-0.0333</td><td nowrap align="right">0.0162</td><td nowrap align="right"></td><td nowrap align="right">-0.0675</td><td nowrap align="right">0.3152</td><td nowrap align="right">0.0098</td><td nowrap align="right">-0.0133</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">-0.0067</td><td nowrap align="right">-0.0076</td></tr>
<tr><td nowrap>2026-12-26</td><td nowrap>MEM</td><td nowrap>LAC</td><td nowrap align="right">0.383</td><td nowrap align="right">-0.0515</td><td nowrap align="right"></td><td nowrap align="right">0.0240</td><td nowrap align="right"></td><td nowrap align="right">-0.0111</td><td nowrap align="right">-0.0103</td><td nowrap align="right">-0.0146</td><td nowrap align="right">-0.0279</td><td nowrap align="right">-0.0719</td><td nowrap align="right">-0.0649</td><td nowrap align="right">0.1205</td><td nowrap align="right">-0.5891</td><td nowrap align="right">0.0087</td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right"></td><td nowrap align="right">-0.0072</td><td nowrap align="right"></td></tr>
</table>

Above 0 helps the home team, below 0 the visitors. An empty cell was not among
the 12 that moved that game most. The file has the games played and each team's
next one. A prediction stays as it was once the game starts. If a team has not
sent its injury report yet, the model uses the list from its last game.

## One model

The trained model is saved here, one file per season:
[`docs/app/model-2026.json`](docs/app/model-2026.json). The app, the glasses app
and the scrolling page all use it. It is trained once, on the seasons before, and
then only read.

`steps-2026.json` has the same 250 small trees as plain numbers, and the 45
inputs of every game. The app uses it for the
[Step by step](https://josedv82.github.io/NBA-Game-Density-App/web/?view=game&win=steps)
chart. The format is described in `read_trees` and `save_steps` in
`generate_predictions.py`.

## Run it

The predictions in the app:

```sh
pip install -r requirements-app.txt
python generate_predictions.py --fresh
python check_feed.py
```

The study:

```sh
Rscript prepare_data.R        # schedule and results, needs airball and hoopR
pip install -r requirements.txt matplotlib
python prepare_injuries.py    # who was out
python train_model.py         # trains and tests, writes results.json
python make_visuals.py        # the charts
```

## What it can't do

- It doesn't know about matchups, trades or a coach's plans.
- Its Elo carries over from last season. The Elo in the app starts again every
  October, so the two are about 80 points apart.
- Travel is a straight line from arena to arena.

## More

- [RESULTS.md](RESULTS.md): how it was tested and what each piece adds
- [VARIABLES.md](VARIABLES.md): every variable in plain words
- [INJURY_FEASIBILITY.md](INJURY_FEASIBILITY.md): can the schedule predict
  injuries? Not well enough
- `NBA_Schedule_xgboost.ipynb` and `Airball_Download.Rmd` are the old 2021
  version. Don't use their numbers

The schedule comes from [airball](https://github.com/josedv82/airball), the
injury reports from [airball_api](https://github.com/josedv82/airball_api). You
can see the predictions in
[NBA Schedule Density](https://josedv82.github.io/NBA-Game-Density-App/web/).
MIT licence.
