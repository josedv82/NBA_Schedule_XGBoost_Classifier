# Schedule and travel: how much do they move NBA results?

A win-probability model built from schedule information, team
strength before tip-off, and who is listed as unavailable that
night. No player tracking, no betting lines, no box-score stats
from the game itself.

The point is not to beat the market. It is to measure how much of a
result the schedule can explain on its own, and to say so honestly
when the answer is "not much".

## Where the predictions show

In the main app, [NBA Schedule Density](https://josedv82.github.io/NBA-Game-Density-App/web/):
the Game screen's Win chance card (each team's next game and games
already played, never a later game) with the 12 largest SHAP arrows,
highest first, and League, Model for the track record and calibration.
This repo's old search site is gone; its address forwards to League,
Model. One naming trap: this model's Elo carries over from
last season, while the Elo in the
app's Game comparison restarts at 1500 every season, so the arrows say
"Home Elo (model)" and "Away Elo (model)" and the numbers differ,
typically by about 80 points. Both are right.

## App feed

The main app reads three small files from `docs/app/`:
`win-chance-2025.json`, `win-chance-2026.json` and `model-card.json`.
Each season file holds played games and each team's next game only, with
the home team's win chance, whether both teams had filed their injury
report, and the 12 largest SHAP contributions. Once a game starts, its
prediction is frozen and never rewritten. All-Star and exhibition games
are left out.

```bash
pip install -r requirements-app.txt
python generate_predictions.py --fresh  # current season again
python check_feed.py                    # stops if the files look wrong
```

This model is close to the one in Results, with its own small set of
inputs. It has 250 trees, and every season is predicted by a model that
has only seen the seasons before it. Six seasons that way, 2020-21 to
2025-26: it picked the winner in 66% of 7,776 games. Always picking the
team with the higher Elo gets 63%, always the home team 55%.

Who is out comes from `/v1/injuries` of
[airball_api](https://github.com/josedv82/airball_api): the last version
of the NBA's report for each game, so a player who was questionable in
the morning and played at night does not count as out. When a team has
not filed yet, the model takes the list of its last game. Tested on the
same games, that is better than assuming a usual number of absences (log
loss 0.628 against 0.636; with the game's own report it is 0.623).

A scheduled workflow (`.github/workflows/win-chance.yml`) runs this seven
times a day from October to June, more often towards tip-off because
teams keep changing the report, commits `docs/app/` and publishes the
site. Pages must use GitHub Actions as its source for those updates to go
live, because a push made by a workflow does not rebuild a branch site.

## Data

Features come from [airball](https://github.com/josedv82/airball)
2.0.0, which builds them from the official schedule: arena-to-arena
travel, rest in calendar days and hours, signed time-zone shift,
games in the previous 7 and 14 days, back-to-backs, 3-in-4 and
4-in-6 stretches, cumulative travel, venue elevation. Opponent
features are already in there as advantage columns (our rest minus
theirs, and so on).

```r
# in R, once: remotes::install_github("josedv82/airball")
#              install.packages("hoopR")
source("prepare_data.R")   # writes airball_features.csv
```

```bash
pip install -r requirements.txt
python prepare_injuries.py # injury availability, 2018-19 onwards
python train_model.py      # holds out the last season as the test set
```

Strength is a rolling Elo (margin-of-victory weighted, ratings
regress 25% toward 1500 each season) plus win % and streak, all
from games before tip-off. Elo constants (K=10, home advantage 40)
were chosen on the validation season, 2024-25, not the test season.

Injuries come from the official game-day reports. Each listed
player is weighted by minutes per game the previous season, so a
star out counts more than a bench player out; status weights are
Out 1, Doubtful 0.75, Questionable 0.5, Probable 0.25. Only the
latest report published for that game day is used. How long a
player stayed out afterwards is never read, because nobody knew
that at tip-off.

## Variable names

Plots and the site use plain names. Code and data files keep the
original column names; the mapping lives in `feature_names.py`
(and, for the site, in the page itself). Differences are home
minus away unless the meaning says otherwise. The first block is
the model scored in Results; the second is the site model, which
uses home, away and difference versions of the same ideas.

<details>
<summary>Full variable list: code name, plain name, meaning</summary>

| Code name | Plain name | Meaning |
|---|---|---|
| `elo_diff` | Elo difference | Home Elo plus home advantage, minus away Elo, before tip-off. |
| `elo_home` | Home Elo (model) | Home team's model Elo before tip-off; carries over from last season, unlike the app comparison Elo, which restarts each season. |
| `win_pct_before` | Win % before | Home team's win percentage this season, before this game. |
| `opp_win_pct_before` | Opponent win % before | Away team's win percentage this season, before this game. |
| `streak_before` | Streak before | Home team's streak: positive is wins in a row, negative losses. |
| `opp_streak_before` | Opponent streak before | Away team's streak, same sign rule. |
| `out_mpg_diff` | Minutes out, difference | Away minutes unavailable minus home; positive favours the home team. |
| `key_out_diff` | Key players out, difference | Largest single absence, away minus home, minutes-weighted. |
| `home_out_mpg` | Home minutes out | Usual minutes of home players listed unavailable, weighted by status. |
| `away_out_mpg` | Away minutes out | Same, for the away team. |
| `Rest` | Rest (days) | Home team's calendar days off before this game; 0 is a back-to-back. |
| `rest_advantage_days` | Rest advantage (days) | Home rest days minus away rest days. |
| `hours_since_prev_tipoff` | Hours since previous tip-off | Hours since the home team's previous tip-off. |
| `Distance_km` | Travel into game (km) | Home team's travel from its previous venue to this one. |
| `travel_advantage_km` | Travel advantage (km) | Away travel into the game minus home travel; positive means the away team travelled further. |
| `Shift (hrs)` | Time-zone shift (hrs) | Home team's signed time-zone shift since its previous game; positive is eastward. |
| `tz_advantage_hours` | Time-zone advantage (hrs) | Time-zone shift advantage relative to the opponent, in hours. |
| `games_in_prev_7d_incl` | Games, previous 7d | Home games in the previous 7 days, this game included. |
| `games_in_prev_14d_incl` | Games, previous 14d | Home games in the previous 14 days, this game included. |
| `back_to_backs_in_prev_14d` | Back-to-backs, previous 14d | Home back-to-backs in the previous 14 days. |
| `is_back_to_back` | Back-to-back | 1 if the home team played yesterday. |
| `is_three_in_four` | 3-in-4 | 1 if this is the home team's third game in four days. |
| `is_four_in_six` | 4-in-6 | 1 if this is the home team's fourth game in six days. |
| `cumulative_travel_km_7d` | Travel, previous 7d (km) | Home travel over the previous 7 days. |
| `cumulative_travel_km_14d` | Travel, previous 14d (km) | Home travel over the previous 14 days. |
| `venue_elevation_m` | Venue elevation (m) | Elevation of the arena. |
| `elevation_change_m` | Elevation change (m) | Change in elevation from the home team's previous venue. |
| `is_high_altitude_venue` | High-altitude venue | 1 if the venue is at high altitude (Denver, Utah). |
| `rest_deficit_x_travel` | Rest deficit x travel | Rest disadvantage (only when negative) multiplied by travel into the game. |
| `eastward_shift` | Eastward shift (hrs) | Eastward part of the home time-zone shift, else 0. |
| `westward_shift` | Westward shift (hrs) | Westward part of the home time-zone shift, else 0. |
| `altitude_x_rest_deficit` | Altitude x rest deficit | Venue elevation multiplied by rest disadvantage. |
| `density_x_travel` | Density x travel | Games in the previous 7 days multiplied by travel in that week. |
| `b2b_x_travel` | Back-to-back x travel | Travel into the game, counted only on a back-to-back. |
| `rest_days_home` | Home rest (days) | Home team's calendar days off before this game. |
| `rest_days_away` | Away rest (days) | Away team's calendar days off before this game. |
| `back_to_back_home` | Home back-to-back | 1 if the home team played yesterday. |
| `back_to_back_away` | Away back-to-back | 1 if the away team played yesterday. |
| `travel_1000km_home` | Home travel into game (1,000 km) | Home travel into the game, in thousands of km. |
| `travel_1000km_away` | Away travel into game (1,000 km) | Away travel into the game, in thousands of km. |
| `travel_advantage_1000km` | Travel advantage (1,000 km) | Away travel minus home travel, in thousands of km. |
| `tz_change_home` | Home time-zone change (hrs) | Home signed time-zone change since its previous game; positive is eastward. |
| `tz_change_away` | Away time-zone change (hrs) | Away signed time-zone change since its previous game. |
| `games_prev7_diff` | Games previous 7 days, difference | Games in the previous 7 days, home minus away. |
| `games_prev14_diff` | Games previous 14 days, difference | Games in the previous 14 days, home minus away. |
| `b2b_prev14_diff` | Back-to-backs previous 14 days, difference | Back-to-backs in the previous 14 days, home minus away. |
| `cum_travel_7d_diff_1000km` | Travel previous 7 days, difference (1,000 km) | Travel in the previous 7 days, home minus away, in thousands of km. |
| `cum_travel_14d_diff_1000km` | Travel previous 14 days, difference (1,000 km) | Travel in the previous 14 days, home minus away, in thousands of km. |
| `three_in_four_home` | Home 3-in-4 | 1 if this is the home team's third game in four days. |
| `three_in_four_away` | Away 3-in-4 | 1 if this is the away team's third game in four days. |
| `four_in_six_home` | Home 4-in-6 | 1 if this is the home team's fourth game in six days. |
| `four_in_six_away` | Away 4-in-6 | 1 if this is the away team's fourth game in six days. |
| `venue_elevation_1000m` | Venue elevation (1,000 m) | Arena elevation, in thousands of metres. |
| `elevation_change_home_1000m` | Home elevation change (1,000 m) | Home elevation change from its previous venue, in thousands of metres. |
| `elevation_change_away_1000m` | Away elevation change (1,000 m) | Away elevation change from its previous venue, in thousands of metres. |
| `high_altitude_venue` | High-altitude venue | 1 if the venue is at high altitude (Denver, Utah). |
| `neutral_site` | Neutral site | 1 if the game is at a neutral venue. |
| `win_pct_before_home` | Home win % before | Home win percentage this season, before this game. |
| `win_pct_before_away` | Away win % before | Away win percentage this season, before this game. |
| `win_pct_diff` | Win % difference | Win percentage, home minus away. |
| `streak_home` | Home streak | Home streak: positive is wins in a row, negative losses. |
| `streak_away` | Away streak | Away streak, same sign rule. |
| `streak_diff` | Streak difference | Streak, home minus away. |
| `last10_win_pct_diff` | Last-10 win % difference | Win percentage over the last 10 games, home minus away. |
| `margin_per_game_diff` | Scoring margin difference | Average scoring margin per game this season, home minus away. |
| `elo_away` | Away Elo (model) | Away team's model Elo before tip-off; carries over from last season, unlike the app comparison Elo, which restarts each season. |
| `elo_diff_home_adj` | Elo difference (incl. home advantage) | Home Elo plus home advantage, minus away Elo. |
| `out_mpg_home` | Home minutes unavailable | Usual minutes of home players listed out. |
| `out_mpg_away` | Away minutes unavailable | Usual minutes of away players listed out. |
| `injury_advantage_mpg` | Availability advantage (minutes) | Away minutes unavailable minus home; positive favours the home team. |
| `out_count_diff` | Players out, difference | Players listed out, away minus home. |
| `elo_diff_x_rest_adv` | Elo difference x rest advantage | Elo difference multiplied by rest advantage. |
| `win_pct_diff_x_rest_adv` | Win % difference x rest advantage | Win % difference multiplied by rest advantage. |
| `elo_diff_x_injury_adv` | Elo difference x availability advantage | Elo difference multiplied by availability advantage. |
| `rest_adv_x_travel_adv` | Rest advantage x travel advantage | Rest advantage multiplied by travel advantage. |
| `win_pct_diff_x_streak_diff` | Win % difference x streak difference | Win % difference multiplied by streak difference. |

</details>

## How the validation works

Three things matter here, and the first version of this repo got
all three wrong. Worth being plain about that:

1. **No leakage.** Win percentage and streak are computed from games
   before the current one only. The 2021 version included the
   current game in win %, which hands the model part of the answer.
   Score columns (`score_for`, `margin`, `result`, `W/L`) are the
   label source and are never features.
2. **Time-based split.** Train on earlier seasons, test on the last
   one. A random split puts future games in training, and puts both
   rows of the same game on opposite sides of the split.
3. **One row per game**, from the home team's perspective, for the
   same reason.

The season before the test season is validation: Elo constants,
XGBoost tuning (depth, learning rate, trees) and calibration are
chosen there. The test season is touched once, at the end.

The model has to beat two baselines before it means anything:
always picking the home team at the training home-win rate, and a
plain logistic regression on the same features. Results are log
loss, Brier score and AUC on the held-out season, plus a calibration
table: when the model says 60%, does the home team actually win
about 60% of the time? A probability that is not calibrated is just
a ranking with decimals.

## Limitations

- Schedule is a small part of why teams win. Talent and matchups
  matter more and are not in here; availability is in here only as
  who is listed unavailable before tip-off, weighted by usual
  minutes. Expect modest numbers.
- Elo and form know nothing about trades mid-season beyond results
  since. Injury weighting uses last season's minutes, so a player
  whose role grew this year is underweighted, and rookies get a
  flat bench assumption of 10 minutes a game.
- The injury archive starts in December 2018. Earlier games that
  season have the injury feature missing, not zero.
- Travel is arena-to-arena great-circle distance. It is a load
  proxy, not the flight the team actually took.
- Historical features start in 2018-19, where the schedule source
  starts. The old 20-season dataset is gone and not coming back;
  that is the trade for data that can be regenerated.

## Results

Run on real data, 24 December 2026. Features built season by
season with `prepare_data.R` (airball on hoopR history):
2018-19 to 2025-26, regular season and playoffs. Train on
2018-19 to 2024-25 (9,002 games), validate on 2024-25, test on
2025-26 (1,352 games). One row per game, home perspective.
Adding 2018-19 is the extra season; earlier than that the injury
archive does not exist, so the model starts where its inputs do.

Ablation first, because it answers the question this repo asks.
Same split, same tuning, features removed:

| variant | log loss | Brier | AUC |
|---|---|---|---|
| always home (train rate) | 0.686 | 0.247 | 0.500 |
| schedule only | 0.691 | 0.249 | 0.522 |
| form only (Elo, win %, streak) | 0.609 | 0.210 | 0.721 |
| schedule + form | 0.606 | 0.209 | 0.724 |
| schedule + form + interactions | 0.606 | 0.209 | 0.724 |
| full: + injury availability | 0.594 | 0.204 | 0.739 |
| logistic regression, full features | 0.594 | 0.204 | 0.738 |

![What each piece adds](ablation.svg?v=2)

Read that plainly. Schedule on its own is barely better than a
coin flip and worse than always picking the home team on log
loss. It adds a little on top of team strength. The interactions
(rest deficit times travel, eastward shift, altitude, density)
added nothing measurable. Injury availability is the one addition
that earned its place: 0.606 to 0.594 log loss. Knowing who is
out matters more than knowing who flew where, which will surprise
nobody who has worked a bench.

Elo did what it was supposed to do. The previous run, win % and
streak only, was 0.624 log loss and 0.702 AUC on the same test
season. Form with Elo is 0.609 and 0.721 before schedule or
injuries enter.

Calibration of the full model is close: games put at 21% went to
the home team 20% of the time, at 79% predicted, 82% actual, the
middle within a few points. Platt and isotonic calibration, fit
on the validation season, did not improve the test season
(0.594 and 0.609), so the raw probabilities stand.

![Calibration, full model](calibration.svg?v=2)

When the model says 60%, the home team wins about 60% of the
time. That is the minimum bar for calling these probabilities. A plain
logistic regression matches XGBoost here; the ceiling is the
features, not the algorithm.

![What the model leans on](feature_importance.svg?v=2)

Team strength first, who is out second, schedule third. The
SHAP plot says the same thing game by game: a big Elo gap moves
the probability a long way, a rest edge moves it a little, and
travel into the game barely moves it at all.

![SHAP, full model](shap.svg?v=2)

One game, to see the pushes directly. New York Knicks at
Philadelphia 76ers, 11 February 2026: the model said 49% home,
a coin flip, and Philadelphia lost 89-138. The Elo gap and a
heavy travel week pushed toward New York; the travel advantage
column and who was out pushed back. That is most games in this
model: strength first, availability second, schedule a nudge.

![SHAP force plot, Knicks at 76ers](shap_force.svg?v=3)

Visuals are regenerated from `results.json` by `make_visuals.py`,
and the SHAP plots by `make_shap.py` and `make_shap_force.py`,
which refit the full model on the same split. The old SHAP force
plot came from the 2021 model with the leakage in it, so it is
gone; this one is the current model.

## Injury prediction: feasibility test

We tested whether schedule load predicts a new injury listing
in the next 7 days (196,877 player-games, 2018-19 to 2025-26,
test season 2025-26). Full model AUC 0.704, load alone 0.642,
prior listings alone 0.672. Prior listings carry most of it;
minutes matter more than flights. Even the highest-risk decile
was listed only 29% of the time.

Verdict: risk stratification at best, not prediction. It is not
shipped as a feature. Detail in
[INJURY_FEASIBILITY.md](INJURY_FEASIBILITY.md).

## Status

Pipeline rebuilt on airball 2.0.0 and run end to end on real data
(December 2026, results above, `results.json`). The app's model reads
the injury reports of airball_api 0.4.0. The old notebook
(`NBA_Schedule_xgboost.ipynb`, h2o, frozen Dropbox data, random
split) and `Airball_Download.Rmd` are kept for reference and marked
superseded; do not use their numbers.

## Part of a suite

- [airball](https://github.com/josedv82/airball) — the R package
  that builds the schedule features.
- [airball_api](https://github.com/josedv82/airball_api) — the same
  metrics over HTTP.
- [NBA Schedule Density](https://josedv82.github.io/NBA-Game-Density-App/web/)
  — the one app: schedule density, Team, Next stretch, Schedule
  luck, Just back and this model's win chance.

Jose Fernandez on X: [@the_hidden_game](https://x.com/the_hidden_game).
