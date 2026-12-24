# Schedule and travel: how much do they move NBA results?

A win-probability model built from schedule information, team
strength before tip-off, and who is listed as unavailable that
night. No player tracking, no betting lines, no box-score stats
from the game itself.

The point is not to beat the market. It is to measure how much of a
result the schedule can explain on its own, and to say so honestly
when the answer is "not much".

## Explore the predictions

Search every game from 2018-19 to 2026-27 (training seasons labelled in-sample, 2024-25 validation, 2025-26 held-out test), filter by team or date, and open a game to see the predicted probability, the actual result and which features pushed the prediction each way: [interactive site](https://josedv82.github.io/NBA_Schedule_XGBoost_Classifier/). Games not yet played are labelled Upcoming; for those, form and Elo are frozen at each team's last played game and injury availability is set to a typical value for both teams, because the status is not known yet.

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

![SHAP force plot, Knicks at 76ers](shap_force.svg?v=2)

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
(December 2026, results above, `results.json`). The old notebook
(`NBA_Schedule_xgboost.ipynb`, h2o, frozen Dropbox data, random
split) and `Airball_Download.Rmd` are kept for reference and marked
superseded; do not use their numbers.

## Part of a suite

- [airball](https://github.com/josedv82/airball) — the R package
  that builds the schedule features.
- [airball_api](https://github.com/josedv82/airball_api) — the same
  metrics over HTTP.
- [Road Trip Report](https://josedv82.github.io/road-trip-report/)
  — what a team's next two weeks actually look like.
