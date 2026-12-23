# Schedule and travel: how much do they move NBA results?

A win-probability model built only from schedule information: rest,
travel, time-zone shift, game density, altitude, and each team's
form before tip-off. No player tracking, no betting lines, no
box-score stats from the game itself.

The point is not to beat the market. It is to measure how much of a
result the schedule can explain on its own, and to say so honestly
when the answer is "not much".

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
python train_model.py      # holds out the last season as the test set
```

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

The model has to beat two baselines before it means anything:
always picking the home team at the training home-win rate, and a
plain logistic regression on the same features. Results are log
loss, Brier score and AUC on the held-out season, plus a calibration
table: when the model says 60%, does the home team actually win
about 60% of the time? A probability that is not calibrated is just
a ranking with decimals.

## Limitations

- Schedule is a small part of why teams win. Talent, matchups and
  who is actually available that night matter more, and none of
  that is in here. Expect modest numbers.
- Team form before tip-off (win %, streak) is a crude strength
  measure. It does not know about trades or injuries.
- Travel is arena-to-arena great-circle distance. It is a load
  proxy, not the flight the team actually took.
- Historical features start in 2018-19, where the schedule source
  starts. The old 20-season dataset is gone and not coming back;
  that is the trade for data that can be regenerated.

## Results

Run on real data, 23 December 2026. Features pulled season by
season from the airball API (same tables `prepare_data.R` builds):
2019-20 to 2025-26, regular season and playoffs, 17,924 team-games.
Train on 2019-20 to 2024-25 (7,669 games), test on 2025-26
(1,352 games). One row per game, home perspective.

| model | log loss | Brier | AUC |
|---|---|---|---|
| always home (train rate) | 0.687 | 0.247 | 0.500 |
| logistic, same features | 0.654 | 0.231 | 0.651 |
| XGBoost | 0.624 | 0.217 | 0.702 |

Calibration is reasonable, slightly overconfident at the extremes:
games the model put at 24% actually went to the home team 29% of
the time; at 79% predicted, 78% actual. The middle is close
(55% predicted, 59% actual).

Read that honestly: most of the signal is team form before tip-off
(win % for and against were the two most important features by a
distance). The schedule features add something on top of the
baselines, but this is not evidence the schedule alone predicts
much. A schedule-only run with form removed is the obvious next
check, and it has not been done yet.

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
