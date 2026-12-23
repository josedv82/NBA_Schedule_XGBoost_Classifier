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

## Status

Pipeline rebuilt on airball 2.0.0 (December 2026). The old notebook
(`NBA_Schedule_xgboost.ipynb`, h2o, frozen Dropbox data, random
split) and `Airball_Download.Rmd` are kept for reference and marked
superseded; do not use their numbers. Held-out results will be
added here once the pipeline has run end to end on real data. Until
then, any metric in this repo's history should be treated as
unverified.

## Part of a suite

- [airball](https://github.com/josedv82/airball) — the R package
  that builds the schedule features.
- [airball_api](https://github.com/josedv82/airball_api) — the same
  metrics over HTTP.
- [Road Trip Report](https://josedv82.github.io/road-trip-report/)
  — what a team's next two weeks actually look like.
