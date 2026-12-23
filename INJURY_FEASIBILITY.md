# Can we predict injuries from schedule load? Feasibility test

Short answer: we can stratify risk. We cannot predict who gets
hurt, and this should not ship as a prediction feature.

## Setup

Player-game dataset, 2018-19 to 2025-26: 196,877 player-games
where the player played and was not already listed Out or
Doubtful in the previous week. Outcome: a new Out or Doubtful
listing (Injury/Illness, official game-day reports) within the
next 7 days. That happened after 9.9% of player-games overall,
11.9% in the test season. Note the outcome is a listing, not a
diagnosis: it includes illness and load-management absences
recorded under Injury/Illness, which is part of why the rate is
that high.

Features are known at the end of the index game: minutes that
night, last 7 and 14 days, minutes spike against the player's
own previous 28 days, games in 7/14, back-to-back, travel km
7/14, time-zone shift, rest days, altitude, and prior injury
listings before that date (spell count, days since last
listing). Nothing from after the index game is used. Age was
omitted; we do not have it reliably in these sources.

Time split: train to 2023-24 (146,871), validation 2024-25
(24,869, used to pick XGBoost depth/learning rate), test
2025-26 (25,137), touched once.

## Results, test season

| model | AUC | PR-AUC | Brier | top-decile lift |
|---|---|---|---|---|
| base rate | 0.500 | 0.119 | 0.105 | — |
| logistic, all features | 0.686 | 0.220 | 0.103 | 2.22x |
| XGBoost, all features | 0.704 | 0.241 | 0.099 | 2.42x |
| XGBoost, load only (no prior listings) | 0.642 | 0.192 | — | 1.69x |
| XGBoost, prior listings only | 0.672 | 0.209 | — | 2.18x |
| XGBoost, minutes only | 0.634 | 0.186 | — | 1.66x |

Calibration is reasonable: bottom decile predicted 2.3%,
actual 2.3%; top decile predicted 34%, actual 29%. The model
is a bit overconfident at the top, which is where it matters.

Group rates in the test season say the same thing without a
model: high-load player-games (4+ games in 7 days or 140+
minutes in 7 days) were followed by a listing 13.3% of the
time, low-load 7.4%. Players with any prior listing: 13.1%.
Players with none: 3.2%.

## Reading it plainly

Prior listings carry most of the signal. A player who has been
listed before is roughly four times as likely to be listed
again in the next week as one who never has. Load adds
something real but modest on top: load alone gets AUC 0.64,
and the travel/rest/altitude features are the weakest in the
model. Minutes matter more than flights.

Even the full model, at its most alarmed, is wrong about
seven times in ten (top decile 29% actual). That is useful for
deciding who gets extra recovery attention in a heavy week.
It is not a prediction to put in front of anyone as a number
attached to a named player, and it says nothing about
mechanism or tissue.

Verdict: stratify only. Do not ship as an injury-prediction
feature. If this is ever revisited, the missing inputs are the
ones that matter: training load, prior injury detail, strength
and neuromuscular status. Schedule data will not get there.

Scripts: `injury_feasibility_build.py` (dataset),
`injury_feasibility.py` (model), numbers in
`injury_feasibility_results.json`.
