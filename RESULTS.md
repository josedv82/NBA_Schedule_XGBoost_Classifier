# The study

How much of an NBA result can the schedule explain? This page has the tests
behind the model. It was run on 26 December 2026.

This is the study model. The one in the app is close to it, with its own set of
inputs, and is scored over six seasons. See the [README](README.md).

## Setup

- 2018-19 to 2025-26, regular season and playoffs. It starts there because the
  injury reports do.
- One row per game, seen from the home team.
- Trained on 2018-19 to 2024-25 (8,909 games), tested on 2025-26 (1,322 games).
  Settings were chosen on 2024-25. The test season was used once, at the end.
- Win percentage, streak and Elo only use earlier games.

Team strength is an Elo rating that counts the size of the win and moves 25%
back to 1500 every summer. Players who are out are weighted by their minutes the
season before: Out counts 1, Doubtful 0.75, Questionable 0.5, Probable 0.25.

## What each piece adds

![Log loss and AUC of each version of the model](ablation.svg?v=3)

| Version | Log loss | Brier | AUC |
| --- | --- | --- | --- |
| Always the home team | 0.687 | 0.247 | 0.500 |
| Schedule only | 0.700 | 0.253 | 0.501 |
| Form only (Elo, win %, streak) | 0.614 | 0.212 | 0.716 |
| Schedule and form | 0.611 | 0.211 | 0.718 |
| Schedule, form and interactions | 0.611 | 0.212 | 0.717 |
| Everything, with who is out | 0.597 | 0.206 | 0.732 |
| Logistic regression, everything | 0.592 | 0.203 | 0.742 |

Lower log loss and Brier are better. An AUC of 0.5 is a coin flip.

- The schedule alone is a coin flip. On top of team strength it adds a little.
- Mixing schedule variables (rest with travel, density with travel, altitude)
  added nothing.
- Knowing who is out adds more than the whole schedule.
- A plain logistic regression does just as well, or a little better. What limits
  the model is what it knows, not the method.

## When it says 60%, is it 60%?

![Predicted against real home wins](calibration.svg?v=3)

Close. Games it put at 21% were won 21% of the time, games at 80% were won 81%
of the time. The biggest miss: games at 35% were won 40% of the time. Correcting
the numbers afterwards (Platt, isotonic) did not help, so they are left as they
are.

## What it leans on

![The 12 variables the model uses most](feature_importance.svg?v=3)

![SHAP values of every game in the test season](shap.svg?v=3)

Team strength first, who is out second, the schedule third.

## One game

![SHAP values of Dallas at Utah, 8 January 2026](shap_force.svg?v=4)

Dallas at Utah, 8 January 2026. The model gave Utah 50%. A low Elo and a
back-to-back pushed towards Dallas. Dallas had more players out, which was one
of the things pushing back. Utah won 116 to 114.

## Can it predict injuries?

Not well enough to use. Over 196,877 player games, the best model had an AUC of
0.704. Even in the group with the highest risk, only 29% were listed as injured in
the next seven days. Details in
[INJURY_FEASIBILITY.md](INJURY_FEASIBILITY.md).

## Limits

- Injury weights use last season's minutes. A player with a bigger role this
  year counts too little, and a rookie counts as 10 minutes a game.
- The injury reports start in December 2018. Games before that have no injury
  data.
- The first version of this repo (2021) counted the current game in the win
  percentage and split the games at random. Both make a model look better than
  it is, so its numbers and charts are gone.

`make_visuals.py` draws the charts from `results.json`, `make_shap.py` and
`make_shap_force.py` draw the SHAP ones. They need `matplotlib` and `shap`.
