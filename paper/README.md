# What a back-to-back costs an NBA team

The paper ([paper.pdf](paper.pdf)) and everything needed to check it.

## Run it

```bash
pip install -r requirements.txt
python analysis.py      # results/results.json, about a minute
python tired_team.py    # results/tired.json, a few seconds
python model_report.py  # results/model.json and forecasts.csv.gz, about a minute
python injuries.py      # results/injuries.json, a few seconds
python check.py         # compares 470 printed numbers with them
python figures.py       # figures/figure1.jsx to figure15.jsx
cd figures && npm install && node draw.mjs      # the same figures as SVG
```

`check.py` ends with "Every number matches." With other library versions the
last digit of a forecast can move, because XGBoost is not identical across
versions.

## Files

| File | What it does |
|---|---|
| `data/games.csv.gz` | 10,684 played games, October 2018 to 23 December 2026 |
| `data/player_games.csv.gz` | 193,453 player-games, December 2018 to December 2026, for the injury section |
| `data/team_games.csv.gz` | 21,286 team box scores, for what changes when a team is tired |
| `paper.md` | The text of the paper |
| `analysis.py` | The cost in points, travel, the one question, the two teams, the density score |
| `tired_team.py` | The box score on tired nights, the cost season by season and asked in other ways |
| `model_report.py` | How the forecast model does, what it leans on, the worked example, other settings |
| `results/forecasts.csv.gz` | Every forecast in the paper, 8,229 games |
| `injuries.py` | The injury section |
| `check.py` | The printed numbers next to the calculated ones |
| `figures.py` | Fills the fifteen figures with the numbers in `results/` |
| `figures/` | The figures as JSX, which the online paper uses, and as SVG, which the PDF uses |
| `density_weights.py` | How the density weights were moved toward the results |
| `schedule.py` | Rest, trips and the density formula of the NBA Schedule Density app |
| `forecast_inputs.py` | The 45 inputs of the win-chance model in this repo |
| `who_played.py` | Which regular players missed each game, from the box scores |
| `injury_table.py` | Optional: makes `data/player_games.csv.gz` again |
| `build_data.py` | Optional: makes `data/games.csv.gz` again from the raw files |
| `team_games.py` | Optional: makes `data/team_games.csv.gz` again from the raw files |

## The table of games

One row per game, from the home team's side. `_h` is the home team, `_a` the
visitor.

- `season` is the starting year: 2018 is 2018-19. `margin` is home minus visitor.
- `game_no`: which game of the team's season it is. Empty in the playoffs, like
  every schedule column below. Playoff games are only used in the forecasts.
- `rest_days`: calendar days between games, minus one. 0 is a back-to-back.
- `b2b`, `third_in_four`, `travelled`: 1 or 0. `km`: straight line from the last arena.
- `zones`: time zones crossed since the last game, positive is east.
- `density_original`, `density_current`, `density_to2024`: the 0 to 100 score with
  the weights set by judgement, the app's default, and the version made from
  2018-19 to 2023-24 only.
- `missing_gs`: average game score of every regular (15 minutes a game or more) who
  did not play, added up. Empty where the files have no box score.
- The other columns are the inputs of the win-chance model. `feature_names.py` in
  this repo explains each one.

## The table of player-games

One row per player and game he played in. Players are numbered, not named.

- `missed_next`: he missed his team's next game. `days_to_next`: days until he
  played again, 999 if he did not that season.
- `on_list`: the injury list had him as out for that next game, for any reason.
  `injury_listed`: the reason was a new injury, not illness, rest or management.
- `long_injury`: `injury_listed` and more than seven days until he played again.
- `usual_minutes`, `injuries_this_season`, `injuries_last_season`: known before the game.
- `minutes_1`, `minutes_7`, `minutes_28`: minutes played in the days before the game.
- `short_injuries_28`: listed injuries of up to seven days in the four weeks before.
  `long_injuries_28` and `other_absences_28`: longer ones, and games missed for
  any other reason. `same_part`: a long injury listed for the same body part as
  one of those short ones.
- `age`: in years, from public birth dates. Empty for a few players not found.
- Games in a team's last ten days of the season are left out, because a long
  absence cannot be seen there, and so is the last game before the break of March 2020.

## Build the tables again

```bash
git clone https://github.com/josedv82/airball_api
python build_data.py airball_api/data/cache
python team_games.py airball_api/data/cache

git clone https://github.com/sumitrodatta/bball-reference-datasets
git -C bball-reference-datasets checkout 2193619
python injury_table.py airball_api/data/cache bball-reference-datasets/Data
```

This needs airball_api 0.4.0 or later, which has one `injury_report_<season>.csv`
per season: for every team and game, the last version of the NBA's injury report.
The same table comes from the airball R package (2.1.0 or later) with
`nba_injury_report(season = 2025)`. Games after 23 December 2026 are left out.

## Choices worth knowing

- 125 games at neutral venues and 133 in which the home team played its first game
  are left out of the effect analysis.
- Every forecast is made from earlier seasons only. Tree settings and Elo
  constants are those of the published model.
- `density_weights.py` shows how far the weights were moved. The error is almost
  flat between a pull of 0.75 and 1.5, and 0.75 was used. The last step, from
  points to the app's 25 weights in steps of 0.5, was made by hand.
- The case studies are chosen in `cases()` by a rule: the season with the least
  favourable back-to-backs, and the team whose own back-to-back cost is furthest
  from the league's (largest t value of 30). Change the data and the teams can change.
- `confounders()` lists everything held equal in the case studies: Elo, average
  margin, streak, last ten games, the injury list, regulars who did not play,
  recent games, distance and altitude, on top of opponent, home court, rest and trip.
- Whether a player is a regular, and how good he is, comes from his whole season.
  That is fine for explaining a result and would not be for a forecast. The win
  chance model does not use `missing_gs`.
- "Out" means still out in the last version of the injury report for that game.
  Players with the G League team do not count as injured. A forecast made in the
  morning would have seen an earlier version.
