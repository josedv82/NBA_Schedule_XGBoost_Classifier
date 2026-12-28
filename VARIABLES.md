# The 46 inputs

The names in the code and what they mean. The app uses the plain name. The same
list is in `feature_names.py`. A difference is home minus away, unless it says
otherwise.

The first estimate uses four of them: the Elo difference, the players available,
the scoring margin difference and the back-to-backs. The 250 small trees use all
of them except the players available.

## Team strength

| Code name | Plain name | Meaning |
|---|---|---|
| `win_pct_before_home` | Home win % before | Home win percentage this season, before this game. |
| `win_pct_before_away` | Away win % before | Away win percentage this season, before this game. |
| `win_pct_diff` | Win % difference | Win percentage, home minus away. |
| `streak_home` | Home streak | Home streak: positive is wins in a row, negative losses. |
| `streak_away` | Away streak | Away streak, same sign rule. |
| `streak_diff` | Streak difference | Streak, home minus away. |
| `last10_win_pct_diff` | Last-10 win % difference | Win percentage over the last 10 games, home minus away. |
| `margin_per_game_diff` | Scoring margin difference | Average scoring margin per game this season, home minus away. |
| `elo_home` | Home Elo (model) | Home team's model Elo before tip-off; carries over from last season, unlike the app comparison Elo, which restarts each season. |
| `elo_away` | Away Elo (model) | Away team's model Elo before tip-off; carries over from last season, unlike the app comparison Elo, which restarts each season. |
| `elo_diff_home_adj` | Elo difference (incl. home advantage) | Home Elo plus home advantage, minus away Elo. |
| `win_pct_diff_x_streak_diff` | Win % difference x streak difference | Win % difference multiplied by streak difference. |

## Who is out and who can play

| Code name | Plain name | Meaning |
|---|---|---|
| `out_mpg_home` | Home minutes unavailable | Usual minutes of home players listed out. |
| `out_mpg_away` | Away minutes unavailable | Usual minutes of away players listed out. |
| `injury_advantage_mpg` | Availability advantage (minutes) | Away minutes unavailable minus home; positive favours the home team. |
| `out_count_diff` | Players out, difference | Players listed out, away minus home. |
| `lineup_diff` | Players available, difference (points) | How good the available players are, home minus away, in points a game. Built from each player's box scores and from how his team's games went. |
| `elo_diff_x_injury_adv` | Elo difference x availability advantage | Elo difference multiplied by availability advantage. |

## Schedule

| Code name | Plain name | Meaning |
|---|---|---|
| `rest_advantage_days` | Rest advantage (days) | Home rest days minus away rest days. |
| `rest_days_home` | Home rest (days) | Home team's calendar days off before this game. |
| `rest_days_away` | Away rest (days) | Away team's calendar days off before this game. |
| `back_to_back_home` | Home back-to-back | 1 if the home team played yesterday. |
| `back_to_back_away` | Away back-to-back | 1 if the away team played yesterday. |
| `travel_1000km_home` | Home travel into game (1,000 km) | Home travel into the game, in thousands of km. |
| `travel_1000km_away` | Away travel into game (1,000 km) | Away travel into the game, in thousands of km. |
| `travel_advantage_1000km` | Travel advantage (1,000 km) | Away travel minus home travel, in thousands of km. |
| `tz_change_home` | Home time-zone change (hrs) | Home signed time-zone change since its previous game; positive is eastward. |
| `tz_change_away` | Away time-zone change (hrs) | Away signed time-zone change since its previous game. |
| `tz_advantage_hours` | Time-zone advantage (hrs) | Time-zone shift advantage relative to the opponent, in hours. |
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
| `rest_adv_x_travel_adv` | Rest advantage x travel advantage | Rest advantage multiplied by travel advantage. |

## Schedule and strength mixed

| Code name | Plain name | Meaning |
|---|---|---|
| `elo_diff_x_rest_adv` | Elo difference x rest advantage | Elo difference multiplied by rest advantage. |
| `win_pct_diff_x_rest_adv` | Win % difference x rest advantage | Win % difference multiplied by rest advantage. |
