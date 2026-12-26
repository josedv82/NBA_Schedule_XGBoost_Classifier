# The variables

The names in the code and what they mean. The charts and the app use the plain
name. The same list is in `feature_names.py`. A difference is home minus away,
unless it says otherwise.

## The study model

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

## The model in the app

It also uses `rest_advantage_days`, `tz_advantage_hours` and `elo_home` from the
list above.

| Code name | Plain name | Meaning |
|---|---|---|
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
