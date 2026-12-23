# Build the modelling table from airball 2.0.0.
# One row per team-game. Outcome columns are kept ONLY as the label
# source; train_model.py drops them from the features.
# remotes::install_github("josedv82/airball"); install.packages("hoopR")
library(airball)

seasons <- 2019:2025  # start years; hoopR history from 2018-19
frames <- lapply(seasons, function(s) {
  message("season ", s, "-", s + 1)
  nba_travel(start_season = s, end_season = s)
})
dat <- do.call(rbind, frames)
write.csv(dat, "airball_features.csv", row.names = FALSE)
message(nrow(dat), " team-games written to airball_features.csv")
