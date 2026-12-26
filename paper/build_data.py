"""Optional. Rebuilds data/games.csv.gz from the airball API's season files.

    git clone https://github.com/josedv82/airball_api
    python build_data.py airball_api/data/cache
"""
import sys
import pandas as pd
import forecast_inputs
import schedule
import who_played

SEASONS = range(2018, 2027)
LAST_DAY = "2026-12-23"

if __name__ == "__main__":
    cache = sys.argv[1]
    x = forecast_inputs.build(cache, SEASONS, LAST_DAY)
    s = pd.concat([schedule.games(pd.read_csv(f"{cache}/features_{y}.csv", low_memory=False), y)
                   for y in SEASONS], ignore_index=True)
    s = s[s.date <= LAST_DAY].drop(columns=["phase", "margin"])
    d = x.merge(s, on=["season", "date", "home", "away"], how="left")
    assert len(d) == len(x) and d.density_current_h.notna().sum() == len(s)
    d = d.join(who_played.columns(cache, d))
    for c in d.select_dtypes("float"):
        d[c] = d[c].round(6)
    d.to_csv("data/games.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(len(d), "games,", len(s), "of them with schedule situations")
