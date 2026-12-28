"""How good each player is, and how strong a team is with the players it has.

A player's value is in points for 48 minutes, against an average NBA player.
Two things make it:
  box scores    his game score a minute, this season plus half of last season.
                200 minutes of a bench player are mixed in, so that one good
                night does not make a star.
  results       the margins of the last two years of games, by who played and
                for how long. A game a year ago counts half. A player moves
                away from his box-score value only when the results ask for it.

A value for one day uses only games before that day. In past games the values
are worked out again every 14 days, for the coming games on the day itself.

score = 75 + 1.9 x value, between 40 and 99. 75 is an average player.
"""
import bisect
import math
from collections import defaultdict
from datetime import date

import numpy as np

EVERY = 14              # days between two updates of the values
YEARS = 2               # how far back the results go
PULL = 150.0            # how strongly a value stays at its box-score value
BENCH_MINUTES = 200     # minutes of a bench player mixed in
SAMPLES = 40            # other samples of past games, for the likely range


def day_number(d):
    return date.fromisoformat(d).toordinal()


def week(d):
    return "%d-%02d" % date.fromisoformat(d).isocalendar()[:2]


def game_score(r):
    """John Hollinger's game score."""
    return (r["pts"] + .4 * r["fgm"] - .7 * r["fga"] - .4 * (r["fta"] - r["ftm"])
            + .7 * r["oreb"] + .3 * r["dreb"] + r["stl"] + .7 * r["ast"]
            + .7 * r["blk"] - .4 * r["pf"] - r["tov"])


def score(value):
    return int(round(min(99, max(40, 75 + 1.9 * value))))


class Players:
    def __init__(self, data, seasons, teams, out):
        self.out = out                      # Absences, for the injury lists
        self.logs = defaultdict(list)       # (season, player) -> his games
        self.team_days = defaultdict(set)   # (season, team) -> days it played
        self.who = defaultdict(list)        # (day, team) -> [(player, minutes)]
        self.names = {}
        self.average, self.bench = {}, {}   # game score a minute, by season
        for s in seasons:
            for r in data[f"logs{s}"]["logs"]:
                if r.get("minutes") is None:
                    continue
                p, m = str(r["player_id"]), float(r["minutes"])
                self.logs[s, p].append((r["date"], r["team"], m, game_score(r)))
                self.team_days[s, r["team"]].add(r["date"])
                self.who[r["date"], r["team"]].append((p, m))
                self.names[p] = r["player_name"]
        for games in self.logs.values():
            games.sort()
        self.team_days = {k: sorted(v) for k, v in self.team_days.items()}
        for s in seasons:
            # What is average is taken from the season before, so that it
            # does not move while a season is on.
            of = s - 1 if s - 1 in seasons else s
            mine = [g for (x, _), g in self.logs.items() if x == of]
            low = [g for g in mine if np.mean([x[2] for x in g]) < 12]
            self.average[s] = (sum(x[3] for g in mine for x in g)
                               / sum(x[2] for g in mine for x in g))
            self.bench[s] = (sum(x[3] for g in low for x in g)
                             / sum(x[2] for g in low for x in g))
        self.games = []                     # (season, day, home, away, margin)
        for s in seasons:
            for g in data[f"sched{s}"]["games"]:
                if (g.get("is_home") and g.get("score_for") is not None
                        and {g["team"], g["opponent"]} <= teams
                        and (g.get("season_phase") or "").lower()
                        not in ("preseason", "pre-season")
                        and self.who.get((g["game_date_local"], g["team"]))
                        and self.who.get((g["game_date_local"], g["opponent"]))):
                    self.games.append((s, g["game_date_local"], g["team"],
                                       g["opponent"], g["score_for"] - g["score_against"]))
        self.games.sort(key=lambda g: g[1])
        self.values, self.per_point = None, 0.0     # in use, see update
        self.made, self.past, self.latest = None, None, None

    def before(self, season, player, day):
        games = self.logs.get((season, player), [])
        return games[:bisect.bisect_left(games, (day,))]

    def box(self, season, player, day, weight=None):
        """Game score a minute from the box scores alone."""
        now, last = self.before(season, player, day), self.logs.get((season - 1, player), [])
        rows = [(x, 1.0) for x in now] + [(x, 0.5) for x in last]
        if weight:
            rows = [(x, w * weight(week(x[0]))) for x, w in rows]
        minutes = sum(w * x[2] for x, w in rows)
        total = sum(w * x[3] for x, w in rows)
        return (total + BENCH_MINUTES * self.bench[season]) / (minutes + BENCH_MINUTES)

    def fit(self, day, weight=None):
        """The values of everyone who played in the last two years, and how
        many points one point of game score a minute is worth."""
        today = day_number(day)
        use = [g for g in self.games if g[1] < day and today - day_number(g[1]) <= 365 * YEARS]
        if weight:
            use = [g for g in use if weight(week(g[1])) > 0]
        if len(use) < 300:
            return None, 0.0
        season = use[-1][0]
        place, rows = {}, []
        for _, d, home, away, _ in use:
            row = defaultdict(float)
            for team, side in ((home, 1), (away, -1)):
                for p, m in self.who[d, team]:
                    row[p] += side * m / 48
                    place.setdefault(p, len(place))
            rows.append(row)
        X = np.zeros((len(rows), len(place) + 1))
        for i, row in enumerate(rows):
            for p, v in row.items():
                X[i, place[p]] = v
        X[:, -1] = 1                        # home court
        y = np.array([g[4] for g in use], float)
        w = np.array([.5 ** ((today - day_number(g[1])) / 365)
                      * (weight(week(g[1])) if weight else 1) for g in use])
        box = np.array([self.box(season, p, day, weight) - self.average[season] for p in place])
        Z = np.c_[X[:, :-1] @ box, np.ones(len(rows))]
        per_point = np.linalg.lstsq(Z * w[:, None] ** .5, y * w ** .5, rcond=None)[0][0]
        prior = np.r_[per_point * box, 0]
        pull = np.full(len(place) + 1, PULL)
        pull[-1] = .01
        XW = (X * w[:, None]).T
        values = np.linalg.solve(XW @ X + np.diag(pull), XW @ (y - X @ prior)) + prior
        return {p: float(values[i]) for p, i in place.items()}, float(per_point)

    def update(self, day, coming):
        """Called for every game, in order of date. coming: the day to use for
        the games that have not been played yet, else None."""
        if coming:
            if self.latest is None:
                self.latest = self.fit(coming)
            self.values, self.per_point = self.latest
            return
        if self.made is None or day_number(day) - self.made >= EVERY:
            self.past = self.fit(day)
            self.made = day_number(day)
        self.values, self.per_point = self.past

    def lineup(self, season, team, day):
        """How strong the team is tonight, in points a game against an average
        team, with the players behind it. None early in a season.

        The players are those who played for the team in its last ten games,
        and those on the injury list whose last game was for the team. Each
        one weighs his average minutes this season. The ones who are out are
        left out, the others share the 240 minutes."""
        out = {str(p) for p in self.out.listed(season, team, day)[0]}
        days = self.team_days.get((season, team), [])
        days = days[:bisect.bisect_left(days, day)][-10:]
        if len(days) < 3 or self.values is None:
            return None
        low = self.per_point * (self.bench[season] - self.average[season])
        players = []
        for p in sorted({p for d in days for p, _ in self.who[d, team]} | out):
            games = self.before(season, p, day)
            if not games or games[-1][1] != team:
                continue
            usual = float(np.mean([g[2] for g in games]))
            share = sum(g[0] >= days[0] and g[1] == team for g in games) / len(days)
            value = self.values[p] if p in self.values else \
                self.per_point * (self.box(season, p, day) - self.average[season])
            # someone who plays only now and then counts for less
            players.append({"id": p, "usual": usual, "value": value, "out": p in out,
                            "weight": usual if share >= .3 or p in out else .3 * usual})
        return {"strength": strength(players, low), "low": low, "players": players}

    def samples(self, day):
        """The values worked out again SAMPLES times, each time with other
        weeks of past games. How far they spread is the likely range."""
        rng = np.random.default_rng(3)
        made = []
        for _ in range(SAMPLES):
            drawn = {}

            def weight(w):
                if w not in drawn:
                    drawn[w] = int(rng.poisson(1))
                return drawn[w]
            made.append(self.fit(day, weight)[0])
        return made


def strength(players, low):
    """Weighted by minutes. A team with too few players fills up with bench
    players (low). The What if tab of the app has the same sum."""
    here = [p for p in players if not p["out"]]
    minutes = sum(p["weight"] for p in here)
    if not minutes:
        return math.nan
    bench = max(0.0, 200 - minutes)
    return 5 * (sum(p["weight"] * p["value"] for p in here) + bench * low) / (minutes + bench)
