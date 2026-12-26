"""How the density weights were moved toward the results.

Each game's margin is explained by season strengths and the schedule situations,
with the original weights as the starting point. `pull` says how far a situation
may move from it: near 0 keeps the original weights, large values follow the
results alone. It is judged by predicting each season from the others.

    python density_weights.py
"""
import numpy as np
import pandas as pd
from analysis import REST, TRIP, effect_sample, situations, strengths

SD = 13.46                    # spread of a game's margin around the model, points
CHOSEN = 0.75
# The original weights as situations, against one rest day without a trip.
START = pd.Series({"b2b34": 3, "b2b": 2, "t34": 1, "rest2": -2, "rest3": -3.5, "rest4": -4,
                   "travelled": 1.5, "east1": 2, "east2": 3, "east3": 4,
                   "west1": 3.5, "west2": 4.5, "west3": 5.5})[REST + TRIP]


def without_strength(x, S, v):
    """What is left after home court and season strengths are taken out."""
    Z = np.hstack([np.ones((len(v), 1)), S])
    P = np.linalg.pinv(Z.T @ Z + np.eye(Z.shape[1]) * 1e-6)
    return x - Z @ (P @ (Z.T @ x)), v - Z @ (P @ (Z.T @ v))


def pulled(x, v, pull):
    w = START.to_numpy(float)
    u = x @ w
    per_point = (u @ v) / (u @ u)             # points of margin per weight point
    A = x.T @ x / SD**2 + np.eye(len(w)) / pull**2
    return np.linalg.solve(A, x.T @ v / SD**2 + per_point * w / pull**2)


def table(e, seasons):
    e = e[e.season.isin(seasons)].reset_index(drop=True)
    x, S, v = situations(e).to_numpy(), strengths(e), e.margin.to_numpy(float)
    s = e.season.to_numpy()
    print(f"\n{min(seasons)} to {max(seasons)}, {len(e)} games. Squared error on the season left out:")
    for pull in (0.02, 0.2, 0.5, 0.75, 1, 1.5, 3, 50):
        err = 0
        for t in seasons:
            xa, va = without_strength(x[s != t], S[s != t], v[s != t])
            xb, vb = without_strength(x[s == t], S[s == t], v[s == t])
            err += ((vb - xb @ pulled(xa, va, pull)) ** 2).sum()
        print(f"  pull {pull:<5} {err:12.0f}" + ("   <- used" if pull == CHOSEN else ""))
    b = pulled(*without_strength(x, S, v), CHOSEN)
    print("Points lost with the pull used:")
    print(pd.Series(-b, REST + TRIP).round(2).to_string())


if __name__ == "__main__":
    e, _ = effect_sample(pd.read_csv("data/games.csv.gz"))
    table(e, range(2018, 2027))               # gives schedule.CURRENT
    table(e, range(2018, 2024))               # gives schedule.TO_2024
    print("\nThe step from points to the app's 25 weights was made by hand: about two"
          "\nweight points per point lost, split over the parts of the formula, in steps"
          "\nof 0.5, with more zones never easier and more rest never harder. The results"
          "\nof that step are the tables CURRENT and TO_2024 in schedule.py.")
