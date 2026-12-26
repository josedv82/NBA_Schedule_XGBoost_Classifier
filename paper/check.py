"""Compares the numbers printed in the paper with the files in results/.

    python check.py               prints every pair, exits with 1 if one differs
"""
import json
import sys

with open("results/results.json") as fh:
    R = json.load(fh)
cost, sit = R["cost"]["table"], R["sample"]
fc, one = R["forecast"], R["one_question"]
bad = 0


def same(what, printed, value, digits):
    global bad
    got = f"{value:.{digits}f}"
    got = got.replace("-0." + "0" * digits, "0." + "0" * digits) if float(got) == 0 else got
    ok = got == printed
    bad += not ok
    print(("ok   " if ok else "DIFF ") + f"{what}: paper {printed}, here {got}")


def interval(what, printed, r, digits, sign=1, key="b"):
    vals = [r[key], r["lo"], r["hi"]] if sign == 1 else [-r[key], -r["hi"], -r["lo"]]
    for name, p, v in zip(("", " low", " high"), printed, vals):
        same(what + name, p, v, digits)


same("games used", "9754", sit["used"], 0)
same("regular season", "9717", sit["phases"]["regular"], 0)
same("home wins, %", "55.5", sit["home_won"] * 100, 1)
same("visitor on a back-to-back, %", "19", sit["b2b_visitor"] * 100, 0)
same("home on a back-to-back, %", "16", sit["b2b_home"] * 100, 0)
same("exactly one, %", "25", sit["b2b_one_team"] * 100, 0)
same("home margin", "1.9", sit["margin"], 1)
same("home advantage", "1.8", R["cost"]["home"], 1)
same("share of it from the schedule, %", "8", (1 - R["cost"]["home"] / sit["margin"]) * 100, 0)

interval("harder back-to-back", ("2.7", "2.0", "3.3"), cost["b2b34"], 1, -1)
interval("other back-to-back", ("1.9", "1.0", "2.9"), cost["b2b"], 1, -1)
interval("1,000 km", ("0.20", "-0.04", "0.44"), R["cost"]["km"], 2, -1)
same("all schedule terms, F", "7.1", R["cost"]["all_terms"]["F"], 1)
same("travel terms, F", "1.5", R["cost"]["trip_terms"]["F"], 1)
same("travel terms, p", "0.18", R["cost"]["trip_terms"]["p"], 2)
same("margin explained, %", "23.2", R["cost"]["r2"] * 100, 1)
same("without the schedule, %", "22.5", R["cost"]["r2_without"] * 100, 1)
same("without COVID-19 seasons", "2.9", -R["checks"]["without_covid"]["b2b34"]["b"], 1)
same("with Elo", "2.6", -R["checks"]["with_elo"]["b2b34"]["b"], 1)
same("home teams", "2.2", -R["checks"]["by_side"]["b2b34_h"]["b"], 1)
same("visitors", "3.0", R["checks"]["by_side"]["b2b34_a"]["b"], 1)

w = R["win_chance"]
same("equal teams, home win %", "56", w["equal"] * 100, 0)
for n, p, v in zip(("", " low", " high"), ("49", "46", "51"), w["home_tired"]):
    same("home team tired, %" + n, p, v * 100, 0)
for n, p, v in zip(("", " low", " high"), ("63", "61", "65"), w["visitor_tired"]):
    same("visitor tired, %" + n, p, v * 100, 0)

o = R["players_out"]
same("extra players out", "0.24", o["extra_out_b2b34"], 2)
same("cost of one", "2.2", o["cost_per_player"], 1)
same("cost before", "2.6", o["cost"], 1)
same("cost with equal absences", "2.1", o["cost_same_players"], 1)
same("share through absences, %", "20", o["share"] * 100, 0)

den = R["density"]
interval("density, original", ("0.37", "0.24", "0.49"), den["original|all"], 2, -1)
interval("density, current", ("0.53", "0.42", "0.64"), den["current|all"], 2, -1)
interval("density, made on 2018-19 to 2023-24", ("0.62", "0.41", "0.83"), den["to2024|late"], 2, -1)
for k, p in (("original|all", "5.8"), ("current|all", "9.2"), ("original|late", "4.1"), ("to2024|late", "5.8")):
    same("density t, " + k, p, -den[k]["t"], 1)

same("largest season total, points", "17", R["season_total"]["largest"], 0)
same("in wins", "0.5", R["season_total"]["wins"], 1)

same("forecast games", "8229", fc["games"], 0)
for m, xgb, logit in (("home rate", ("0.688", "0.50"), ("0.688", "0.50")),
                      ("schedule", ("0.691", "0.54"), ("0.687", "0.54")),
                      ("strength", ("0.640", "0.68"), ("0.633", "0.69")),
                      ("strength+schedule", ("0.638", "0.68"), ("0.633", "0.69")),
                      ("strength+availability", ("0.627", "0.70"), ("0.621", "0.71")),
                      ("all", ("0.626", "0.70"), ("0.622", "0.70"))):
    for k, p in (("xgb", xgb), ("logistic", logit)):
        same(f"{m}, {k}, log loss", p[0], fc["pooled"][f"{m}|{k}"]["log_loss"], 3)
        same(f"{m}, {k}, AUC", p[1], fc["pooled"][f"{m}|{k}"]["auc"], 2)
same("right, %", "65", fc["pooled"]["all|xgb"]["right"] * 100, 0)
same("AUC in 2025-26", "0.739", fc["by_season"]["2025"]["all|xgb"]["auc"], 3)
g = fc["gains"]
interval("add availability", ("0.0133", "0.0099", "0.0167"), g["strength -> strength+availability|xgb"], 4, key="gain")
interval("add schedule", ("0.0022", "-0.0007", "0.0053"), g["strength -> strength+schedule|xgb"], 4, key="gain")
interval("schedule last", ("0.0009", "-0.0015", "0.0034"), g["strength+availability -> all|xgb"], 4, key="gain")
for k, p in (("strength", "66"), ("availability", "24"), ("schedule", "10")):
    same("SHAP share, " + k, p, fc["shap_share"][k] * 100, 0)

same("games in the small test", "7589", one["games"], 0)
g = one["gains"]
interval("26 inputs", ("-0.0001", "-0.0024", "0.0022"), g["S -> S+schedule"], 4, key="gain")
interval("26 inputs, who is out known", ("-0.0008", "-0.0029", "0.0014"), g["SA -> SA+schedule"], 4, key="gain")
interval("one flag", ("0.0024", "0.0011", "0.0038"), g["S -> S+flag"], 4, key="gain")
interval("one flag, who is out known", ("0.0015", "0.0004", "0.0026"), g["SA -> SA+flag"], 4, key="gain")
interval("who is out", ("0.0130", "0.0098", "0.0162"), g["S -> SA"], 4, key="gain")
interval("flag, one team tired", ("0.0062", "0.0019", "0.0106"), one["flag_gain_one_team"], 4, key="gain")
same("share of those games, %", "26", one["one_team_share"] * 100, 0)
same("seasons better with the flag", "6", sum(v > 0 for v in one["flag_gain_by_season"].values()), 0)
for k, p in (("home", ("55.6", "47.8")), ("visitor", ("57.1", "60.2")), ("same", ("56.0", "55.1"))):
    same(f"{k}, forecast %", p[0], one["groups"][k]["without"] * 100, 1)
    same(f"{k}, won %", p[1], one["groups"][k]["won"] * 100, 1)

lg, h, b = (R["cases"][k] for k in ("league", "heaviest", "outlier"))
# the league, everything held equal
interval("harder back-to-back, all held equal", ("1.9", "1.2", "2.6"), lg["held"]["b2b34"], 1, -1)
interval("other back-to-back, all held equal", ("1.5", "0.5", "2.4"), lg["held"]["b2b"], 1, -1)
same("share through every absence, a fifth", "0.22",
     (lg["steps"]["load"]["b2b34"]["b"] - lg["steps"]["sat"]["b2b34"]["b"]) / cost["b2b34"]["b"], 2)
# San Antonio
same("heaviest schedule, season", "2022", h["season"], 0)
for k, nums in (("SAS", ("78", "21", "12", "6", "-17", "-12")), ("LAL", ("82", "44", "8", "14", "15", "11"))):
    for n, p in zip(("games", "won", "tired_only", "fresh_only", "net", "net_held"), nums):
        same(f"{k} 2022-23, {n}", p, h[k][n], 0)
same("points apart", "835", h["points_apart"], 0)
same("from back-to-backs", "33", h["schedule_gap"], 0)
same("the same, all held equal", "23", h["schedule_gap_held"], 0)
same("share, %", "4", h["share"] * 100, 0)
same("share, all held equal, %", "3", h["schedule_gap_held"] / h["points_apart"] * 100, 0)
same("in wins", "1.0", h["wins"], 1)
same("team-seasons within 10 points, four in five", "0.8", h["within_10"], 1)
same("still the heaviest, all held equal", "1", h["still_first_when_held"], 0)
tired = h["record_when_only_team_tired"]
same("SAS won when the only tired team", "2", tired["1"]["won"], 0)
same("SAS margin then", "-14.7", tired["1"]["margin"], 1)
same("SAS margin otherwise", "-9.0", tired["0"]["margin"], 1)
same("at home then", "2", tired["1"]["at_home"], 0)
same("at home otherwise", "35", tired["0"]["at_home"], 0)
nights = [g["margin"] for g in h["season_games"] if g["tired_only"]]
same("first and last of the 12 nights, both won", "2", (nights[0] > 0) + (nights[-1] > 0), 0)
same("the ten between, average", "-21", sum(nights[1:-1]) / 10, 0)
PARTS = ("p_opponent", "p_form", "p_out", "p_load", "p_b2b", "p_left")
for k, p in zip(PARTS, ("-2.8", "-0.1", "0.2", "-0.1", "-1.9", "-1.0")):
    same("SAS tired nights, " + k, p, h["why_worse"][k], 1)
# Brooklyn and Portland
for k, nums in (("BKN", ("511", "252", "108", "35")), ("POR", ("511", "227", "111", "55"))):
    rec = b["teams"][k]["record"]
    for n, p, v in zip(("rested games", "won rested", "back-to-backs", "won on them"), nums,
                       (rec["0.0"]["games"], rec["0.0"]["won"], rec["1.0"]["games"], rec["1.0"]["won"])):
        same(f"{k}, {n}", p, v, 0)
rec = b["teams"]["BKN"]["record"]
for n, x, dg, p0, p1 in (("heavy_losses", 100, 0, "8", "22"), ("at_home", 100, 0, "52", "40"), ("opponent_elo", 1, 0, "1500", "1491"),
                         ("elo_gap", 1, 0, "-17", "-8"), ("streak", 1, 1, "-0.4", "-0.4"), ("listed_out", 1, 1, "1.6", "1.9"),
                         ("sat_out", 1, 1, "41.6", "48.1"), ("other_b2b", 100, 0, "17", "20")):
    same("BKN rested, " + n, p0, rec["0.0"][n] * x, dg)
    same("BKN back-to-back, " + n, p1, rec["1.0"][n] * x, dg)
same("BKN margin falls by", "7.5", -b["teams"]["BKN"]["why_worse"]["margin"], 1)
for k, p in zip(PARTS, ("0.1", "-0.1", "-0.8", "0.0", "-1.7", "-4.9")):
    same("BKN back-to-backs, " + k, p, b["teams"]["BKN"]["why_worse"][k], 1)
for k, p in {"none": ("5.0", "2.2", "7.8"), "form": ("4.9", "2.2", "7.7"), "momentum": ("4.9", "2.1", "7.7"),
             "load": ("5.0", "2.2", "7.8"), "listed": ("4.8", "2.1", "7.6"), "sat": ("4.9", "2.1", "7.6"),
             "pregame_only": ("4.8", "2.0", "7.6")}.items():
    interval("BKN extra cost, " + k, p, b["steps"][k], 1, -1)
same("without any one season, least", "4.4", min(-v for v in b["without_season"].values()), 1)
same("without any one season, most", "5.8", max(-v for v in b["without_season"].values()), 1)
same("still the most extreme, all held equal", "1", b["still_first_when_held"], 0)
same("most extreme of 30 by luck, points", "3", b["typical_most_extreme"], 0)
same("chance for any of 30 teams, %", "1", b["chance_any_of_30"] * 100, 0)
same("POR against the usual cost", "3.3", b["teams"]["POR"]["extra"]["b"], 1)
same("teams differ, F", "1.6", b["teams_differ"]["F"], 1)
same("teams differ, p", "0.02", b["teams_differ"]["p"], 2)
for n, p in (("halves_r", "-0.18"), ("halves_lo", "-0.50"), ("halves_hi", "0.20")):
    same("early against late seasons, " + n, p, b[n], 2)
same("BKN, first four seasons", "6.1", -b["early"]["BKN"], 1)
same("BKN, next four", "4.0", -b["late"]["BKN"], 1)
for k, v in b["teams"].items():
    worse = sum(q["b2b"] < q["rested"] for q in v["by_season"].values())
    same(k + ", seasons worse on back-to-backs", {"BKN": "8", "POR": "3"}[k], worse, 0)

# injuries
with open("results/injuries.json") as fh:
    J = json.load(fh)
r = J["risk"]
same("long injuries", "2594", J["injuries"], 0)
same("player-games", "149481", J["player_games"], 0)
same("per 1,000", "17.4", J["rate"], 1)
same("per team over 82 games", "12", J["team"]["long_injuries_in_82"], 0)
for k, p in {"b2b34": ("18.1", "16.0", "20.3"), "b2b": ("16.2", "13.2", "19.4"), "t34": ("17.4", "15.5", "19.4"),
             "rest1": ("17.6", "16.3", "18.8"), "rest2": ("17.0", "15.3", "18.7"), "rest3": ("15.9", "13.5", "18.5")}.items():
    interval("injury rate, " + k, p, J["by_rest"][k], 1, key="rate")
interval("odds on a back-to-back", ("1.01", "0.90", "1.13"), J["any_b2b"], 2, key="or")
for k in ("muscle", "over_14", "density"):
    same(k + ", interval includes no effect", "1", J[k]["lo"] < 1 < J[k]["hi"], 0)
same("back-to-backs in a season", "14", J["team"]["b2b"], 0)
same("regulars in a game", "8", J["team"]["regulars"], 0)
same("worst case, injuries per team and season", "0.3", J["team"]["worst_case"], 1)
for k, p in (("0", "13.4"), ("1", "18.3"), ("2", "25.2")):
    same(k + " long injuries last season", p, J["by_history"][k]["rate"], 1)
for k, p in (("(14, 20]", "13.4"), ("(30, 48]", "21.1")):
    same(k + " minutes", p, J["by_minutes"][k]["rate"], 1)
same("lowest fifth", "11.8", r["fifths"]["1"]["rate"], 1)
same("highest fifth", "28.4", r["fifths"]["5"]["rate"], 1)
same("times", "2.4", r["times"], 1)
same("next ten games, lowest, %", "11", r["next_10"]["1"] * 100, 0)
same("next ten games, highest, %", "22", r["next_10"]["5"] * 100, 0)
same("expected", "1821", r["expected"], 0)
same("happened", "1912", r["injuries"], 0)
same("highest fifth, games without one, %", "97", 100 - r["fifths"]["5"]["rate"] / 10, 0)
same("injuries outside the highest fifth, %", "69", 100 - r["caught_by_top"] * 100, 0)
same("AUC", "0.59", r["auc"], 2)
same("schedule does not improve it", "1", r["auc_with_schedule"] <= r["auc"], 0)
same("games off per injury avoided", "35", r["games_off_per_injury"], 0)
same("long absences not on the list, %", "26", 100 - J["long_absences_on_list"] * 100, 0)

# age, workload and short absences
m = J["more"]
same("player-games from the 13th game", "124892", m["player_games"], 0)
same("long injuries in them", "2221", m["injuries"], 0)
for k, p in {"0": ("15.5", "14.4", "16.5"), "1": ("26.9", "24.3", "29.3"), "2": ("51.1", "42.8", "59.6")}.items():
    interval(k + " short absences", p, m["by_short"][k], 1, key="rate")
same("two or more, one game in", "20", 1000 / m["by_short"]["2"]["rate"], 0)
interval("odds after a short absence", ("1.73", "1.57", "1.91"), m["odds"]["short"], 2, key="or")
same("seasons in which it showed", "9", sum(v["1"] > v["0"] for v in m["short_by_season"].values()), 0)
same("same body part, %", "38", m["same_part"] * 100, 0)
for k, p in {"under 0.8": ("19.1", "17.5", "20.7"), "0.8 to 1.0": ("16.9", "15.3", "18.5"), "1.0 to 1.3": ("17.5", "16.0", "19.2"),
             "1.3 to 1.5": ("18.2", "15.6", "20.8"), "over 1.5": ("17.6", "15.5", "19.7")}.items():
    interval("last week, " + k, p, m["by_ratio"][k], 1, key="rate")
interval("odds after a week 1.5 times the average", ("0.91", "0.81", "1.04"), m["spike"], 2, key="or")
interval("odds per two hours more in four weeks", ("1.09", "1.01", "1.18"), m["odds"]["month"], 2, key="or")
same("more minutes the night before raises it", "0", m["night_before"]["lo"] > 1, 0)
same("lowest rate by age", "16", min(v["rate"] for v in m["by_age"].values()), 0)
same("highest rate by age", "19", max(v["rate"] for v in m["by_age"].values()), 0)
for k, p in {"up to 23": ("1.3", "0.9", "1.8"), "23 to 26": ("2.5", "1.9", "3.1"), "26 to 29": ("2.6", "2.0", "3.3"),
             "29 to 32": ("3.1", "2.2", "4.2"), "over 32": ("3.7", "2.9", "4.7")}.items():
    interval("strains, age " + k, p, m["strain_by_age"][k], 1, key="rate")
same("strains", "319", sum(v["injuries"] for v in m["strain_by_age"].values()), 0)
same("AUC, four facts", "0.59", m["auc"]["four_facts"], 2)
same("AUC, with short absences", "0.61", m["auc"]["with_short"], 2)
same("age and workload add nothing", "1", max(m["auc"]["with_age"], m["auc"]["with_workload"]) < m["auc"]["four_facts"] + 0.001, 0)
same("highest fifth, four facts", "30", m["fifths_four_facts"]["5"], 0)
same("highest fifth, with short absences", "32", m["fifths_with_short"]["5"], 0)

# the rest of the story
import pandas as pd
d = pd.read_csv("data/games.csv.gz")
d = d[d.game_no_h.notna()]
now = d[(d.season == 2025) & (d.phase == "regular")]
alone = pd.concat([now[now.b2b_h.eq(1) & now.b2b_a.eq(0)].home, now[now.b2b_a.eq(1) & now.b2b_h.eq(0)].away]).value_counts()
same("fewest nights as the only tired team, 2025-26", "5", alone.min(), 0)
same("most", "14", alone.max(), 0)
used = d[d.neutral.eq(False) & d.game_no_h.gt(1)]
back, third = (pd.concat([used[k + "_h"], used[k + "_a"]]).eq(1) for k in ("b2b", "third_in_four"))
same("back-to-backs that are third in four, three in four", "0.7", (back & third).sum() / back.sum(), 1)
same("SAS lost", "57", h["SAS"]["games"] - h["SAS"]["won"], 0)
same("SAS season margin", "-768", h["SAS"]["margin"] * h["SAS"]["games"], 0)
same("the unluckiest season in wins, about half", "0.5", R["season_total"]["wins"], 1)
same("without COVID-19 seasons", "2.9", -R["checks"]["without_covid"]["b2b34"]["b"], 1)

# the box score, the seasons and the other ways of asking
with open("results/tired.json") as fh:
    T = json.load(fh)
t = T["other_ways"]
f3 = lambda what, p, r, d=1, sign=1: interval(what, p, r, d, sign)
f3("a back-to-back", ("2.5", "1.9", "3.0"), t["main"])
f3("a back-to-back, all held equal", ("1.8", "1.2", "2.4"), t["held"])
eight = [t[k]["b"] for k in ("elo", "without_covid", "regular_only", "capped", "first_half", "second_half", "home", "visitor")]
same("eight other ways, lowest", "1.9", min(eight), 1)
same("eight other ways, highest", "2.7", max(eight), 1)
same("both tired, games", "470", t["games"]["both"], 0)
same("both tired, nothing clear", "1", t["both"]["lo"] < 0 < t["both"]["hi"], 0)
same("both tired, % of games", "5", t["games"]["both"] / sit["used"] * 100, 0)
sea = [v for k, v in T["seasons"].items() if k.isdigit()]
same("seasons with a cost", "9", sum(v["cost"] > 0 for v in sea), 0)
same("home advantage", "1.8", T["seasons"]["all"]["home"], 1)
box = T["box"]["rtg"]
f3("own points per 100", ("1.1", "0.7", "1.5"), box["attack"], 1, -1)
f3("opponent's points per 100", ("1.3", "0.9", "1.7"), box["defence"])
same("games with a box score", "9718", T["games"], 0)
for k in ("efg", "fg2", "fg3"):
    same(k + ", both ends clear of zero", "1", T["box"][k]["attack"]["hi"] < 0 < T["box"][k]["defence"]["lo"], 0)
for k in ("tov", "ftr", "ft", "a3"):
    same(k + ", neither end clear of zero", "1", all(T["box"][k][e]["lo"] < 0 < T["box"][k][e]["hi"] for e in ("attack", "defence")), 0)
same("possessions", "-0.2", T["box"]["pace"]["attack"]["b"], 1)
same("absences, share of the first number", "0.27", 1 - T["box_same_players"]["rtg"]["attack"]["b"] / box["attack"]["b"], 2)
same("absences, share of the second", "0.18", 1 - T["box_same_players"]["rtg"]["defence"]["b"] / box["defence"]["b"], 2)
nb = T["night_before"]
f3("after overtime", ("2.3", "0.2", "4.4"), nb["overtime"])
same("nights after overtime", "179", nb["overtime"]["nights"], 0)
same("the other four, nothing clear", "4", sum(nb[k]["lo"] < 0 < nb[k]["hi"] for k in ("close", "blowout", "trip", "starters_5_min")), 0)
c = T["situations"]
for k, ps in {"b2b34": ("1113", "11", "1407", "14"), "b2b": ("418", "4", "489", "5"), "t34": ("1347", "14", "1225", "13"), "rest1": ("4854", "50", "4911", "50")}.items():
    for u, p, q in (("h", *ps[:2]), ("a", *ps[2:])):
        same(f"{k}_{u}, games", p, c[k][u], 0)
        same(f"{k}_{u}, %", q, c[k][u] / sit["used"] * 100, 0)
for u, p, q in (("h", "2022", "21"), ("a", "1722", "18")):
    n = sum(c[k][u] for k in ("rest2", "rest3", "rest4"))
    same("two or more, " + u, p, n, 0)
    same("two or more, %, " + u, q, n / sit["used"] * 100, 0)

# the model
with open("results/model.json") as fh:
    M = json.load(fh)
P = M["pooled"]
for m, table in {"xgboost": (("right", ("65", "64", "66"), 100, 0), ("auc", ("0.698", "0.684", "0.712"), 1, 3), ("log_loss", ("0.626", "0.616", "0.636"), 1, 3)),
                 "logistic": (("right", ("66", "65", "67"), 100, 0), ("auc", ("0.705", "0.690", "0.719"), 1, 3), ("log_loss", ("0.622", "0.611", "0.633"), 1, 3))}.items():
    for k, ps, x, dg in table:
        for n, p in zip(("b", "lo", "hi"), ps):
            same(f"{m}, {k}, {n}", p, P[m][k][n] * x, dg)
for m, p in (("xgboost", "0.218"), ("logistic", "0.216"), ("always_home", "0.248")):
    same("Brier, " + m, p, P[m]["brier"]["b"], 3)
same("always home, %", "55", P["always_home"]["right"]["b"] * 100, 0)
same("better record, %", "63", M["simple_rules"]["better_record"] * 100, 0)
same("higher Elo, %", "63", M["simple_rules"]["higher_elo"] * 100, 0)
same("more winners than Elo, in a hundred", "2", (P["xgboost"]["right"]["b"] - M["simple_rules"]["higher_elo"]) * 100, 0)
same("same pick, %", "91", M["agree"]["same_pick"] * 100, 0)
same("AUC in 2022-23", "0.65", M["by_season"]["2022"]["xgboost"]["auc"]["b"], 2)
same("AUC in 2025-26", "0.74", M["by_season"]["2025"]["xgboost"]["auc"]["b"], 2)
hm = [v["always_home"]["right"]["b"] * 100 for v in M["by_season"].values()]
same("home teams won, lowest season", "50", min(hm), 0)
same("home teams won, highest season", "58", max(hm), 0)
near = min(M["calibration"]["xgboost"]["groups"], key=lambda q: abs(q["said"] - 0.7))
same("the group given about 70%", "69.8", near["said"] * 100, 1)
same("won", "68.5", near["won"] * 100, 1)
for k, p in (("slope", "0.92"), ("slope_lo", "0.86"), ("slope_hi", "0.98")):
    same("calibration " + k, p, M["calibration"]["xgboost"][k], 2)
same("playoff games", "507", M["phases"]["playoffs"]["games"], 0)
same("AUC in the playoffs", "0.64", M["phases"]["playoffs"]["xgboost"]["auc"], 2)
for k, p in (("strength", "14"), ("availability", "5"), ("schedule", "2")):
    same("push in points, " + k, p, M["shap"]["group_points"][k], 0)
for k, p in (("strength", "12"), ("availability", "5"), ("schedule", "28")):
    same("inputs, " + k, p, M["inputs"][k], 0)
x = M["example"]
same("questions about the schedule, a third", "0.35", x["splits"]["schedule"] / x["splits"]["all"], 2)
same("start", "56", x["line"][0]["p"] * 100, 0)
same("lowest", "44", min(q["p"] for q in x["line"]) * 100, 0)
same("end", "52", x["p"] * 100, 0)
same("without the schedule, a visitor's game", "44", x["without_schedule"] * 100, 0)
same("Atlanta won by", "27", x["margin"], 0)
same("Elo, points per 100", "4.2", w["points_per_100_elo"], 1)
same("seasons better with the one question", "6", sum(v > 0 for v in one["flag_gain_by_season_strength_only"].values()), 0)
printed = ("0.623 0.624", "0.623 0.624", "0.626 0.627", "0.633 0.635", "0.626 0.626", "0.632 0.633", "0.628 0.631", "0.637 0.643")
for q, p in zip(M["other_settings"], printed):
    for n, v in zip(("all", "no_schedule"), p.split()):
        same(f"depth {q['depth']}, {q['trees']} trees, {n}", v, q[n]["log_loss"], 3)
even = lambda s, g: 100 / (1 + 2.718281828 ** -(w["coefficients"]["home"] + g / w["points_per_100_elo"] * w["coefficients"]["elo"] - s * w["coefficients"]["b2b34"]))
same("one-sided night between even teams, points of win chance", "7", even(1, 0) - even(0, 0), 0)
same("games by one tired team, per team in 2025-26", "10", alone.mean(), 0)

print(f"\n{bad} differences" if bad else "\nEvery number matches.")
sys.exit(1 if bad else 0)
