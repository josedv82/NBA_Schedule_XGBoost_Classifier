"""Figures 1 to 15 of the paper. Takes the numbers from results/ and writes figures/figure1.jsx to figure15.jsx.

    python figures.py
    cd figures && npm install && node draw.mjs      figure1.svg to figure15.svg

The online paper uses the same files, so the page and the PDF cannot disagree.
"""
import json
from collections import Counter
from datetime import date
from math import floor
import pandas as pd

INK, QUIET, TIRED, HURT = ("var(--cds-text-primary)", "var(--cds-text-secondary)", "var(--cds-chart-categorical-1)",
                           "var(--cds-chart-status-critical)")
GREY, GRID, AXIS, PAPER = "var(--cds-chart-muted)", "var(--cds-chart-grid)", "var(--cds-chart-axis)", "var(--cds-surface-1)"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
CITY = dict(zip("ATL BKN BOS CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS".split(),
    ["Atlanta", "Brooklyn", "Boston", "Charlotte", "Chicago", "Cleveland", "Dallas", "Denver", "Detroit", "Golden State", "Houston",
     "Indiana", "LA Clippers", "LA Lakers", "Memphis", "Miami", "Milwaukee", "Minnesota", "New Orleans", "New York", "Oklahoma City",
     "Orlando", "Philadelphia", "Phoenix", "Portland", "Sacramento", "San Antonio", "Toronto", "Utah", "Washington"]))
SIGN = "const sg = v => { const r = Math.abs(v).toFixed(1); return r === '0.0' ? r : (v > 0 ? '+' : '−') + r; }; "
NEG = "const neg = v => String(v).replace('-', '−'); "


def rows(data):
    cell = lambda v: "'" + v + "'" if isinstance(v, str) else json.dumps(v)
    return "[" + ",".join("{" + ",".join(f"{k}:{cell(v)}" for k, v in r.items()) + "}" for r in data) + "]"


def write(n, slug, title, sub, height, sources, code, body):
    """One figure: named rows, a little arithmetic, and the drawing."""
    src = ", ".join(f"{k}:{{kind:'data', data:{rows(v)}}}" for k, v in sources.items())
    head = (f"<text data-claude-text-id='title' x='0' y='22' fontSize='19' fontWeight='600' fill='@INK'>{title}</text>"
            f"<text data-claude-text-id='sub' x='0' y='46' fill='@QUIET'>{sub}</text>")
    names = {"INK": ("ink", INK), "QUIET": ("quiet", QUIET), "TIRED": ("blue", TIRED), "HURT": ("red", HURT), "GREY": ("grey", GREY), "GRID": ("grid", GRID), "AXIS": ("axis", AXIS), "PAPER": ("paper", PAPER)}
    drawing = head + body
    used = [k for k in names if f"@{k}'" in code + drawing]
    for k, (short, _) in names.items():
        drawing = drawing.replace(f"='@{k}'", f"={{{short}}}").replace(f"'@{k}'", short)
        code = code.replace(f"'@{k}'", short)
    colours = "const " + ", ".join(f"{names[k][0]} = '{names[k][1]}'" for k in used) + "; "
    jsx = (f"export default () => <claude.Visualize data-claude-component='{slug}' sources={{{{{src}}}}}>"
           f"{{({{{', '.join(sources)}, datum}}) => {{ {colours}{code}return <svg viewBox='0 0 760 {height}' role='img' "
           f"aria-label='{title}' fontSize='14.5'>{drawing}</svg>; }}}}</claude.Visualize>;")
    with open(f"figures/figure{n}.jsx", "w") as fh:
        fh.write(jsx)


def season_map():
    d = pd.read_csv("data/games.csv.gz")
    d = d[(d.season == 2025) & (d.phase == "regular")]
    days = pd.date_range(d.date.min(), d.date.max()).strftime("%Y-%m-%d").tolist()
    team = {}
    for r in d.itertuples():
        for t, mine, other in ((r.home, r.b2b_h, r.b2b_a), (r.away, r.b2b_a, r.b2b_h)):
            team.setdefault(t, ["0"] * len(days))[days.index(r.date)] = "2" if mine and not other else "1"
    data = sorted(({"t": t, "n": g.count("2"), "g": "".join(g)} for t, g in team.items()), key=lambda r: (r["n"], r["t"]))
    months = [{"m": MONTHS[int(v[5:7]) - 1], "i": i} for i, v in enumerate(days) if v[8:] == "01"]
    write(1, "season-map", f"Each team was the only tired one on {data[0]['n']} to {data[-1]['n']} nights of 2025-26",
          "Every game of the season. Blue: this team was on a back-to-back and its opponent was not.", 680, {"rows": data, "months": months},
          "const x = i => 44 + i * 3.84, y = i => 92 + i * 19; ",
          "<g data-claude-anchor='months'>{months.map(m => <g key={m.i}><line x1={x(m.i)} x2={x(m.i)} y1='72' y2='662' stroke='@GRID' /><text x={x(m.i) + 4} y='80' fontSize='13' fill='@QUIET' {...datum(m, 'm')}>{m.m}</text></g>)}</g>"
          "{rows.map((r, i) => <g key={r.t} data-claude-anchor={`team-${r.t}`}><text x='0' y={y(i) + 11} fontSize='13' fill='@INK' {...datum(r, 't')}>{r.t}</text>"
          "{[...r.g].map((c, k) => c === '0' ? null : <rect key={k} x={x(k)} y={c === '2' ? y(i) - 1 : y(i) + 1} width='3.2' height={c === '2' ? 14 : 10} rx='1' fill={c === '2' ? '@TIRED' : '@GREY'} fillOpacity={c === '2' ? 1 : 0.45} />)}"
          "<text x='756' y={y(i) + 11} fontSize='13' fontWeight='600' textAnchor='end' fill='@TIRED' {...datum(r, 'n')}>{r.n}</text></g>)}")


def cost(R):
    names = {"b2b34": "Back-to-back, third in four", "b2b": "Other back-to-back", "t34": "Third in four, rested", "rest2": "Two rest days",
             "rest3": "Three rest days", "rest4": "Four or more", "travelled": "Any trip", "east1": "One time zone east",
             "east2": "Two zones east", "east3": "Three zones east", "west1": "One time zone west", "west2": "Two zones west",
             "west3": "Three zones west"}
    t = R["cost"]["table"]
    data = [{"n": n, "b": round(-t[k]["b"], 3), "s": round(t[k]["se"], 3), "g": int(i > 5),
             "k": "b2b" if k in ("b2b34", "b2b") else ""} for i, (k, n) in enumerate(names.items())]
    write(4, "cost-in-points", "Back-to-backs cost two to three points. Nothing else is as clear.",
          "Points lost against one rest day without a trip. Each hump shows where the true cost is likely to be.", 640, {"rows": data},
          SIGN + "const x = v => 352 + v * 73, y = i => 108 + i * 37 + (i > 5 ? 18 : 0); "
          "const hump = (r, i) => { const h = 9.5 / r.s; const p = Array.from({length: 49}, (_, k) => { const z = -2.4 + k / 10; return `${x(r.b + z * r.s).toFixed(1)} ${(y(i) - h * Math.exp(-z * z / 2)).toFixed(1)}`; }); return `M${p.join('L')}Z`; }; ",
          "<g data-claude-anchor='x-axis'>{rows.slice(0, 7).map((r, k) => <g key={k}><line x1={x(k - 2)} x2={x(k - 2)} y1='76' y2='600' stroke={k === 2 ? '@AXIS' : '@GRID'} strokeWidth={k === 2 ? 1.5 : 1} /><text x={x(k - 2)} y='622' textAnchor='middle' fill='@QUIET'>{String(k - 2).replace('-', '−')}</text></g>)}</g>"
          "{rows.map((r, i) => <g key={r.n}><text x='0' y={y(i)} fontWeight={r.k === 'b2b' ? '600' : '400'} fill='@INK' {...datum(r, 'n')}>{r.n}</text>"
          "<path d={hump(r, i)} fill={r.k === 'b2b' ? '@TIRED' : '@GREY'} fillOpacity={r.k === 'b2b' ? 0.85 : 0.5} {...datum(r, 'b')}><title>{`${r.n}: ${sg(r.b)} points`}</title></path>"
          "<line x1={x(r.b - 1.96 * r.s)} x2={x(r.b + 1.96 * r.s)} y1={y(i)} y2={y(i)} strokeWidth='2' stroke={r.k === 'b2b' ? '@TIRED' : '@QUIET'} /><circle cx={x(r.b)} cy={y(i)} r='4' fill={r.k === 'b2b' ? '@TIRED' : '@QUIET'} />"
          "<text x='756' y={y(i)} textAnchor='end' fontWeight={r.k === 'b2b' ? '600' : '400'} fill={r.k === 'b2b' ? '@TIRED' : '@INK'} {...datum(r, 'b')}>{r.b.toFixed(1).replace('-0.0', '0.0').replace('-', '−')}</text></g>)}"
          "<text data-claude-text-id='ax' x='756' y='638' textAnchor='end' fontSize='13' fill='@QUIET'>points lost per game</text>")


def san_antonio(R):
    h = R["cases"]["heaviest"]
    games, seen = [], set()
    for i, g in enumerate(h["season_games"]):
        d = date.fromisoformat(g["date"])
        m = MONTHS[d.month - 1]
        games.append({"i": i, "d": f"{d.day} {m}", "o": ("" if g["at_home"] else "at ") + g["opponent"], "m": int(g["margin"]),
                      "k": "t" if g["tired_only"] else "", "q": m if m not in seen and m != "Apr" else ""})
        seen.add(m)
    r = h["record_when_only_team_tired"]
    at, parts = r["0"]["margin"], []
    parts.append({"n": "The other 66 games", "a": 0, "b": round(at, 2), "v": round(at, 2), "k": "total"})
    for k, n, c in (("p_opponent", "Opponents, home court", "part"), ("p_form", "Elo and form", "part"), ("p_out", "Injuries, absences", "part"),
                    ("p_load", "Travel, workload", "part"), ("p_b2b", "The back-to-back", "b2b"), ("p_left", "Not explained", "left")):
        parts.append({"n": n, "a": round(at, 2), "b": round(at + h["why_worse"][k], 2), "v": round(h["why_worse"][k], 2), "k": c})
        at += h["why_worse"][k]
    end = r["1"]["margin"]
    parts.append({"n": "The 12 tired nights", "a": 0, "b": round(end, 2), "v": round(end, 2), "k": "total"})
    n = Counter(floor(s["net"]) for s in h["team_seasons"])
    bins = [{"b": b, "n": n[b]} for b in sorted(n)]
    picked = [{"t": "San Antonio 2022-23", "b": floor(h["SAS"]["net"]), "v": round(h["SAS"]["net"], 1), "k": 0},
              {"t": "LA Lakers 2022-23", "b": floor(h["LAL"]["net"]), "v": round(h["LAL"]["net"], 1), "k": 1}]
    write(11, "san-antonio", "The worst schedule in eight seasons cost San Antonio 17 points",
          "They lost 57 of the 78 games counted here, by 768 points in all.", 1084,
          {"games": games, "parts": parts, "bins": bins, "picked": picked},
          SIGN + NEG + "const x = r => 36 + r.i * 9.3, y = v => 122 + (24 - v) / 70 * 220, X = v => 262 + (v + 16.5) / 16.5 * 460, Y = i => 446 + i * 33, U = v => 378.5 + v * 17, V = k => 1040 - k * 13.5; ",
          "<text data-claude-text-id='a' x='0' y='84' fontWeight='600' fill='@INK'>a. Final margin of each game. Blue: only San Antonio was on a back-to-back.</text>"
          "<g data-claude-anchor='margin-axis'>{[20, 0, -20, -40].map(v => <g key={v}><line x1='34' x2='758' y1={y(v)} y2={y(v)} stroke={v === 0 ? '@AXIS' : '@GRID'} /><text x='28' y={y(v) + 5} textAnchor='end' fontSize='13' fill='@QUIET'>{neg(v)}</text></g>)}</g>"
          "{games.map(r => <rect key={r.i} x={x(r)} y={Math.min(y(r.m), y(0))} width='7.2' height={Math.abs(y(r.m) - y(0))} rx='1' fill={r.k === 't' ? '@TIRED' : '@GREY'} fillOpacity={r.k === 't' ? 1 : 0.5} {...datum(r, 'm')}><title>{`${r.d}, ${r.o}: ${neg(r.m)}`}</title></rect>)}"
          "{games.filter(r => r.k === 't' && r.m > 0).map(r => <text key={`w${r.i}`} x={x(r) + (r.i > 40 ? 7 : 0)} y={y(Math.max(r.m, 20)) - 7} textAnchor={r.i > 40 ? 'end' : 'start'} fontWeight='600' fill='@TIRED' {...datum(r, 'm')}>{`${r.d}, ${r.o}: +${r.m}`}</text>)}"
          "{games.filter(r => r.q !== '').map(r => <text key={`m${r.i}`} x={x(r)} y='362' fontSize='13' fill='@QUIET' {...datum(r, 'q')}>{r.q}</text>)}"
          "<text data-claude-text-id='b' x='0' y='418' fontWeight='600' fill='@INK'>b. Why the 12 tired nights were worse, average margin in points</text><line x1={X(0)} x2={X(0)} y1='436' y2='706' stroke='@AXIS' />"
          "{parts.map((r, i) => <g key={r.n}><text x='0' y={Y(i) + 15} fontWeight={r.k === 'part' ? '400' : '600'} fill='@INK' {...datum(r, 'n')}>{r.n}</text><rect x={Math.min(X(r.a), X(r.b))} y={Y(i)} width={Math.max(Math.abs(X(r.b) - X(r.a)), 2)} height='21' rx='2' fill={r.k === 'b2b' ? '@TIRED' : r.k === 'left' ? '@INK' : '@GREY'} fillOpacity={r.k === 'total' ? 0.9 : r.k === 'part' ? 0.5 : 1} {...datum(r, 'v')}><title>{`${r.n}: ${sg(r.v)} points`}</title></rect><text x={Math.min(X(r.a), X(r.b)) - 7} y={Y(i) + 15} textAnchor='end' fontWeight={r.k === 'part' ? '400' : '600'} fill={r.k === 'b2b' ? '@TIRED' : '@INK'} {...datum(r, 'v')}>{sg(r.v)}</text></g>)}"
          "<text data-claude-text-id='c' x='0' y='766' fontWeight='600' fill='@INK'>c. Points won or lost to back-to-backs over a season, all 30 teams, eight seasons</text>"
          "<g data-claude-anchor='season-axis'><line x1='20' x2='745' y1='1050' y2='1050' stroke='@AXIS' />{[-20, -10, 0, 10, 20].map(v => <text key={v} x={370 + v * 17} y='1072' textAnchor='middle' fontSize='13' fill='@QUIET'>{(v > 0 ? '+' : '') + neg(v)}</text>)}</g>"
          "{bins.map(r => <g key={r.b} {...datum(r, 'n')}>{Array.from({length: r.n}, (_, k) => <circle key={k} cx={U(r.b)} cy={V(k)} r='6' fill='@GREY' fillOpacity='0.5' />)}</g>)}"
          "{picked.map(r => <g key={r.t}><line x1={U(r.b)} x2={U(r.b)} y1={V(13)} y2={V(0)} stroke='@QUIET' /><circle cx={U(r.b)} cy={V(0)} r='7' fill={r.k === 0 ? '@TIRED' : '@INK'} {...datum(r, 'v')}><title>{`${r.t}: ${neg(r.v)} points`}</title></circle><text x={U(r.b) - 8 + r.k * 16} y={V(15)} textAnchor={r.k === 0 ? 'start' : 'end'} fontWeight='600' fill={r.k === 0 ? '@TIRED' : '@INK'} {...datum(r, 't')}>{r.t}</text><text x={U(r.b) - 8 + r.k * 16} y={V(13.7)} textAnchor={r.k === 0 ? 'start' : 'end'} fill='@QUIET' {...datum(r, 'v')}>{`${(r.v > 0 ? '+' : '') + neg(r.v.toFixed(0))} points`}</text></g>)}")


def brooklyn(R):
    o = R["cases"]["outlier"]
    data = [{"t": k, "n": CITY[k], "b": round(r["b"], 1), "lo": round(r["lo"], 1), "hi": round(r["hi"], 1), "a": round(o["early"][k], 1),
             "z": round(o["late"][k], 1), "k": {"BKN": "a", "POR": "b"}.get(k, "")}
            for k, r in sorted(o["all_teams"].items(), key=lambda q: q[1]["b"])]
    write(12, "brooklyn", "Brooklyn stands out, but team records do not last",
          "Points better or worse on a back-to-back than the league’s usual cost, everything else held equal", 860, {"rows": data},
          NEG + "const x = i => 52 + i * 24, y = v => 220 - v * 15.5, Y = v => 640 - v * 24, c = r => r.k === 'a' ? '@TIRED' : r.k === 'b' ? '@INK' : '@GREY'; const back = rows.filter(r => r.k === '').concat(rows.filter(r => r.k !== '')); ",
          "<text data-claude-text-id='a' x='0' y='84' fontWeight='600' fill='@INK'>a. All nine seasons, with 95% intervals</text>"
          "<g data-claude-anchor='y-axis'>{[6, 3, 0, -3, -6].map(v => <g key={v}><line x1='34' x2='758' y1={y(v)} y2={y(v)} stroke={v === 0 ? '@AXIS' : '@GRID'} /><text x='28' y={y(v) + 5} textAnchor='end' fontSize='13' fill='@QUIET'>{(v > 0 ? '+' : '') + neg(v)}</text></g>)}</g>"
          "{rows.map((r, i) => <g key={r.t}><line x1={x(i)} x2={x(i)} y1={y(r.lo)} y2={y(r.hi)} strokeWidth='7' strokeLinecap='round' strokeOpacity={r.k === '' ? 0.4 : 0.3} stroke={c(r)} /><circle cx={x(i)} cy={y(r.b)} r='6' fill={c(r)} {...datum(r, 'b')}><title>{`${r.n}: ${neg(r.b)} (${neg(r.lo)} to ${neg(r.hi)})`}</title></circle><text x={x(i)} y={356 + (i % 2) * 14} textAnchor='middle' fontSize='11.5' fontWeight={r.k === '' ? '400' : '700'} fill={r.k === '' ? '@QUIET' : c(r)} {...datum(r, 't')}>{r.t}</text></g>)}"
          "<text data-claude-text-id='b' x='0' y='418' fontWeight='600' fill='@INK'>b. The same number in two halves. If it were a trait, the lines would run flat.</text>"
          "<text data-claude-text-id='h1' x='250' y='448' textAnchor='middle' fill='@QUIET'>2018-19 to 2021-22</text><text data-claude-text-id='h2' x='560' y='448' textAnchor='middle' fill='@QUIET'>2022-23 to 2025-26</text>"
          "<g data-claude-anchor='slope-axis'>{[6, 3, 0, -3, -6].map(v => <g key={v}><line x1='160' x2='560' y1={Y(v)} y2={Y(v)} stroke={v === 0 ? '@AXIS' : '@GRID'} /><text x='150' y={Y(v) + 5} textAnchor='end' fontSize='13' fill='@QUIET'>{(v > 0 ? '+' : '') + neg(v)}</text></g>)}</g>"
          "{back.map(r => <g key={r.t}><path d={`M250 ${Y(r.a)}C370 ${Y(r.a)} 440 ${Y(r.z)} 560 ${Y(r.z)}`} fill='none' strokeWidth={r.k === '' ? 1.6 : 4} strokeOpacity={r.k === '' ? 0.6 : 1} stroke={c(r)} {...datum(r)}><title>{`${r.n}: ${neg(r.a)}, then ${neg(r.z)}`}</title></path><circle cx='250' cy={Y(r.a)} r={r.k === '' ? 3.5 : 6} fill={c(r)} /><circle cx='560' cy={Y(r.z)} r={r.k === '' ? 3.5 : 6} fill={c(r)} />{r.k === '' ? null : <text x='574' y={Y(r.z) + 5} fontWeight='600' fill={c(r)} {...datum(r, 'n')}>{`${r.n} ${r.z > 0 ? '+' : ''}${neg(r.z.toFixed(1))}`}</text>}{r.k === '' ? null : <text x='236' y={Y(r.a) + 5} textAnchor='end' fontWeight='600' fill={c(r)} {...datum(r, 'a')}>{(r.a > 0 ? '+' : '') + neg(r.a.toFixed(1))}</text>}</g>)}")


def thousand(J):
    import numpy as np
    f, rng, hurt = J["risk"]["fifths"], np.random.default_rng(4), []
    for g, k in enumerate(("1", "5")):
        hurt += [{"g": g, "i": int(i)} for i in sorted(rng.choice(1000, round(f[k]["rate"]), replace=False))]
    groups = [{"g": 0, "n": "Lowest-risk fifth"}, {"g": 1, "n": "Highest-risk fifth"}]
    write(14, "a-thousand-games", "You can rank the risk. You cannot name the player.",
          "Each dot is one player in one game, 1,000 in each group. Red: a new long injury.", 400, {"groups": groups, "hurt": hurt},
          "const x = (g, i) => 6 + g * 392 + (i % 40) * 9, y = i => 118 + Math.floor(i / 40) * 11; ",
          "{groups.map(q => <g key={q.n}><text x={x(q.g, 0) - 6} y='94' fontWeight='600' fill='@INK' {...datum(q, 'n')}>{`${q.n}: ${hurt.filter(h => h.g === q.g).length} in 1,000`}</text>{Array.from({length: 1000}, (_, i) => <circle key={i} cx={x(q.g, i)} cy={y(i)} r='2.2' fill='@GREY' fillOpacity='0.6' />)}</g>)}"
          "{hurt.map(h => <circle key={`${h.g}-${h.i}`} cx={x(h.g, h.i)} cy={y(h.i)} r='5' fill='@HURT' {...datum(h)} />)}")


def three_questions(R, M, J):
    s, p = R["sample"], M["games"]
    first = M["by_season"]["2020"]["trained_on"]
    data = [
        {"i": 0, "q": "1. What does a tired night cost?", "m": "Linear model of the final margin", "all": p + first, "used": s["used"],
         "u": f"{s['used']:,} games", "o": f"Left out: {p + first - s['games']} playoff games, {s['neutral']} at neutral venues, {s['first_home_games']} where the home team had no earlier game"},
        {"i": 1, "q": "2. Does the schedule help a forecast?", "m": "XGBoost and logistic regression", "all": p + first, "used": p,
         "u": f"{p:,} games forecast", "o": f"Only learned from: {first:,} games in 2018-19 and 2019-20. Playoffs included"},
        {"i": 2, "q": "3. Do tired nights hurt more players?", "m": "Logistic regression of new long injuries", "all": J["everyone"]["player_games"],
         "used": J["player_games"], "u": f"{J['player_games']:,} player-games", "o": f"Left out: {J['everyone']['player_games'] - J['player_games']:,} by players who average under 15 minutes"}]
    write(2, "three-questions", "One set of games, three questions", "Blue: what went into each analysis. Grey: what stayed out, and why.", 366, {"rows": data},
          "const y = r => 84 + r.i * 98; ",
          "{rows.map(r => <g key={r.q}><text x='0' y={y(r)} fontWeight='600' fontSize='15.5' fill='@INK' {...datum(r, 'q')}>{r.q}</text><text x='760' y={y(r)} textAnchor='end' fill='@QUIET' {...datum(r, 'm')}>{r.m}</text>"
          "<rect x='0' y={y(r) + 12} width='760' height='32' rx='3' fill='@GREY' fillOpacity='0.4' {...datum(r, 'all')} /><rect x='0' y={y(r) + 12} width={760 * r.used / r.all} height='32' rx='3' fill='@TIRED' {...datum(r, 'used')}><title>{`${r.u} of ${r.all.toLocaleString('en-US')}`}</title></rect>"
          "<text x='12' y={y(r) + 33} fontWeight='600' fill='@PAPER' {...datum(r, 'u')}>{r.u}</text><text x='0' y={y(r) + 63} fontSize='13' fill='@QUIET' {...datum(r, 'o')}>{r.o}</text></g>)}")


INPUT = {"margin_per_game_diff": "Point difference per game", "elo_diff_home_adj": "Elo difference", "injury_advantage_mpg": "Minutes missing, difference",
         "win_pct_before_home": "Home win share", "elo_home": "Home Elo", "win_pct_diff": "Win share, difference", "rest_days_away": "Visitor’s rest days",
         "out_mpg_away": "Visitor’s missing minutes", "rest_adv_x_travel_adv": "Rest and trip, combined", "out_mpg_home": "Home missing minutes",
         "elo_diff_x_injury_adv": "Elo and absences, combined", "elo_away": "Visitor’s Elo", "rest_advantage_days": "Rest days, difference",
         "b2b_prev14_diff": "Back-to-backs, last 14 days", "win_pct_before_away": "Visitor’s win share"}
KIND = {"strength": "s", "availability": "a", "schedule": "b"}
KINDS = [{"k": "s", "n": "Strength"}, {"k": "a", "n": "Who is out"}, {"k": "b", "n": "Schedule"}]
FILL = "const fill = k => k === 'b' ? '@TIRED' : k === 'a' ? '@GREY' : '@INK'; "


def one_forecast(M):
    from model_report import GROUP
    import math
    e = M["example"]
    h, v = CITY[e["home"]], CITY[e["away"]]
    chance = lambda z: 100 / (1 + math.exp(-z))
    start = e["line"][0]["p"] * 100
    z0 = math.log(start / (100 - start))
    t = {r["ID"]: r for r in e["first_tree"]}
    mine, missing = (next(i["value"] for i in e["inputs"] if i["k"] == t[k]["Feature"]) for k in ("0-0", "0-1"))
    # The words in panel a rely on these three questions.
    assert [t[k]["Feature"] for k in ("0-0", "0-1", "0-2")] == ["margin_per_game_diff", "injury_advantage_mpg", "margin_per_game_diff"]
    leaf = lambda k: round(chance(z0 + t[k]["Gain"]) - start, 1)
    out, mid, hi = t["0-1"]["Split"], t["0-0"]["Split"], t["0-2"]["Split"]
    at = [mine < mid and missing < out, mine < mid, mine < hi, True].index(True)
    f1 = lambda x: f"{x:+.1f}".replace("-", "−")
    leaves = [{"i": i, "n": n, "v": leaf(k), "on": int(i == at)} for i, (k, n) in enumerate(
        (("0-3", f"{-out:.0f} minutes or more"), ("0-4", "fewer, or none"), ("0-5", f"{f1(mid)} to {f1(hi)}"), ("0-6", f"{f1(hi)} or better")))]
    ask = [{"i": 0, "x": 380, "y": 104, "w": 216, "t": f"Point difference below {f1(mid)}?", "on": 1},
           {"i": 1, "x": 190, "y": 164, "w": 196, "t": f"{-out:.0f} more minutes missing?", "on": int(at < 2)},
           {"i": 2, "x": 570, "y": 164, "w": 216, "t": f"Point difference below {f1(hi)}?", "on": int(at > 1)}]
    line = [{"n": r["n"], "p": round(r["p"] * 100, 2)} for r in e["line"]]
    low = min(line, key=lambda r: r["p"])
    marks = [{"n": 0, "p": line[0]["p"], "t": f"{line[0]['p']:.0f}%, an average home team", "k": "start"}, {**low, "t": f"{low['p']:.0f}% after {low['n']} trees", "k": "mid"},
             {**line[-1], "t": f"{line[-1]['p']:.0f}%", "k": "end"}]
    slope = e["p"] * (1 - e["p"]) * 100
    show = lambda k, x: {"elo_home": f"{x:.0f}", "elo_diff_home_adj": f1(x)[:-2], "injury_advantage_mpg": f"{-x:+.0f}".replace("-", "−"), "rest_days_away": f"{x:.0f}",
                         "rest_advantage_days": f"{x:+.0f}", "out_mpg_away": f"{x:.0f}", "margin_per_game_diff": f1(x)}.get(k, "")
    keep = e["inputs"][:9]
    push = [{"i": i, "n": INPUT[r["k"]].replace("Home", f"{h}’s").replace("Visitor’s", f"{v}’s"), "u": show(r["k"], r["value"]), "v": round(r["push"] * slope, 2),
             "k": KIND[GROUP[r["k"]]]} for i, r in enumerate(keep)]
    rest = sum(r["push"] for r in e["inputs"][9:]) * slope
    push.append({"i": 9, "n": f"The other {len(e['inputs']) - 9} inputs", "u": "", "v": round(rest, 2), "k": "o"})
    day = date.fromisoformat(e["date"])
    write(3, "one-forecast", f"How the model got to {e['p'] * 100:.0f}% for one game",
          f"{h} at home to {v}, {day.day} {MONTHS[day.month - 1]} {day.year}. {v} played the night before, {h} had two days off.", 962,
          {"ask": ask, "leaves": leaves, "line": line, "marks": marks, "push": push, "kinds": KINDS},
          SIGN + FILL + "const lx = r => 95 + r.i * 190, X = n => 40 + n * 1.4, Y = v => 556 - (v - 40) * 11.6, P = v => 520 + v * 33, yy = r => 648 + r.i * 31; "
          "const arrow = r => { const a = P(0), b = P(r.v), d = r.v < 0 ? -1 : 1, w = Math.min(9, Math.abs(b - a)), m = yy(r); return `M${a} ${m - 9}L${b - d * w} ${m - 9}L${b} ${m}L${b - d * w} ${m + 9}L${a} ${m + 9}Z`; }; ",
          f"<text data-claude-text-id='a' x='0' y='78' fontWeight='600' fill='@INK'>a. The first tree. {h} are {abs(mine):.1f} points a game {'worse' if mine < 0 else 'better'}, with {abs(missing):.0f} {'more' if missing < 0 else 'fewer'} minutes missing.</text>"
          "{ask.filter(r => r.i > 0).map(r => <line key={`e${r.i}`} x1='380' y1='118' x2={r.x} y2={r.y - 14} strokeWidth={r.on ? 3 : 1.2} stroke={r.on ? '@INK' : '@AXIS'} />)}"
          "{leaves.map(r => <line key={`l${r.i}`} x1={r.i < 2 ? 190 : 570} y1='178' x2={lx(r)} y2='212' strokeWidth={r.on ? 3 : 1.2} stroke={r.on ? '@INK' : '@AXIS'} />)}"
          "{ask.map(r => <g key={r.t}><rect x={r.x - r.w / 2} y={r.y - 14} width={r.w} height='28' rx='14' fill='@PAPER' strokeWidth={r.on ? 2.2 : 1.2} stroke={r.on ? '@INK' : '@AXIS'} /><text x={r.x} y={r.y + 5} textAnchor='middle' fill='@INK' {...datum(r, 't')}>{r.t}</text></g>)}"
          "<text data-claude-text-id='yes' x='262' y='134' textAnchor='end' fontSize='13' fill='@QUIET'>yes</text><text data-claude-text-id='no' x='498' y='134' fontSize='13' fill='@QUIET'>no</text>"
          "{leaves.map(r => <g key={r.n}><rect x={lx(r) - 80} y='212' width='160' height='50' rx='4' fill={r.on ? '@INK' : '@GREY'} fillOpacity={r.on ? 1 : 0.22} /><text x={lx(r)} y='233' textAnchor='middle' fontWeight='600' fill={r.on ? '@PAPER' : '@INK'} {...datum(r, 'v')}>{`${sg(r.v)} points`}</text><text x={lx(r)} y='252' textAnchor='middle' fontSize='13' fill={r.on ? '@PAPER' : '@QUIET'} {...datum(r, 'n')}>{r.n}</text></g>)}"
          f"<text data-claude-text-id='b' x='0' y='306' fontWeight='600' fill='@INK'>b. {h}’s win chance as the 500 trees are added up</text>"
          "<g data-claude-anchor='chance-axis'>{[40, 45, 50, 55, 60].map(v => <g key={v}><line x1='40' x2='740' y1={Y(v)} y2={Y(v)} stroke={v === 50 ? '@AXIS' : '@GRID'} /><text x='34' y={Y(v) + 5} textAnchor='end' fontSize='13' fill='@QUIET'>{`${v}%`}</text></g>)}{[0, 100, 200, 300, 400, 500].map(v => <text key={`t${v}`} x={X(v)} y='578' textAnchor='middle' fontSize='13' fill='@QUIET'>{v === 0 ? '0 trees' : v}</text>)}</g>"
          "<path d={`M${line.map(r => `${X(r.n).toFixed(1)} ${Y(r.p).toFixed(1)}`).join('L')}`} fill='none' strokeWidth='3' stroke='@INK' strokeLinejoin='round' />"
          "{marks.map(r => <g key={r.k}><circle cx={X(r.n)} cy={Y(r.p)} r='6' fill={r.k === 'end' ? '@TIRED' : '@INK'} {...datum(r, 'p')} /><text x={r.k === 'end' ? X(r.n) : X(r.n) + (r.k === 'start' ? 12 : 0)} y={r.k === 'mid' ? Y(r.p) + 24 : Y(r.p) - 12} textAnchor={r.k === 'end' ? 'end' : r.k === 'mid' ? 'middle' : 'start'} fontWeight='600' fontSize={r.k === 'end' ? 18 : 14.5} fill={r.k === 'end' ? '@TIRED' : '@INK'} {...datum(r, 't')}>{r.t}</text></g>)}"
          "<text data-claude-text-id='why1' x='76' y='416' fill='@QUIET'>Strength and absences</text><text data-claude-text-id='why1b' x='76' y='434' fill='@QUIET'>come first.</text>"
          "<text data-claude-text-id='why2' x='300' y='514' fill='@QUIET'>Rest is learned later and lifts them back.</text>"
          "<text data-claude-text-id='c' x='0' y='616' fontWeight='600' fill='@INK'>c. The same forecast by input, largest first, in points of win chance</text>"
          "<g data-claude-anchor='legend'>{kinds.map((q, i) => <g key={q.k}><rect x={474 + i * 88 + (i > 1 ? 12 : 0)} y='605' width='11' height='11' rx='2' fill={fill(q.k)} /><text x={490 + i * 88 + (i > 1 ? 12 : 0)} y='615' fontSize='13' fill='@QUIET' {...datum(q, 'n')}>{q.n}</text></g>)}</g>"
          "<line x1={P(0)} x2={P(0)} y1='632' y2='942' stroke='@AXIS' />"
          "{push.map(r => <g key={r.n}><text x='0' y={yy(r) + 5} fill='@INK' {...datum(r, 'n')}>{r.n}{r.u === '' ? null : <tspan fill='@QUIET'>{`  ${r.u}`}</tspan>}</text><path d={arrow(r)} fill={r.k === 'o' ? '@PAPER' : fill(r.k)} strokeWidth={r.k === 'o' ? 1.5 : 0} stroke='@QUIET' {...datum(r, 'v')}><title>{`${r.n}: ${sg(r.v)} points`}</title></path><text x={P(r.v) + (r.v < 0 ? -7 : 7)} y={yy(r) + 5} textAnchor={r.v < 0 ? 'end' : 'start'} fontWeight='600' fill={r.k === 'b' ? '@TIRED' : '@INK'} {...datum(r, 'v')}>{sg(r.v)}</text></g>)}"
          f"<text data-claude-text-id='l' x='510' y='958' textAnchor='end' fontSize='13' fill='@QUIET'>← helps {v}</text><text data-claude-text-id='r' x='530' y='958' fontSize='13' fill='@QUIET'>helps {h} →</text>")


def eras(T):
    """Published numbers next to mine. Home court and the cost of a back-to-back, in points."""
    s = T["seasons"]
    old_home = [{"n": "Steenland and Deddens", "a": 1987, "b": 1995, "v": 6, "z": 3}, {"n": "Entine and Small", "a": 2004, "b": 2006, "v": 2.93, "z": 2.93},
                {"n": "Manner", "a": 2006, "b": 2014, "v": 2.7, "z": 2.7}]
    old_cost = [{"n": "Steenland and Deddens", "a": 1987, "b": 1995, "v": 1.35, "lo": 1.1, "hi": 1.6, "u": "1.1 to 1.6"},
                {"n": "Entine and Small", "a": 2004, "b": 2006, "v": 1.77, "lo": round(1.77 - 1.96 * 0.83, 2), "hi": round(1.77 + 1.96 * 0.83, 2), "u": "1.8"},
                {"n": "Manner", "a": 2006, "b": 2014, "v": 1.87, "lo": round(1.87 - 1.96 * 0.23, 2), "hi": round(1.87 + 1.96 * 0.23, 2), "u": "1.9"}]
    mine = [{"y": int(k), "c": round(v["cost"], 2), "lo": round(v["lo"], 2), "hi": round(v["hi"], 2), "h": round(v["home"], 2), "hl": round(v["home_lo"], 2), "hh": round(v["home_hi"], 2)}
            for k, v in s.items() if k.isdigit()]
    a = s["all"]
    whole = [{"c": round(a["cost"], 2), "lo": round(a["lo"], 2), "hi": round(a["hi"], 2), "h": round(a["home"], 2), "hl": round(a["home_lo"], 2), "hh": round(a["home_hi"], 2)}]
    write(5, "forty-seasons", "Home court has shrunk since 1987. The cost of a back-to-back has not.",
          "Points per game, from three older studies and from this one", 742, {"home": old_home, "cost": old_cost, "mine": mine, "whole": whole},
          "const x = y => 34 + (y - 1987) * 17.9, Y = v => 298 - v * 33, Z = v => 660 - v * 38, last = r => r.a === 1987; ",
          "<text data-claude-text-id='a' x='0' y='80' fontWeight='600' fill='@INK'>a. What playing at home is worth</text><text data-claude-text-id='b' x='0' y='404' fontWeight='600' fill='@INK'>b. What a back-to-back costs</text>"
          "<g data-claude-anchor='axes'>{[0, 2, 4, 6].map(v => <g key={v}><line x1='34' x2='758' y1={Y(v)} y2={Y(v)} stroke={v === 0 ? '@AXIS' : '@GRID'} /><text x='26' y={Y(v) + 5} textAnchor='end' fontSize='13' fill='@QUIET'>{v}</text></g>)}"
          "{[0, 2, 4, 6].map(v => <g key={`c${v}`}><line x1='34' x2='758' y1={Z(v)} y2={Z(v)} stroke={v === 0 ? '@AXIS' : '@GRID'} /><text x='26' y={Z(v) + 5} textAnchor='end' fontSize='13' fill='@QUIET'>{v}</text></g>)}"
          "{[1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025].map(v => <g key={`x${v}`}><text x={x(v)} y='360' textAnchor='middle' fontSize='13' fill='@QUIET'>{v}</text><text x={x(v)} y='698' textAnchor='middle' fontSize='13' fill='@QUIET'>{v}</text></g>)}</g>"
          "{home.map(r => <g key={r.n}><line x1={x(r.a)} x2={x(r.b)} y1={Y(r.v)} y2={Y(r.z)} strokeWidth='6' strokeLinecap='round' stroke='@GREY' {...datum(r, 'v')}><title>{`${r.n}: ${r.v}${r.v === r.z ? '' : ` to ${r.z}`} points`}</title></line><text x={last(r) ? x(r.a) + 78 : x(r.b)} y={last(r) ? Y(5) + 5 : Y(r.v) - 12} textAnchor={last(r) ? 'start' : 'end'} fill='@QUIET' {...datum(r, 'n')}>{last(r) ? `${r.n}: from about ${r.v} to ${r.z}` : `${r.n}: ${r.v.toFixed(1)}`}</text></g>)}"
          "{whole.map(r => <g key='wh'><rect x={x(2018)} y={Y(r.hh)} width={x(2027) - x(2018)} height={Y(r.hl) - Y(r.hh)} fill='@INK' fillOpacity='0.12' /><line x1={x(2018)} x2={x(2027)} y1={Y(r.h)} y2={Y(r.h)} strokeWidth='6' strokeLinecap='round' stroke='@INK' {...datum(r, 'h')} /><text x={x(2018) - 10} y={Y(r.h) + 5} textAnchor='end' fontWeight='600' fill='@INK' {...datum(r, 'h')}>{`This paper: ${r.h.toFixed(1)}`}</text></g>)}"
          "{mine.map(r => <g key={`h${r.y}`}><line x1={x(r.y + 0.5)} x2={x(r.y + 0.5)} y1={Y(r.hl)} y2={Y(r.hh)} strokeWidth='1.5' stroke='@INK' strokeOpacity='0.45' /><circle cx={x(r.y + 0.5)} cy={Y(r.h)} r='4' fill='@INK' {...datum(r, 'h')}><title>{`${r.y}-${String(r.y + 1).slice(2)}: ${r.h.toFixed(1)}`}</title></circle></g>)}"
          "{cost.map(r => <g key={`c${r.n}`}><rect x={x(r.a)} y={Z(r.hi)} width={x(r.b) - x(r.a)} height={Z(r.lo) - Z(r.hi)} rx='2' fill='@GREY' fillOpacity='0.35' /><line x1={x(r.a)} x2={x(r.b)} y1={Z(r.v)} y2={Z(r.v)} strokeWidth='6' strokeLinecap='round' stroke='@GREY' {...datum(r, 'v')}><title>{`${r.n}: ${r.u}`}</title></line><text x={last(r) ? x(r.a) : x(r.b)} y={last(r) ? Z(r.lo) + 19 : Z(r.hi) - 9} textAnchor={last(r) ? 'start' : 'end'} fill='@QUIET' {...datum(r, 'n')}>{`${r.n}: ${r.u}`}</text></g>)}"
          "{whole.map(r => <g key='wc'><rect x={x(2018)} y={Z(r.hi)} width={x(2027) - x(2018)} height={Z(r.lo) - Z(r.hi)} fill='@TIRED' fillOpacity='0.18' /><line x1={x(2018)} x2={x(2027)} y1={Z(r.c)} y2={Z(r.c)} strokeWidth='6' strokeLinecap='round' stroke='@TIRED' {...datum(r, 'c')} /><text x={x(2018) - 10} y={Z(3.3)} textAnchor='end' fontWeight='600' fill='@TIRED' {...datum(r, 'c')}>{`This paper: ${r.c.toFixed(1)}`}</text></g>)}"
          "{mine.map(r => <g key={`c${r.y}`}><line x1={x(r.y + 0.5)} x2={x(r.y + 0.5)} y1={Z(r.lo)} y2={Z(r.hi)} strokeWidth='1.5' stroke='@TIRED' strokeOpacity='0.5' /><circle cx={x(r.y + 0.5)} cy={Z(r.c)} r='4' fill='@TIRED' {...datum(r, 'c')}><title>{`${r.y}-${String(r.y + 1).slice(2)}: ${r.c.toFixed(1)}`}</title></circle></g>)}"
          "<text data-claude-text-id='note' x='0' y='730' fontSize='13' fill='@QUIET'>Dots: single seasons. Shaded: 95% interval, except for the first study, where it runs from home to visitor.</text>")


def tired_team(T):
    names = {"rtg": ("Points", "per 100 possessions"), "efg": ("Effective field goals", "% of shots"), "fg2": ("Two-pointers made", "% of attempts"),
             "fg3": ("Three-pointers made", "% of attempts"), "tov": ("Turnovers", "per 100 plays"), "orb": ("Offensive rebounds", "% of own misses"),
             "ftr": ("Free throws made", "per 100 shots"), "a3": ("Threes attempted", "% of shots")}
    side = lambda y, s: T["box"][y][s]
    data = []
    for i, (y, (n, u)) in enumerate(names.items()):
        a, d = side(y, "attack"), side(y, "defence")
        clear = lambda r: int(r["lo"] * r["hi"] > 0)
        data.append({"i": i, "n": n, "u": u, "a": round(a["b"], 2), "al": round(a["lo"], 2), "ah": round(a["hi"], 2), "ak": clear(a),
                     "d": round(d["b"], 2), "dl": round(d["lo"], 2), "dh": round(d["hi"], 2), "dk": clear(d)})
    panel = lambda c, b, lo, hi, k: (
        f"<g><line x1={{{c}(r.{lo})}} x2={{{c}(r.{hi})}} y1={{y(r)}} y2={{y(r)}} strokeWidth='7' strokeLinecap='round' stroke={{r.{k} ? '@TIRED' : '@GREY'}} strokeOpacity={{r.{k} ? 0.32 : 0.55}} />"
        f"<circle cx={{{c}(r.{b})}} cy={{y(r)}} r='6' fill={{r.{k} ? '@TIRED' : '@QUIET'}} {{...datum(r, '{b}')}}><title>{{`${{r.n}}: ${{sg(r.{b})}}`}}</title></circle>"
        f"<text x={{r.{k} ? {c}(r.{b}) : {c}(r.{hi}) + 9}} y={{r.{k} ? y(r) - 12 : y(r) + 5}} textAnchor={{r.{k} ? 'middle' : 'start'}} fontSize='13' fontWeight={{r.{k} ? '600' : '400'}} fill={{r.{k} ? '@TIRED' : '@QUIET'}} {{...datum(r, '{b}')}}>{{sg(r.{b})}}</text></g>")
    write(6, "tired-team", "Tired teams shoot worse, and their opponents shoot better",
          "Change on a back-to-back against the same team on a normal night. Blue: the 95% interval is clear of zero.", 532, {"rows": data},
          SIGN + "const A = v => 338 + v * 60, D = v => 622 + v * 60, y = r => 146 + r.i * 46; ",
          "<text data-claude-text-id='a' x='338' y='84' textAnchor='middle' fontWeight='600' fill='@INK'>When they attack</text><text data-claude-text-id='d' x='622' y='84' textAnchor='middle' fontWeight='600' fill='@INK'>When the opponent attacks</text>"
          "<g data-claude-anchor='x-axis'>{[-2, -1, 0, 1, 2].map(v => <g key={v}><line x1={A(v)} x2={A(v)} y1='100' y2='490' stroke={v === 0 ? '@AXIS' : '@GRID'} /><line x1={D(v)} x2={D(v)} y1='100' y2='490' stroke={v === 0 ? '@AXIS' : '@GRID'} /><text x={A(v)} y='510' textAnchor='middle' fontSize='13' fill='@QUIET'>{sg(v).replace('.0', '')}</text><text x={D(v)} y='510' textAnchor='middle' fontSize='13' fill='@QUIET'>{sg(v).replace('.0', '')}</text></g>)}</g>"
          "{rows.map(r => <g key={r.n}><text x='0' y={y(r) - 1} fontWeight='600' fill='@INK' {...datum(r, 'n')}>{r.n}</text><text x='0' y={y(r) + 16} fontSize='13' fill='@QUIET' {...datum(r, 'u')}>{r.u}</text>"
          + panel("A", "a", "al", "ah", "ak") + panel("D", "d", "dl", "dh", "dk") + "</g>)}")


def by_season(M):
    data = []
    for i, (k, v) in enumerate(M["by_season"].items()):
        x, g = v["xgboost"], v["logistic"]
        data.append({"i": i, "s": f"{k}-{(int(k) + 1) % 100}", "t": int(k), "a": round(x["auc"]["b"], 3), "lo": round(x["auc"]["lo"], 3), "hi": round(x["auc"]["hi"], 3),
                     "g": round(g["auc"]["b"], 3), "r": round(x["right"]["b"] * 100), "h": round(v["always_home"]["right"]["b"] * 100), "n": v["trained_on"], "k": ""})
    p, q = M["pooled"]["xgboost"], M["pooled"]["logistic"]
    data.append({"i": 7.35, "s": "All seven", "t": 0, "a": round(p["auc"]["b"], 3), "lo": round(p["auc"]["lo"], 3), "hi": round(p["auc"]["hi"], 3), "g": round(q["auc"]["b"], 3),
                 "r": round(p["right"]["b"] * 100), "h": round(M["pooled"]["always_home"]["right"]["b"] * 100), "n": 0, "k": "all"})
    years = [{"y": y, "n": f"’{y % 100}"} for y in range(2018, 2027)]
    write(7, "by-season", "Tested on seven seasons it had never seen",
          "Each row is one test. The model learned from the grey seasons and forecast the blue one.", 490, {"rows": data, "years": years},
          "const c = y => 86 + (y - 2018) * 27, x = v => 372 + (v - 0.6) * 1420, y = r => 128 + r.i * 38; ",
          "<g data-claude-anchor='heads'>{years.map(q => <text key={q.y} x={c(q.y) + 11} y='104' textAnchor='middle' fontSize='12.5' fill='@QUIET' {...datum(q, 'n')}>{q.n}</text>)}</g>"
          "<text data-claude-text-id='h1' x='86' y='82' fontWeight='600' fill='@INK'>Seasons used</text><text data-claude-text-id='h2' x='372' y='82' fontWeight='600' fill='@INK'>AUC (0.50 is a coin toss)</text><text data-claude-text-id='h3' x='760' y='82' textAnchor='end' fontWeight='600' fill='@INK'>Right</text>"
          "<g data-claude-anchor='auc-axis'>{[0.6, 0.65, 0.7, 0.75, 0.8].map(v => <g key={v}><line x1={x(v)} x2={x(v)} y1='110' y2='424' stroke='@GRID' /><text x={x(v)} y='104' textAnchor='middle' fontSize='12.5' fill='@QUIET'>{v.toFixed(2)}</text></g>)}</g>"
          "<line x1='0' x2='760' y1='388' y2='388' stroke='@AXIS' />"
          "{rows.map(r => <g key={r.s}><text x='0' y={y(r) + 5} fontWeight={r.k === 'all' ? '600' : '400'} fill='@INK' {...datum(r, 's')}>{r.s}</text>"
          "{years.map(q => r.k === 'all' || q.y > r.t ? null : <rect key={q.y} x={c(q.y)} y={y(r) - 11} width='22' height='22' rx='3' fill={q.y === r.t ? '@TIRED' : '@GREY'} fillOpacity={q.y === r.t ? 1 : 0.5} />)}"
          "<line x1={x(r.lo)} x2={x(r.hi)} y1={y(r)} y2={y(r)} strokeWidth='7' strokeLinecap='round' stroke='@TIRED' strokeOpacity='0.28' /><circle cx={x(r.a)} cy={y(r)} r='6' fill='@TIRED' {...datum(r, 'a')}><title>{`${r.s}, XGBoost: ${r.a.toFixed(3)}`}</title></circle>"
          "<circle cx={x(r.g)} cy={y(r)} r='5.5' fill='none' strokeWidth='2' stroke='@INK' {...datum(r, 'g')}><title>{`${r.s}, logistic regression: ${r.g.toFixed(3)}`}</title></circle>"
          "<text x='760' y={y(r) + 5} textAnchor='end' fontWeight='600' fill='@INK' {...datum(r, 'r')}>{`${r.r}%`}</text></g>)}"
          "<g data-claude-anchor='key'><circle cx='6' cy='452' r='6' fill='@TIRED' /><circle cx='266' cy='452' r='5.5' fill='none' strokeWidth='2' stroke='@INK' /></g><text data-claude-text-id='k1' x='18' y='457' fontSize='13' fill='@QUIET'>XGBoost, with its 95% interval</text><text data-claude-text-id='k2' x='278' y='457' fontSize='13' fill='@QUIET'>Logistic regression on the same inputs</text>"
          f"<text data-claude-text-id='k3' x='0' y='482' fontSize='13' fill='@QUIET'>Right: share of winners picked by XGBoost. Always picking the home team was right {M['pooled']['always_home']['right']['b'] * 100:.0f}% of the time.</text>")


def honest(M):
    c = [{"s": round(g["said"] * 100, 1), "w": round(g["won"] * 100, 1), "lo": round(g["lo"] * 100, 1), "hi": round(g["hi"] * 100, 1)} for g in M["calibration"]["xgboost"]["groups"]]
    label = {"[0.8, 1.0)": "Over 80%"}
    conf = [{"i": i, "n": label.get(g["k"], f"{float(g['k'][1:].split(',')[0]) * 100:.0f} to {float(g['k'].split(',')[1][:-1]) * 100:.0f}%"), "g": g["games"], "s": round(g["said"] * 100, 1),
             "r": round(g["right"] * 100, 1), "lo": round(g["lo"] * 100, 1), "hi": round(g["hi"] * 100, 1)} for i, g in enumerate(M["confidence"]["xgboost"])]
    write(8, "calibration", "The forecasts mean roughly what they say", f"{M['games']:,} games, each forecast from earlier seasons only. Lines: 95% interval.", 476, {"rows": c, "conf": conf},
          "const x = v => 44 + (v - 15) * 4.2, y = v => 420 - (v - 15) * 4.2, X = v => 512 + (v - 45) * 4.4, Y = r => 122 + r.i * 44; ",
          "<text data-claude-text-id='a' x='0' y='82' fontWeight='600' fill='@INK'>a. Home wins, forecast and actual</text><text data-claude-text-id='b' x='416' y='82' fontWeight='600' fill='@INK'>b. How often the favourite won</text>"
          "<g data-claude-anchor='axes'>{[20, 40, 60, 80].map(v => <g key={v}><line x1='44' x2={x(90)} y1={y(v)} y2={y(v)} stroke='@GRID' /><line x1={x(v)} x2={x(v)} y1={y(90)} y2='420' stroke='@GRID' /><text x='36' y={y(v) + 5} textAnchor='end' fontSize='13' fill='@QUIET'>{v}</text><text x={x(v)} y='438' textAnchor='middle' fontSize='13' fill='@QUIET'>{`${v}%`}</text></g>)}<line x1={x(15)} y1={y(15)} x2={x(90)} y2={y(90)} strokeWidth='1.5' strokeDasharray='5 4' stroke='@QUIET' /></g>"
          "{rows.map(r => <g key={r.s}><line x1={x(r.s)} x2={x(r.s)} y1={y(r.lo)} y2={y(r.hi)} strokeWidth='7' strokeLinecap='round' stroke='@TIRED' strokeOpacity='0.28' /><circle cx={x(r.s)} cy={y(r.w)} r='5.5' fill='@TIRED' {...datum(r, 'w')}><title>{`Forecast ${r.s}%, won ${r.w}%`}</title></circle></g>)}"
          "<text data-claude-text-id='p' x={x(88)} y={y(27)} textAnchor='end' fontSize='13' fill='@QUIET'>dashed: a perfect forecast</text><text data-claude-text-id='xa' x={x(52)} y='458' textAnchor='middle' fontSize='13' fill='@QUIET'>forecast chance, ten equal groups of games</text>"
          "<g data-claude-anchor='share-axis'>{[50, 60, 70, 80].map(v => <g key={v}><line x1={X(v)} x2={X(v)} y1='100' y2='414' stroke='@GRID' /><text x={X(v)} y='438' textAnchor='middle' fontSize='13' fill='@QUIET'>{`${v}%`}</text></g>)}</g>"
          "{conf.map(r => <g key={r.n}><text x='416' y={Y(r) + 1} fill='@INK' {...datum(r, 'n')}>{r.n}</text><text x='416' y={Y(r) + 17} fontSize='12.5' fill='@QUIET' {...datum(r, 'g')}>{`${r.g.toLocaleString('en-US')} games`}</text><line x1={X(r.lo)} x2={X(r.hi)} y1={Y(r)} y2={Y(r)} strokeWidth='7' strokeLinecap='round' stroke='@TIRED' strokeOpacity='0.28' /><line x1={X(r.s)} x2={X(r.s)} y1={Y(r) - 11} y2={Y(r) + 11} strokeWidth='2.5' stroke='@INK'><title>{`Forecast: ${r.s}%`}</title></line><circle cx={X(r.r)} cy={Y(r)} r='5.5' fill='@TIRED' {...datum(r, 'r')}><title>{`Right: ${r.r}%`}</title></circle><text x='760' y={Y(r) + 5} textAnchor='end' fontWeight='600' fill='@TIRED' {...datum(r, 'r')}>{`${r.r.toFixed(0)}%`}</text></g>)}"
          "<text data-claude-text-id='xb' x='760' y='458' textAnchor='end' fontSize='13' fill='@QUIET'>dot: how often it was right. Black mark: what it said</text>")


def leans_on(M):
    s = M["shap"]
    names = {"strength": "Strength: Elo, results so far, form", "availability": "Who is out", "schedule": "Schedule: rest, trips, time zones"}
    groups = [{"i": i, "n": n, "v": round(s["group_points"][k], 1), "k": KIND[k]} for i, (k, n) in enumerate(names.items())]
    strips, bins = [], []
    for i, r in enumerate(s["strips"]):
        most = max(b["n"] for b in r["bins"])
        strips.append({"i": i, "n": INPUT[r["k"]], "k": KIND[r["group"]]})
        bins += [{"i": i, "b": int(b["b"]), "h": round((b["n"] / most) ** 0.5, 3), "r": round(b["r"], 2), "k": KIND[r["group"]]} for b in r["bins"]]
    write(9, "leans-on", "Strength carries the forecast. The schedule adds about two points.",
          f"What moved {s['games']:,} forecasts from October 2025 on, by a model that had not seen those games", 700, {"groups": groups, "strips": strips, "bins": bins},
          FILL + "const g = r => 108 + r.i * 32, y = r => 262 + r.i * 33, x = v => 490 + v * 9.4; ",
          "<text data-claude-text-id='a' x='0' y='84' fontWeight='600' fill='@INK'>a. Average push on the win chance, in points</text>"
          "{groups.map(r => <g key={r.n}><text x='0' y={g(r) + 5} fill='@INK' {...datum(r, 'n')}>{r.n}</text><rect x='262' y={g(r) - 11} width={r.v * 31} height='22' rx='2' fill={fill(r.k)} {...datum(r, 'v')}><title>{`${r.n}: ${r.v} points`}</title></rect><text x={270 + r.v * 31} y={g(r) + 5} fontWeight='600' fill={r.k === 'b' ? '@TIRED' : '@INK'} {...datum(r, 'v')}>{r.v.toFixed(1)}</text></g>)}"
          "<text data-claude-text-id='b' x='0' y='226' fontWeight='600' fill='@INK'>b. The twelve inputs that moved it most</text>"
          "<line x1={x(0)} x2={x(0)} y1='240' y2='646' stroke='@AXIS' />"
          "{strips.map(r => <text key={r.n} x='0' y={y(r) + 5} fontWeight={r.k === 'b' ? '600' : '400'} fill={r.k === 'b' ? '@TIRED' : '@INK'} {...datum(r, 'n')}>{r.n}</text>)}"
          "{bins.map(r => <rect key={`${r.i}_${r.b}`} x={x(r.b) - 0.2} y={y(r) - 14 * r.h} width='9.8' height={28 * r.h} fill={r.k === 'b' ? '@TIRED' : '@INK'} fillOpacity={0.1 + 0.85 * r.r} {...datum(r, 'h')} />)}"
          "<text data-claude-text-id='l' x='480' y='664' textAnchor='end' fontSize='13' fill='@QUIET'>← helps the visitor</text><text data-claude-text-id='r' x='500' y='664' fontSize='13' fill='@QUIET'>helps the home team →</text>"
          "<text data-claude-text-id='n' x='0' y='692' fontSize='13' fill='@QUIET'>Height: how many games. Dark: a high value of that input. Pale: a low one. Blue names are schedule inputs.</text>")


def one_question_fig(R):
    q, g = R["one_question"], R["one_question"]["groups"]
    pct = lambda v: round(v * 100, 1)
    data = [{"i": i, "n": n, "u": f"{g[k]['games']:,} games", "f": pct(g[k]["without"]), "a": pct(g[k]["won"]), "lo": pct(g[k]["lo"]), "hi": pct(g[k]["hi"]),
             "w": pct(g[k]["with_flag"]), "k": c} for i, (k, n, c) in enumerate((("home", "Only the home team tired", "t"), ("visitor", "Only the visitor tired", "t"), ("same", "Neither, or both", "")))]
    gains = [{"i": i, "n": n, "v": round(q["gains"][k]["gain"] * 1000, 2), "lo": round(q["gains"][k]["lo"] * 1000, 2), "hi": round(q["gains"][k]["hi"] * 1000, 2), "k": c}
             for i, (k, n, c) in enumerate((("S -> S+schedule", "All 26 schedule variables", ""), ("S -> S+flag", "One question: who is tired?", "t"), ("S -> SA", "The injury list", "")))]
    write(10, "one-question", "One question about rest did more than 26 variables",
          f"{q['games']:,} games, each forecast from earlier seasons only", 610, {"rows": data, "gains": gains},
          SIGN + "const x = v => 250 + (v - 43) * 22, y = r => 146 + r.i * 84, X = v => 262 + (v + 3) * 22.5, Y = r => 468 + r.i * 38; ",
          "<text data-claude-text-id='a' x='0' y='82' fontWeight='600' fill='@INK'>a. Home wins, against a forecast that knows nothing about the schedule</text>"
          "<g data-claude-anchor='x-axis'>{[45, 50, 55, 60, 65].map(v => <g key={v}><line x1={x(v)} x2={x(v)} y1='100' y2='356' stroke='@GRID' /><text x={x(v)} y='376' textAnchor='middle' fontSize='13' fill='@QUIET'>{`${v}%`}</text></g>)}</g>"
          "{rows.map(r => { const c = r.k === 't' ? '@TIRED' : '@QUIET', d = r.a < r.f ? -1 : 1; return <g key={r.n}><text x='0' y={y(r)} fontWeight='600' fill='@INK' {...datum(r, 'n')}>{r.n}</text><text x='0' y={y(r) + 19} fontSize='13' fill='@QUIET' {...datum(r, 'u')}>{r.u}</text>"
          "<rect x={x(r.lo)} y={y(r) - 13} width={x(r.hi) - x(r.lo)} height='26' rx='13' fill={c} fillOpacity='0.16' />"
          "{r.k === 't' ? <g><line x1={x(r.f) + d * 9} x2={x(r.a) - d * 18} y1={y(r)} y2={y(r)} strokeWidth='3' stroke={c} /><path d={`M${x(r.a) - d * 10} ${y(r)}l${-d * 10} -6v12Z`} fill={c} /></g> : null}"
          "<line x1={x(r.w)} x2={x(r.w)} y1={y(r) - 17} y2={y(r) + 17} strokeWidth='2.5' stroke='@INK'><title>{`With the question: ${r.w}%`}</title></line>"
          "<circle cx={x(r.f)} cy={y(r)} r='7' fill='@PAPER' strokeWidth='2.5' stroke='@QUIET' {...datum(r, 'f')}><title>{`Forecast: ${r.f}%`}</title></circle><circle cx={x(r.a)} cy={y(r)} r='8' fill={c} {...datum(r, 'a')}><title>{`Actual: ${r.a}%`}</title></circle>"
          "{r.k === 't' ? <g><text x={x(r.f)} y={y(r) - 22} textAnchor='middle' fill='@QUIET' {...datum(r, 'f')}>{`forecast ${r.f.toFixed(0)}%`}</text><text x={x(r.a)} y={y(r) + 35} textAnchor='middle' fontSize='17' fontWeight='600' fill={c} {...datum(r, 'a')}>{`won ${r.a.toFixed(0)}%`}</text></g> : <text x={x(r.a)} y={y(r) + 33} textAnchor='middle' fill='@QUIET' {...datum(r, 'a')}>{`forecast ${r.f.toFixed(0)}%, won ${r.a.toFixed(0)}%`}</text>}</g>; })}"
          "<text data-claude-text-id='t' x='0' y='396' fontSize='13' fill='@QUIET'>Black mark: the forecast once it is told which team is tired.</text>"
          "<text data-claude-text-id='b' x='0' y='436' fontWeight='600' fill='@INK'>b. Drop in log loss, times 1,000, when each is added to team strength</text>"
          "<g data-claude-anchor='gain-axis'>{[0, 4, 8, 12, 16].map(v => <g key={v}><line x1={X(v)} x2={X(v)} y1='450' y2='566' stroke={v === 0 ? '@AXIS' : '@GRID'} /><text x={X(v)} y='586' textAnchor='middle' fontSize='13' fill='@QUIET'>{v}</text></g>)}</g>"
          "{gains.map(r => <g key={r.n}><text x='0' y={Y(r) + 5} fontWeight={r.k === 't' ? '600' : '400'} fill='@INK' {...datum(r, 'n')}>{r.n}</text><line x1={X(r.lo)} x2={X(r.hi)} y1={Y(r)} y2={Y(r)} strokeWidth='7' strokeLinecap='round' stroke={r.k === 't' ? '@TIRED' : '@GREY'} strokeOpacity={r.k === 't' ? 0.32 : 0.6} /><circle cx={X(r.v)} cy={Y(r)} r='6' fill={r.k === 't' ? '@TIRED' : '@QUIET'} {...datum(r, 'v')} /><text x={X(r.hi) + 12} y={Y(r) + 5} fontWeight='600' fill={r.k === 't' ? '@TIRED' : '@INK'} {...datum(r, 'v')}>{sg(r.v)}</text></g>)}"
          "<text data-claude-text-id='g' x='760' y='606' textAnchor='end' fontSize='13' fill='@QUIET'>better forecasts →</text>")


def injury_rates(J):
    m, heads, bars = J["more"], [], []
    blocks = (
        (0, 0, "Rest before the game", [(n, J["by_rest"][k], c) for k, n, c in (("b2b34", "Back-to-back, 3 in 4", "t"), ("b2b", "Other back-to-back", "t"), ("t34", "Third in four, rested", ""),
                                                                              ("rest1", "One rest day", ""), ("rest2", "Two rest days", ""), ("rest3", "Three or more", ""))]),
        (0, 1, "Last week against a normal week *", [(n, m["by_ratio"][n[0].lower() + n[1:]], "") for n in ("Under 0.8", "0.8 to 1.0", "1.0 to 1.3", "1.3 to 1.5", "Over 1.5")]),
        (1, 0, "Short absences, last four weeks *", [(n, m["by_short"][k], c) for k, n, c in (("0", "None", ""), ("1", "One", "h"), ("2", "Two or more", "h"))]),
        (1, 1, "Long injuries last season", [(n, J["by_history"][k], c) for k, n, c in (("0", "None", ""), ("1", "One", "h"), ("2", "Two or more", "h"))]),
        (1, 2, "Usual minutes", [(n, J["by_minutes"][k], c) for k, n, c in (("(14, 20]", "15 to 20", ""), ("(20, 25]", "20 to 25", ""), ("(25, 30]", "25 to 30", "h"), ("(30, 48]", "Over 30", "h"))]))
    y = [116, 116]
    for c, _, title, items in blocks:
        heads.append({"c": c, "y": y[c], "t": title})
        for i, (n, r, k) in enumerate(items):
            bars.append({"c": c, "y": y[c] + 14 + i * 29, "n": n, "r": round(r["rate"], 1), "lo": round(r["lo"], 1), "hi": round(r["hi"], 1), "k": k})
        y[c] += 14 + len(items) * 29 + (30 if c else 38)
    write(13, "injury-rates", "Rest did not separate the injured. History did.",
          "New injuries of more than seven days per 1,000 player-games. All bars share one scale. Lines: 95% interval.", 536, {"heads": heads, "rows": bars},
          "const L = r => r.c === 0 ? 156 : 502, S = 3.65; ",
          "<text data-claude-text-id='l' x='0' y='84' fontSize='15.5' fontWeight='600' fill='@TIRED'>Schedule and workload: flat</text><text data-claude-text-id='r' x='398' y='84' fontSize='15.5' fontWeight='600' fill='@HURT'>The player’s history and role: not flat</text>"
          "{heads.map(h => <text key={h.t} x={h.c * 398} y={h.y} fontWeight='600' fill='@INK' {...datum(h, 't')}>{h.t}</text>)}"
          "{rows.map(r => <g key={`${r.c}${r.y}`}><text x={r.c * 398} y={r.y + 15} fontSize='13.5' fill='@INK' {...datum(r, 'n')}>{r.n}</text><rect x={L(r)} y={r.y} width={r.r * S} height='20' rx='2' fill={r.k === 't' ? '@TIRED' : r.k === 'h' ? '@HURT' : '@GREY'} fillOpacity={r.k === '' ? 0.55 : 0.85} {...datum(r, 'r')}><title>{`${r.n}: ${r.r.toFixed(1)} (${r.lo.toFixed(1)} to ${r.hi.toFixed(1)})`}</title></rect><line x1={L(r) + r.lo * S} x2={L(r) + r.hi * S} y1={r.y + 10} y2={r.y + 10} strokeWidth='2' stroke='@INK' /><text x={r.hi > 50 ? L(r) + 8 : L(r) + 7 + r.hi * S} y={r.y + 15} fontWeight='600' fontSize='13.5' fill={r.hi > 50 ? '@PAPER' : r.k === 't' ? '@TIRED' : r.k === 'h' ? '@HURT' : '@INK'} {...datum(r, 'r')}>{r.r.toFixed(1)}</text></g>)}"
          "<text data-claude-text-id='n' x='0' y='530' fontSize='13' fill='@QUIET'>* From each team’s 13th game on. 1.0 is a week like the player’s last four.</text>")


def worth(R):
    w = R["win_chance"]["coefficients"]
    k = [{"home": round(w["home"], 5), "point": round(w["elo"] / R["win_chance"]["points_per_100_elo"], 5), "tired": round(-w["b2b34"], 5)}]
    cols = [{"i": i, "g": g, "n": n, "u": u} for i, (g, n, u) in enumerate(((-8, "Visitor better", "by 8 points"), (-4, "Visitor better", "by 4 points"), (0, "Even", "teams"),
                                                                            (4, "Home better", "by 4 points"), (8, "Home better", "by 8 points")))]
    lines = [{"i": i, "s": s, "n": n, "u": u} for i, (s, n, u) in enumerate(((-1, "Only the home team", "is tired"), (0, "Both rested,", "or both tired"), (1, "Only the visitor", "is tired")))]
    write(15, "worth", "What a tired night is worth, by how close the teams are",
          "Home team’s win chance. Tired: second night of a back-to-back and third game in four days.", 386, {"k": k, "cols": cols, "rows": lines},
          "const x = c => 150 + c.i * 123, y = r => 122 + r.i * 84; const p = (r, c) => k.reduce((s, q) => 100 / (1 + Math.exp(-(q.home + q.point * c.g + q.tired * r.s))), 0); const plus = v => `${Math.abs(v).toFixed(0)} ${v < 0 ? 'lower' : 'higher'}`; ",
          "{cols.map(c => <g key={c.g}><text x={x(c) + 58} y='86' textAnchor='middle' fontWeight='600' fill='@INK' {...datum(c, 'n')}>{c.n}</text><text x={x(c) + 58} y='105' textAnchor='middle' fontSize='13' fill='@QUIET' {...datum(c, 'u')}>{c.u}</text></g>)}"
          "{rows.map(r => <g key={r.s}><text x='0' y={y(r) + 34} fontWeight='600' fill='@INK' {...datum(r, 'n')}>{r.n}</text><text x='0' y={y(r) + 53} fontWeight='600' fill='@INK' {...datum(r, 'u')}>{r.u}</text>"
          "{cols.map(c => <g key={c.g}><rect x={x(c)} y={y(r)} width='117' height='78' rx='4' fill='@TIRED' fillOpacity={0.06 + 0.5 * Math.max(0, (p(r, c) - 25) / 60)} /><text x={x(c) + 58} y={y(r) + (r.s === 0 ? 47 : 41)} textAnchor='middle' fontSize='24' fontWeight='600' fill='@INK' {...datum(c, 'g')}>{`${p(r, c).toFixed(0)}%`}</text>"
          "{r.s === 0 ? null : <text x={x(c) + 58} y={y(r) + 62} textAnchor='middle' fontSize='13' fill='@INK'>{`${plus(Math.round(p(r, c)) - Math.round(p({s: 0}, c)))}`}</text>}</g>)}</g>)}")


if __name__ == "__main__":
    load = lambda n: json.load(open(f"results/{n}.json"))
    R, J, T, M = load("results"), load("injuries"), load("tired"), load("model")
    season_map()
    three_questions(R, M, J)
    one_forecast(M)
    cost(R)
    eras(T)
    tired_team(T)
    by_season(M)
    honest(M)
    leans_on(M)
    one_question_fig(R)
    san_antonio(R)
    brooklyn(R)
    injury_rates(J)
    thousand(J)
    worth(R)
    print("figures/figure1.jsx to figure15.jsx written")
