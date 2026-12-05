#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (JSON: snapshot_date + games with id, name, creator,
visits, favorites, avg_session_min, days_since_release, daily_visits[14])
and writes a ranked shortlist of at most 10 eligible game ids
(visits < 25,000), likeliest first, or an empty list when the week looks
like a week where nothing breaks out.

How it works
------------
1. Per-game features (25 in all): a robust recent level (median of
   the last 5 days, or the last day for games with <= 2 days of
   history), sustained growth (median of the last 5 days vs the 5
   before, and vs the first 5), spike size (last-day ratio capped
   at 5), favorites share, session length, age, days of history,
   and the visits still needed to reach 100,000.  Spike and growth
   features only count for games with enough history; new launches
   are judged on their last-day level plus session length and
   favorites share, and games with 1-5 days of history get two
   launch features: their mean daily level and their debut day.
2. A gradient-boosted tree ensemble of 5 models (fitted offline on
   the 12 public practice snapshots with different seeds, shipped
   as weights.json next to this file) turns the features into a
   breakout probability per game: the per-model probabilities are
   averaged.  A single-model weights file still loads and behaves
   exactly as before.
3. Week gate: the established games' (visits >= 25,000) total daily
   visits drift and their median growth separate weeks where nothing
   breaks out (both low) from weeks where games break out.  When the
   gate fires, the answer is the empty list, which is the only
   passing answer on such a week.
4. Otherwise the picks are the eligible games with probability at
   least 0.12, best first.  The list is short when few games clear
   the bar (at most 3 picks when 4 or fewer clear it, at most 6 when
   7 or fewer do, else 10): in a quiet week a short list scores far
   better than a long one when one of its picks is right.

Invocation: the grader runs one case at a time.  This program accepts
  python3 main.py <case-id>        reads /input/<id>.in, writes /output/<id>.out
  python3 main.py <in> <out>       reads <in>, writes <out>
  python3 main.py                  every /input/*.in -> /output/<id>.out
  (stdin JSON -> stdout JSON when no /input directory exists)
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories.
Only the standard library is used.  No network, no randomness: two
runs on the same input write identical bytes.
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
WEIGHTS_PATH = os.path.join(HERE, "weights.json")

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10
PROB_THRESHOLD = 0.12
# Week gate: a week where nothing breaks out has both a low drift of the
# established games' daily visits and a low median growth among them.
GATE_DRIFT = 0.97
GATE_MED_GROW = 0.95

# Feature order must match the order used when the weights were fitted.
FEATURES = [
    "level", "log_grow", "log_grow_long", "log_spike", "spike_big",
    "fav", "sess", "log_age", "old", "nz", "is_new", "new_sess",
    "new_fav", "new_level", "young_sess", "log_need", "slope7",
    "last_ratio", "peak_age", "log_trend3", "level_x_fav",
    "level_x_sess", "level_x_grow", "log_launch", "log_debut",
]


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def _logslope(days):
    """Log-linear slope per day over the given daily counts (zeros skipped)."""
    xs = []
    ys = []
    for i, x in enumerate(days):
        if x > 0:
            xs.append(i)
            ys.append(math.log(x))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return min(max(s, -0.3), 0.5)


def game_features(game):
    """The 25 features for one game record, in FEATURES order."""
    d = game["daily_visits"]
    v = game["visits"]
    nz = sum(1 for x in d if x > 0)
    med5 = _median(d[-5:])
    med_prev = _median(d[-10:-5]) if len(d) >= 10 else _median(d[:5])
    med_first5 = _median(d[:5])
    grow = (med5 + 1) / (med_prev + 1)
    grow_c = min(max(grow, 0.5), 4.0)
    grow_long = (med5 + 1) / (med_first5 + 1)
    grow_long_c = min(max(grow_long, 0.5), 4.0)
    # A one-day spike means nothing for a game with only a day or two
    # of history, so the spike feature only counts with >= 5 days.
    spike = max(d) / (med5 + 1) if nz >= 5 else 1.0
    peak_age = (len(d) - 1 - d.index(max(d))) / 13.0
    last3 = _median(d[-3:])
    prev3 = _median(d[-6:-3])
    trend3 = (last3 + 1) / (prev3 + 1)
    trend3_c = min(max(trend3, 0.5), 4.0)
    slope7 = _logslope(d[-7:])
    is_new = 1.0 if nz <= 2 else 0.0
    fav = game["favorites"] / v if v else 0.0
    sess = game["avg_session_min"]
    level = math.log((d[-1] if nz <= 2 else med5) + 1)
    log_grow = math.log(grow_c) if nz >= 10 else 0.0
    log_grow_long = math.log(grow_long_c) if nz >= 10 else 0.0
    log_trend3 = math.log(trend3_c) if nz >= 6 else 0.0
    # Launch strength: games with 1-5 days of history sit in a gap --
    # too old for the new-launch features (nz <= 2) and too young for
    # the growth features (nz >= 10).  Their mean daily level and
    # their debut day's visits carry the signal instead.
    nz_days = [x for x in d if x > 0]
    if 1 <= nz <= 5:
        log_launch = math.log(sum(nz_days) / len(nz_days) + 1)
        log_debut = math.log(nz_days[0] + 1)
    else:
        log_launch = 0.0
        log_debut = 0.0
    vals = {
        "level": level,
        "log_grow": log_grow,
        "log_grow_long": log_grow_long,
        "log_spike": math.log(spike),
        "spike_big": 1.0 if spike > 3 else 0.0,
        "fav": fav,
        "sess": sess,
        "log_age": math.log(game["days_since_release"]),
        "old": 1.0 if game["days_since_release"] > 60 else 0.0,
        "nz": nz,
        "is_new": is_new,
        "new_sess": sess if nz <= 2 else 0.0,
        "new_fav": fav if nz <= 2 else 0.0,
        "new_level": math.log(d[-1] + 1) if nz <= 2 else 0.0,
        "young_sess": sess if nz <= 5 else 0.0,
        "log_need": math.log(BREAKOUT_TARGET - v),
        "slope7": slope7,
        "last_ratio": min((d[-1] + 1) / (med5 + 1), 5.0),
        "peak_age": peak_age,
        "log_trend3": log_trend3,
        "level_x_fav": level * fav,
        "level_x_sess": level * sess / 20.0,
        "level_x_grow": level * log_grow,
        "log_launch": log_launch,
        "log_debut": log_debut,
    }
    return [vals[name] for name in FEATURES]


def week_gate(games):
    """True when the snapshot looks like a week where nothing breaks out.

    Uses only the established games (visits >= 25,000): their total
    daily visits drift from the first 7 days to the last 7, and their
    median per-game growth.  Both are low in a no-breakout week.
    """
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    if len(est) < 10:
        return False
    first = sum(sum(g["daily_visits"][:7]) for g in est)
    last = sum(sum(g["daily_visits"][7:]) for g in est)
    drift = last / max(1, first)
    grows = []
    for g in est:
        d = g["daily_visits"]
        m5 = _median(d[-5:])
        mp = _median(d[-10:-5]) if len(d) >= 10 else _median(d[:5])
        grows.append((m5 + 1) / (mp + 1))
    grows.sort()
    med_grow = grows[len(grows) // 2]
    return drift < GATE_DRIFT and med_grow < GATE_MED_GROW


def _tree_predict(node, x):
    # node: ["leaf", value] or ["split", feat_idx, threshold, left, right]
    while node[0] == "split":
        node = node[3] if x[node[1]] < node[2] else node[4]
    return node[1]


class Model:
    """Gradient-boosted trees loaded from weights.json."""

    def __init__(self, path=WEIGHTS_PATH):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        # Ensemble format: {"models": [{"base", "lr", "trees"} ...]}.
        # Old single-model files {"base", "lr", "trees"} still load.
        if "models" in data:
            self.models = [
                (m["base"], m["lr"], m["trees"]) for m in data["models"]
            ]
        else:
            self.models = [(data["base"], data["lr"], data["trees"])]

    def probability(self, features):
        # Average the per-model probabilities (probability-averaged
        # ensemble); a single-model file behaves exactly as before.
        probs = []
        for base, lr, trees in self.models:
            total = base
            for tree in trees:
                total += lr * _tree_predict(tree, features)
            if total >= 0:
                probs.append(1.0 / (1.0 + math.exp(-total)))
            else:
                e = math.exp(total)
                probs.append(e / (1.0 + e))
        return sum(probs) / len(probs)


def rank_snapshot(snapshot, model):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot["games"]
    if week_gate(games):
        return []
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        p = model.probability(game_features(game))
        if p >= PROB_THRESHOLD:
            scored.append((p, game["id"]))
    # Best first; the id breaks ties so the output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Short list when few games clear the bar: a quiet week scores far
    # better with 3 strong picks than with 10 diluted ones.
    if len(scored) <= 4:
        limit = 3
    elif len(scored) <= 7:
        limit = 6
    else:
        limit = MAX_PICKS
    return [gid for _, gid in scored[:limit]]


def run_case(input_path, output_path, model):
    with open(input_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_snapshot(snapshot, model)
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


def main(argv):
    model = Model()
    if len(argv) >= 3:
        run_case(argv[1], argv[2], model)
        return 0
    if len(argv) == 2:
        case = argv[1]
        if os.path.isfile(case):
            run_case(case, os.path.join(OUTPUT_DIR, "out.json"), model)
        else:
            stem = case[:-3] if case.endswith(".in") else case
            run_case(
                os.path.join(INPUT_DIR, case if case.endswith(".in") else case + ".in"),
                os.path.join(OUTPUT_DIR, stem + ".out"),
                model,
            )
        return 0
    if os.path.isdir(INPUT_DIR):
        names = sorted(n for n in os.listdir(INPUT_DIR) if n.endswith(".in"))
        for name in names:
            run_case(
                os.path.join(INPUT_DIR, name),
                os.path.join(OUTPUT_DIR, name[:-3] + ".out"),
                model,
            )
        return 0
    # No /input directory: read one snapshot from stdin, answer on stdout.
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot, model)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
