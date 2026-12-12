"""Which of our question families behave like each hidden leaderboard dataset?

    .venv/bin/python research/proxy/fit.py [--min-versions 6]

For the Phase 1 public datasets (A, B, C, D), we have leaderboard scores for
several versions of our entry, and research/proxy/run_versions.sh runs the same versions on our own
families. For every (dataset, family) pair this prints, across the versions that have both numbers:

- **r:** the Pearson correlation between the family's pass rate and the dataset's score, i.e.
  whether the family rises and falls with the dataset;
- **rho:** the same on ranks (Spearman), which a single outlying version moves less;
- **gap:** the mean absolute difference, i.e. whether the family is about as hard.

LOO shows the range of r when omitting one version at a time. These are exploratory
associations among related versions, not estimates of predictive accuracy. Exact matching
can differ from the leaderboard in either direction. Exclude training rows and historical
two-position entries by default.
"""

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "research"))
from score import read_jsonl, score  # noqa: E402

OUT = ROOT / "research" / "data" / "proxy" / "out"
QUESTIONS = ROOT / "research" / "data" / "proxy" / "questions"

# Snapshot 20261204T164535Z. Use the four-dataset starter and the original v8 run.
# Earlier D values in the feed were placeholders for a dataset that did not yet exist.
LEADERBOARD = {
    "starter": {"A": 0.67, "B": 0.5556, "C": 0.76, "D": 0.25},
    "cursor": {"A": 0.58, "B": 0.6111, "C": 0.79},
    "v2": {"A": 0.66, "B": 0.7667, "C": 0.71},
    "v4": {"A": 0.68, "B": 0.5667, "C": 0.75},
    "v5": {"A": 0.40, "B": 0.8222, "C": 0.35},
    "v6": {"A": 0.49, "B": 0.7222, "C": 0.74},
    "v7": {"A": 0.49, "B": 0.7444, "C": 0.73, "D": 0.23},
    "v8": {"A": 0.59, "B": 0.7444, "C": 0.75, "D": 0.26},
    "v9": {"A": 0.34, "B": 0.90, "C": 0.49, "D": 0.09},
}


def checked_readouts(questions, path):
    """Reject partial or stale parts instead of correlating different question sets."""
    ids = {q["id"] for q in questions}
    rows = read_jsonl(path)
    result = {r["id"]: r["readouts"] for r in rows}
    if not ids or len(ids) != len(questions) or len(rows) != len(result) or ids != result.keys():
        raise ValueError(f"{path}: expected one row per question, got {len(rows)} rows for {len(questions)} questions")
    for item_id, readouts in result.items():
        layers = [r["layer"] for r in readouts]
        if any(type(layer) is not int or not 0 <= layer < 48 for layer in layers):
            raise ValueError(f"{path}: invalid layer label for {item_id}")
        if not 1 <= len(layers) <= 10 or len(set(layers)) != len(layers):
            raise ValueError(f"{path}: invalid layer count or duplicate layers for {item_id}")
        for readout in readouts:
            tokens = readout["tokens"]
            if not isinstance(tokens, list) or not tokens or any(not isinstance(t, str) or len(t) > 64 for t in tokens):
                raise ValueError(f"{path}: invalid tokens for {item_id}")
    return result


def family_rates(version, parts):
    counts = defaultdict(lambda: [0, 0])
    for part, questions in parts.items():
        path = OUT / version / part / "readouts.jsonl"
        readouts = checked_readouts(questions, path)
        for family, value in score(questions, readouts).items():
            if family != "overall":
                counts[family][0] += value[0]
                counts[family][1] += value[1]
    return {f: p / n for f, (p, n) in counts.items()}


def leave_one_out(x, y):
    values = [pearson(x[:i] + x[i + 1:], y[:i] + y[i + 1:]) for i in range(len(x))]
    if not all(map(math.isfinite, values)):
        return "undefined"
    return f"{min(values):+.2f}..{max(values):+.2f}"


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sxy / (sx * sy) if sx and sy else float("nan")


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):  # average ranks for ties
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-versions", type=int, default=6)
    parser.add_argument("--min-questions", type=int, default=10)
    parser.add_argument("--include-training", action="store_true", help="include broadtrain for diagnostics only")
    parser.add_argument("--include-flagged", action="store_true", help="include cursor and v2 for historical comparisons")
    args = parser.parse_args()
    if args.min_versions < 3 or args.min_questions < 1:
        parser.error("need at least three versions and one question")
    parts = {path.parent.name: read_jsonl(path) for path in sorted(QUESTIONS.glob("*/questions.jsonl"))
             if args.include_training or path.parent.name != "broadtrain"}
    if not parts:
        parser.error(f"no question sets found under {QUESTIONS}")
    sizes = Counter(q["family"] for questions in parts.values() for q in questions)
    rates = {v: family_rates(v, parts) for v in LEADERBOARD if (OUT / v).exists()
             and (args.include_flagged or v not in ("cursor", "v2"))}
    if not rates:
        parser.error(f"no version results found under {OUT}")
    families = sorted(f for f in sizes if sizes[f] >= args.min_questions)
    print(f"question sets: {sorted(parts)}")
    print(f"below minimum size: {[(f, sizes[f]) for f in sorted(sizes) if f not in families]}")
    print(f"versions with results: {sorted(rates)}")

    print("\n== pass rate per family (exact matching), and the leaderboard")
    print(f"  {'':<9}" + "".join(f"{f[:8]:>9}" for f in families) + "      A     B     C     D")
    for v, r in rates.items():
        lb = LEADERBOARD[v]
        print(f"  {v:<9}" + "".join(f"{r.get(f, float('nan')):9.2f}" for f in families)
              + "".join(f"{lb.get(d, float('nan')):6.2f}" for d in "ABCD"))

    for dataset in "ABCD":
        versions = [v for v in rates if dataset in LEADERBOARD[v]]
        print(f"\n== Dataset {dataset} ({len(versions)} versions)")
        if len(versions) < args.min_versions:
            print("  too few versions to correlate; per-family numbers above are all there is")
            continue
        y = [LEADERBOARD[v][dataset] for v in versions]
        rows = []
        for f in families:
            x = [rates[v][f] for v in versions]
            r = pearson(x, y)
            if math.isfinite(r):
                gap = sum(abs(a - b) for a, b in zip(x, y)) / len(x)
                rows.append((r, pearson(ranks(x), ranks(y)), gap, f, leave_one_out(x, y)))
            else:
                print(f"  {f}: constant scores, correlation undefined")
        for r, rho, gap, f, loo in sorted(rows, reverse=True):
            print(f"  {f:<14} n {sizes[f]:3}  r {r:+.2f}  rho {rho:+.2f}  gap {gap:.2f}  LOO {loo}")


if __name__ == "__main__":
    main()
