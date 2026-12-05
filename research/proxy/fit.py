"""Which of our question families behave like each hidden leaderboard dataset?

    .venv/bin/python research/proxy/fit.py [--min-versions 6]

Each hidden dataset (A, B, C, D) holds one family of questions. We have leaderboard scores for
several versions of our entry, and research/proxy/run_versions.sh runs the same versions on our own
families. For every (dataset, family) pair this prints, across the versions that have both numbers:

- **r:** the Pearson correlation between the family's pass rate and the dataset's score, i.e.
  whether the family rises and falls with the dataset;
- **rho:** the same on ranks (Spearman), which a single outlying version moves less;
- **gap:** the mean absolute difference, i.e. whether the family is about as hard.

A good stand-in has high r and rho; a small gap is a bonus. With 6-9 versions a correlation is
noisy: treat r below about 0.7 as no evidence. Scoring is research/score.py's exact matching, so a
family can score a little below the leaderboard's judge.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "research"))
from score import passes, read_jsonl, votes_of  # noqa: E402

OUT = ROOT / "research" / "data" / "proxy" / "out"
QUESTIONS = ROOT / "research" / "data" / "proxy" / "questions"

# Leaderboard scores per version (agents/versions.md, agents/leaderboard.md). D only for versions
# submitted after D was added (11-28); the starter's D was never measured.
LEADERBOARD = {
    "starter": {"A": 0.66, "B": 0.56, "C": 0.77},
    "cursor": {"A": 0.58, "B": 0.61, "C": 0.79},
    "v2": {"A": 0.66, "B": 0.77, "C": 0.71},
    "v4": {"A": 0.68, "B": 0.57, "C": 0.75},
    "v5": {"A": 0.40, "B": 0.82, "C": 0.35},
    "v6": {"A": 0.49, "B": 0.72, "C": 0.74},
    "v7": {"A": 0.49, "B": 0.74, "C": 0.73, "D": 0.23},
    "v8": {"A": 0.59, "B": 0.74, "C": 0.75, "D": 0.26},
    "v9": {"A": 0.34, "B": 0.90, "C": 0.49, "D": 0.09},
}


def family_rates(version: str, questions: list[dict]) -> dict:
    """{family: pass rate} for one version, over every question directory it has finished."""
    readouts = {}
    for path in (OUT / version).glob("*/readouts.jsonl"):
        readouts.update({r["id"]: r["readouts"] for r in read_jsonl(path)})
    tally = defaultdict(lambda: [0, 0])
    for q in questions:
        if q["id"] not in readouts:
            continue
        t = tally[q["family"]]
        t[1] += 1
        t[0] += passes(q, votes_of(q, readouts[q["id"]]))
    return {f: p / n for f, (p, n) in tally.items() if n}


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
    parser.add_argument("--min-versions", type=int, default=6, help="skip datasets with fewer versions (D has 3)")
    args = parser.parse_args()
    questions = [q for path in sorted(QUESTIONS.glob("*/questions.jsonl")) for q in read_jsonl(path)]
    rates = {v: family_rates(v, questions) for v in LEADERBOARD if (OUT / v).exists()}
    rates = {v: r for v, r in rates.items() if r}
    families = sorted({f for r in rates.values() for f in r})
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
            if not all(f in rates[v] for v in versions):
                continue
            x = [rates[v][f] for v in versions]
            rows.append((pearson(x, y), pearson(ranks(x), ranks(y)), sum(abs(a - b) for a, b in zip(x, y)) / len(x), f))
        for r, rho, gap, f in sorted(rows, reverse=True):
            print(f"  {f:<14} r {r:+.2f}  rho {rho:+.2f}  gap {gap:.2f}")


if __name__ == "__main__":
    main()
