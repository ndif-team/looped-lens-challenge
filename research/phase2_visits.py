"""Compare fixed visit sets from the same readouts. No hidden score prediction.

Use research/data/proxy for archived v8 inputs. Optionally include a paired split
run with visit 5 added using the official runner. Lines are exact target appearances
without looking at distractors. The actual open-ended judge has different criteria.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from proxy.fit import OUT, QUESTIONS, checked_readouts
from score import norm, passes, read_jsonl, votes_of

CANDIDATES = [
    (5, 36, 46, 47), (24, 36, 43, 44, 45, 46, 47), (24, 36, 43, 44, 45, 46),
    (36, 43, 44, 45, 46), (43, 44, 45, 46, 47), (43, 44, 45, 46),
    (24, 36, 44, 45, 46), (24, 44, 45, 46), (36, 44, 45, 46), (44, 45, 46),
    (36, 45, 46), (36, 44, 46), (43, 45, 46), (44, 46), (45, 46), (46,),
]


def compare(rows, readouts, visits):
    families, pairs = defaultdict(list), defaultdict(list)
    lines = []
    for q in rows:
        selected = [r for r in readouts[q["id"]] if r["layer"] in visits]
        if len(selected) != len(visits):
            raise ValueError("missing a requested visit")
        passed = passes(q, votes_of(q, selected))
        families[q["family"]].append(passed)
        key = q.get("pair", q.get("prompt"))
        if key is not None:
            pairs[q["family"], key].append((q["style"], passed))
        target = norm(q["intermediate"])
        lines.extend(any(norm(t) == target for t in r["tokens"][:10]) for r in selected)
    complete = [all(v for _, v in p) for p in pairs.values()
                if len(p) == 2 and {style for style, _ in p} == {"chat", "plain"}]
    return mean(map(mean, families.values())), sum(complete), len(complete), mean(lines)


def display(name, rows, readouts):
    available = set.intersection(*({r["layer"] for r in line} for line in readouts.values()))
    print(f"\n{name} ({len(rows)} inputs)\n{'visits':<24} {'family mean':>12} {'both':>10} {'line hit':>10}")
    for candidate in CANDIDATES + [(v,) for v in sorted(available) if v != 46]:
        if not available.issuperset(candidate):
            continue
        score, both, n, line = compare(rows, readouts, candidate)
        label = ",".join(map(str, candidate))
        paired = f"{both}/{n}" if n else "-"
        print(f"{label:<24} {score:12.2%} {paired:>10} {line:10.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path, nargs=2, metavar=("QUESTIONS", "READOUTS"))
    args = parser.parse_args()
    for pattern in ("dev*", "heldout", "forms"):
        rows, readouts = [], {}
        for path in sorted(QUESTIONS.glob(f"{pattern}/questions.jsonl")):
            qs = read_jsonl(path)
            part = checked_readouts(qs, OUT / "v8" / path.parent.name / "readouts.jsonl")
            if readouts.keys() & part.keys():
                raise ValueError("overlapping part IDs")
            readouts.update(part)
            rows.extend(qs)
        if not rows:
            parser.error(f"no cached questions for {pattern}")
        display(pattern, rows, readouts)
    if args.extra:
        rows = read_jsonl(args.extra[0])
        display("extra", rows, checked_readouts(rows, args.extra[1]))


if __name__ == "__main__":
    main()
