"""Replay one omitted visit at a time on cached exact-match votes, without NDIF.

    .venv/bin/python research/proxy/ablate.py [--version v8]

Gains and losses count questions. Pass rates give each family equal weight within a split.
Line hit rate counts individual readouts whose best exact option is correct. This diagnostic
still uses options, unlike the upstream open-ended judge.
The splits have already informed design choices and are not independent test sets.
"""

import argparse
from collections import Counter, defaultdict

from fit import OUT, QUESTIONS, checked_readouts, read_jsonl
from score import norm, passes, votes_of


def replay(questions, readouts):
    """Return (omitted visit, macro pass rate, gains, losses) including the full baseline."""
    layers = sorted(r["layer"] for r in readouts[questions[0]["id"]])
    if any(sorted(r["layer"] for r in row) != layers for row in readouts.values()):
        raise ValueError("visit ablation needs the same visits on every question")
    votes = [votes_of(q, readouts[q["id"]]) for q in questions]
    full = [passes(q, v) for q, v in zip(questions, votes)]
    sizes = Counter(q["family"] for q in questions)
    for omit in [None, *layers]:
        hits = Counter()
        gains = losses = 0
        for q, row, before in zip(questions, votes, full):
            after = passes(q, {k: v for k, v in row.items() if k != omit})
            hits[q["family"]] += after
            gains += after and not before
            losses += before and not after
        macro = sum(hits[f] / n for f, n in sizes.items()) / len(sizes)
        yield omit, macro, gains, losses


def line_hits(questions, readouts):
    """Share of correct votes among all lines, including abstentions in the denominator."""
    hits, total = Counter(), Counter()
    for q in questions:
        rows = readouts[q["id"]]
        votes = votes_of(q, rows)
        for row in rows:
            visit = row["layer"]
            hits[visit] += votes.get(visit) == q["intermediate"]
            total[visit] += 1
    return hits, total


def paired_report(questions, readouts, omit):
    """Compare a fixed omission on two variants of each question with a shared pair ID."""
    by_family = defaultdict(list)
    for q in questions:
        by_family[q["family"]].append(q)
    for name, group in [*by_family.items(), ("all", questions)]:
        pairs = defaultdict(list)
        misses = Counter()
        by_style = Counter()
        for q in group:
            rows = readouts[q["id"]]
            if len(rows) < 2 or omit not in {r["layer"] for r in rows}:
                raise ValueError(f"expected visit {omit} and at least one other visit")
            votes = votes_of(q, rows)
            before = passes(q, votes)
            votes.pop(omit, None)
            after = passes(q, votes)
            pairs[q["family"], q["pair"]].append((before, after))
            by_style[q.get("style", "all")] += after
            if not after:
                target = q["intermediate"]
                if target in votes.values():
                    misses["tie or vote loss"] += 1
                elif any(norm(t) == norm(target) for r in rows if r["layer"] != omit for t in r["tokens"][:10]):
                    misses["outranked"] += 1
                else:
                    misses["absent"] += 1
        if any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError("expected two questions per (family, pair)")
        hits, total = line_hits(group, readouts)
        before, after = zip(*(item for pair in pairs.values() for item in pair))
        pair_counts = [sum(all(item[i] for item in pair) for pair in pairs.values()) for i in (0, 1)]
        print(f"{name:15} passes {sum(before)} -> {sum(after)} / {len(group)}"
              f"  gained {sum(b and not a for a, b in zip(before, after))}"
              f"  lost {sum(a and not b for a, b in zip(before, after))}"
              f"  pairs {pair_counts[0]} -> {pair_counts[1]} / {len(pairs)}"
              f"  line hits {hits.total() / total.total():.4f} -> "
              f"{(hits.total() - hits[omit]) / (total.total() - total[omit]):.4f}")
        print(f"  after omission: passes by style {dict(by_style)}, misses {dict(misses)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v8")
    parser.add_argument("--paired", nargs=2, metavar=("QUESTIONS", "READOUTS"),
                        help="compare a fixed omission on paired JSONL data")
    parser.add_argument("--omit", type=int, default=47, help="visit to remove for --paired")
    args = parser.parse_args()
    if args.paired:
        questions = read_jsonl(args.paired[0])
        paired_report(questions, checked_readouts(questions, args.paired[1]), args.omit)
        return
    for pattern in ("dev*", "heldout", "forms"):
        questions, readouts = [], {}
        for path in sorted(QUESTIONS.glob(f"{pattern}/questions.jsonl")):
            part = read_jsonl(path)
            rows = checked_readouts(part, OUT / args.version / path.parent.name / "readouts.jsonl")
            if readouts.keys() & rows.keys():
                raise ValueError(f"{path}: duplicate IDs across parts")
            readouts.update(rows)
            questions.extend(part)
        if not questions:
            parser.error(f"missing {pattern} questions under {QUESTIONS}")
        print(f"{args.version} {pattern} ({len(questions)} questions)")
        hits, total = line_hits(questions, readouts)
        for omit, macro, gains, losses in replay(questions, readouts):
            label = "full" if omit is None else f"omit {omit}"
            lines = total.total() - total[omit]
            hit_rate = (hits.total() - hits[omit]) / lines if lines else float("nan")
            print(f"  {label:8} pass {macro:.4f}  gained {gains:3}  lost {losses:3}  line hits {hit_rate:.4f}")


if __name__ == "__main__":
    main()
