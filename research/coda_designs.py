"""Designs from research/ndif_coda_eval.py's results, including same-visit ensembles.

    .venv/bin/python research/coda_designs.py

Readouts: C v (the trained coda lens at visit v), L v (the logit lens at v), and F v, one readout
that fuses C v and L v at the same visit and position, which LENS_RULES.md allows ("an ensemble of
lenses on the same visit and position, combined into one readout"). The fusion is reciprocal-rank
fusion of the two top-ten lists, the same rule for every prompt: a token's score is
sum over lenses of w / (k + rank), with w = 1 for the coda lens and ``--w`` for the logit lens.

Every subset of at most 5 readouts with distinct visits is scored on held-out families, dev chat
and dev plain; the best by held-out families (ties broken by the dev mean) and by the mean are printed.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from answer_lens import MODEL_ID, pass_rate, votes  # noqa: E402

EVAL = HERE / "data" / "coda_eval"


def fuse(a, b, w, k=2.0):
    """One top-ten list from two (reciprocal-rank fusion)."""
    score = {}
    for rank, t in enumerate(a.tolist()):
        score[t] = score.get(t, 0.0) + 1.0 / (k + rank)
    for rank, t in enumerate(b.tolist()):
        score[t] = score.get(t, 0.0) + w / (k + rank)
    return torch.tensor(sorted(score, key=lambda t: -score[t])[:10])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--w", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--max", type=int, default=5)
    parser.add_argument("--dir", default=str(EVAL), help="results directory (coda_eval_read for the read position)")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    cache = {}
    qs = {}
    for f in ("broad/heldout.jsonl", "dev/questions.jsonl"):
        qs.update({q["id"]: q for q in map(json.loads, open(HERE / "data" / f))})
    data = {}
    for f in sorted(Path(args.dir).glob("v*-*.pt")):
        d = torch.load(f)
        data.setdefault(f.stem.split("-", 1)[1], {})[d["visit"]] = d
    trained = sorted(set.intersection(*(set(v) for v in data.values())))
    print(f"trained visits with results on every split: {trained}")
    groups = {"held-out": ("heldout", lambda q: True), "dev chat": ("dev", lambda q: q["style"] == "chat"),
              "dev plain": ("dev", lambda q: q["style"] == "plain")}

    for w in args.w:
        tables = {}
        for name, (split, keep) in groups.items():
            by_visit = data[split]
            ids = sorted(i for i in set.intersection(*(set(by_visit[v]["results"]) for v in trained)) if keep(qs[i]))
            r0 = by_visit[trained[0]]["results"]
            gold = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in ids])
            fams = [qs[i]["family"] for i in ids]
            table = {}
            for v in r0[ids[0]]["plain"]:
                table[("L", v)] = votes(torch.stack([r0[i]["plain"][v] for i in ids]), qs, ids, tokenizer, cache)
            for v in trained:
                r = by_visit[v]["results"]
                table[("C", v)] = votes(torch.stack([r[i]["coda"] for i in ids]), qs, ids, tokenizer, cache)
                table[("F", v)] = votes(torch.stack([fuse(r[i]["coda"], r[i]["plain"][v], w) for i in ids]), qs, ids, tokenizer, cache)
            tables[name] = (table, gold, fams)
        keys = list(next(iter(tables.values()))[0])

        def score(design):
            return {n: pass_rate({k: t[k] for k in design}, list(design), g, f)[0] for n, (t, g, f) in tables.items()}

        results = []
        for size in range(1, args.max + 1):
            for design in itertools.combinations(keys, size):
                if len({v for _, v in design}) < size:
                    continue
                s = score(design)
                results.append((s, design))

        def show(label, s, d):
            names = " ".join(f"{k}{v}" for k, v in sorted(d, key=lambda x: x[1]))
            print(f"  {label:<10} {names:<28} held-out {s['held-out']:.3f}  dev chat {s['dev chat']:.3f}  dev plain {s['dev plain']:.3f}  mean {sum(s.values()) / 3:.3f}")

        print(f"\n== fusion weight for the logit lens: {w}")
        for v in trained:
            show("alone", score([("F", v)]), [("F", v)])
        for label, key in (("best held", lambda x: (x[0]["held-out"], x[0]["dev chat"] + x[0]["dev plain"])),
                           ("best mean", lambda x: sum(x[0].values()))):
            for s, d in sorted(results, key=key, reverse=True)[:4]:
                show(label, s, d)


if __name__ == "__main__":
    main()
