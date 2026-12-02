"""Pass rates and swap-audit rates from research/ndif_coda_eval.py's results.

    .venv/bin/python research/coda_report.py

For every split (held-out families, dev chat, dev plain): each readout alone (C = trained coda lens
at a visit, L = plain logit lens at a visit, all at the question's one position), fixed designs,
and a greedy design search (one readout per visit, at most 10). For each trained visit, the swap
audit: the share of swapped readouts that name the donor's intermediate, and the host's.
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from answer_lens import MODEL_ID, pass_rate, votes  # noqa: E402

EVAL = HERE / "data" / "coda_eval"


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    cache = {}
    qs = {}
    for f in ("broad/heldout.jsonl", "dev/questions.jsonl"):
        qs.update({q["id"]: q for q in map(json.loads, open(HERE / "data" / f))})
    files = sorted(EVAL.glob("v*-*.pt"))
    data = {}
    for f in files:
        d = torch.load(f)
        split = f.stem.split("-", 1)[1]
        data.setdefault(split, {})[d["visit"]] = d
        print(f"{f.name}: lens after {d['steps']} steps, {len(d['results'])} questions")
    groups = {}
    if "heldout" in data:
        groups["held-out"] = ("heldout", lambda q: True)
    if "dev" in data:
        groups["dev chat"] = ("dev", lambda q: q["style"] == "chat")
        groups["dev plain"] = ("dev", lambda q: q["style"] == "plain")

    tables = {}
    for name, (split, keep) in groups.items():
        by_visit = data[split]
        common = set.intersection(*(set(d["results"]) for d in by_visit.values()))
        ids = sorted(i for i in common if keep(qs[i]))
        gold = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in ids])
        fams = [qs[i]["family"] for i in ids]
        table = {}
        for visit, d in by_visit.items():
            r = d["results"]
            table[("C", visit)] = votes(torch.stack([r[i]["coda"] for i in ids]), qs, ids, tokenizer, cache)
            for v in r[ids[0]]["plain"]:
                table[("L", v)] = votes(torch.stack([r[i]["plain"][v] for i in ids]), qs, ids, tokenizer, cache)
        tables[name] = (table, gold, fams, ids)

    def score(design):
        return {n: pass_rate({k: t[k] for k in design}, design, g, f)[0] for n, (t, g, f, _) in tables.items()}

    def fmt(design):
        s = score(design)
        return f"{sum(s.values()) / len(s):.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in s.items())

    keys = sorted(set.intersection(*(set(t) for t, *_ in tables.values())), key=lambda k: (k[1], k[0]))  # readouts every split has
    print("\n== each readout alone (mean, then each split)")
    for k in keys:
        print(f"  {k[0]}{k[1]:<3} {fmt([k])}")
    trained = sorted(v for kind, v in keys if kind == "C")
    print("\n== designs")
    designs = {
        "logit 36,42-47 at the ?": [("L", v) for v in [36, 42, 43, 44, 45, 46, 47]],
        "all trained coda visits": [("C", v) for v in trained],
        "coda (trained) + logit at the rest": [("C" if v in trained else "L", v) for v in [36, 42, 43, 44, 45, 46, 47]],
    }
    for label, d in designs.items():
        if not set(d) <= set(keys):
            continue
        print(f"  {label:<38} {fmt(d)}")
    print("\n== greedy (one readout per visit, at most 10)")
    chosen = []
    for _ in range(min(10, len({v for _, v in keys}))):
        best = max(((sum(score(chosen + [k]).values()), k) for k in keys if all(k[1] != c[1] for c in chosen)), default=None)
        if best is None:
            break
        chosen.append(best[1])
        print(f"  + {best[1][0]}{best[1][1]:<3} {fmt(chosen)}")

    if "heldout" in data or "dev" in data:
        print("\n== swap audit (share naming the donor's / the host's intermediate)")
        for split, by_visit in data.items():
            for visit, d in sorted(by_visit.items()):
                r = d["results"]
                ids = sorted(r)
                donors = [r[i]["donor"] for i in ids]
                sw = torch.stack([r[i]["swap"] for i in ids])
                as_donor = votes(sw, qs, donors, tokenizer, cache)
                as_host = votes(sw, qs, ids, tokenizer, cache)
                dg = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in donors])
                hg = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in ids])
                print(f"  {split:<8} v{visit}: donor {(as_donor == dg).float().mean():.2f}  host {(as_host == hg).float().mean():.2f}  (n {len(ids)})")


if __name__ == "__main__":
    main()
