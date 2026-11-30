"""Train the read-position answer lens at every collected visit (30-47) and compare visit sets.

    .venv/bin/python research/mid_lens.py [--epochs 40] [--retrain]

Why: on the 11-30 leaderboard, entries that read visits 34-40 score 7-10 points above those that do
not, and entries that read 43-46 score about 10 below. Our lenses so far read 36 and 43-47.

Trains one lens per visit on our first training set plus the broad one (as research/broad_lens.py
does), caches the weights in research/data/answer_lens-mid.safetensors, then reports:
- each visit alone, logit lens and trained lens, on the held-out families, dev chat and dev plain;
- fixed designs (v8, the leaders' visit sets), each readout either the logit or the trained lens;
- a greedy design search over (visit, lens) pairs, at most one lens per visit, at most 10 visits,
  choosing by the mean of held-out families and dev plain and chat.

Every design reads every visit at the read position, so it stays within LENS_RULES.md.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from answer_lens import HERE, MODEL_ID, VOCAB, Lens, lenses, load_states, pass_rate, target_mask, votes

WEIGHTS = HERE / "data" / "answer_lens-mid.safetensors"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    head = load_file(str(HERE / "data" / "unembed.safetensors"))
    unembed, gain = head["unembed"][:VOCAB].float().to(device), head["norm"].float().to(device)
    junk = torch.tensor(lenses.junk_ids(tokenizer, VOCAB))

    def jsonl(path):
        return {q["id"]: q for q in map(json.loads, open(path))}

    train_q = {**jsonl(HERE / "data" / "train" / "questions.jsonl"), **jsonl(HERE / "data" / "broad" / "questions.jsonl")}
    held_q = jsonl(HERE / "data" / "broad" / "heldout.jsonl")
    dev_q = jsonl(HERE / "data" / "dev" / "questions.jsonl")
    train_rows, visits = load_states(HERE / "data" / "states" / "train", train_q)
    train_rows += load_states(HERE / "data" / "states" / "broad", train_q)[0]
    held_rows, _ = load_states(HERE / "data" / "states" / "heldout", held_q)
    dev_rows, _ = load_states(HERE / "data" / "states" / "dev", dev_q)
    print(f"visits {visits[0]}-{visits[-1]}; train {len(train_rows)}, held-out {len(held_rows)}, dev {len(dev_rows)}", flush=True)

    def X(rows):
        return torch.stack([r["x"][:, 0] for r in rows]).float()  # read position: [N, visits, hidden]

    weights = {}
    if WEIGHTS.exists() and not args.retrain:
        t = load_file(str(WEIGHTS))
        for v in visits:
            if f"read.v{v}.U" in t:
                weights[v] = {n: t[f"read.v{v}.{n}"].float().to(device) for n in "UVb"}
    todo = [v for v in visits if v not in weights]
    if todo:
        X_train = X(train_rows)
        T_train = target_mask(tokenizer, train_q, [r["id"] for r in train_rows])
        keep = T_train.any(1)
        X_train, T_train = X_train[keep], T_train[keep].to(device)
        for visit in todo:
            lens = Lens(X_train.shape[-1], args.rank, unembed, gain).to(device)
            optimizer = torch.optim.AdamW(lens.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            x = X_train[:, visits.index(visit)].to(device)
            for _ in range(args.epochs):
                order = torch.randperm(len(x))
                for start in range(0, len(x), 128):
                    idx = order[start : start + 128]
                    logits = lens(x[idx])
                    t = T_train[idx]
                    loss = (torch.logsumexp(logits, -1) - torch.logsumexp(logits.masked_fill(~t, float("-inf")), -1)).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            print(f"  trained visit {visit}: final loss {loss.item():.2f}", flush=True)
            weights[visit] = {n: getattr(lens, n).detach() for n in "UVb"}
            save_file({f"read.v{v}.{n}": w[n].cpu().to(torch.bfloat16).contiguous() for v, w in weights.items() for n in "UVb"}, str(WEIGHTS))
        del X_train

    cache = {}

    def logits_of(h, w):
        s = h if w is None else h + (h @ w["U"]) @ w["V"].T + w["b"]
        s = s / s.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * gain
        return (s @ unembed.T).cpu().index_fill(1, junk, float("-inf"))

    splits = {}
    for name, rows, qs in (("held-out", held_rows, held_q),
                           ("dev chat", [r for r in dev_rows if dev_q[r["id"]]["style"] == "chat"], dev_q),
                           ("dev plain", [r for r in dev_rows if dev_q[r["id"]]["style"] == "plain"], dev_q)):
        ids = [r["id"] for r in rows]
        Xs = X(rows).to(device)
        table = {}
        with torch.no_grad():
            for visit in visits:
                h = Xs[:, visits.index(visit)]
                table[(visit, "L")] = votes(logits_of(h, None).topk(10).indices, qs, ids, tokenizer, cache)
                table[(visit, "T")] = votes(logits_of(h, weights[visit]).topk(10).indices, qs, ids, tokenizer, cache)
        gold = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in ids])
        splits[name] = (table, gold, [qs[i]["family"] for i in ids])

    def score(design):
        out = {}
        for name, (table, gold, fams) in splits.items():
            out[name] = pass_rate({k: table[k] for k in design}, design, gold, fams)[0]
        return out

    def fmt(design):
        s = score(design)
        mean = sum(s.values()) / len(s)
        return f"{mean:.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in s.items())

    print("\n== each visit alone (logit lens / trained lens)")
    for visit in visits:
        print(f"  {visit:>2}  L {fmt([(visit, 'L')])}\n      T {fmt([(visit, 'T')])}")

    def designs(vs, trained):
        return [(v, "T" if v in trained else "L") for v in vs]

    fixed = {
        "v8 (no 24): L 36,43,44,45,47 + T 46": designs([36, 43, 44, 45, 46, 47], {46}),
        "logit 34,36,38,39,40": designs([34, 36, 38, 39, 40], set()),
        "trained 34,36,38,39,40": designs([34, 36, 38, 39, 40], {34, 36, 38, 39, 40}),
        "trained 34-40": designs(range(34, 41), set(range(34, 41))),
        "trained 34-41": designs(range(34, 42), set(range(34, 42))),
        "trained 37-41 + L 44": designs([37, 38, 39, 40, 41, 44], {37, 38, 39, 40, 41}),
        "trained 34,36,39 + L 43-46": designs([34, 36, 39, 43, 44, 45, 46], {34, 36, 39}),
        "trained 34-40 + T 46": designs([34, 35, 36, 37, 38, 39, 40, 46], set(range(34, 41)) | {46}),
        "trained 32-41": designs(range(32, 42), set(range(32, 42))),
    }
    print("\n== fixed designs (mean, then each split)")
    for label, d in fixed.items():
        print(f"  {label:<40} {fmt(d)}")

    print("\n== greedy search (one lens per visit, at most 10 visits)")
    chosen = []
    for _ in range(10):
        best = None
        for visit in visits:
            if any(v == visit for v, _ in chosen):
                continue
            for kind in "LT":
                s = score(chosen + [(visit, kind)])
                m = sum(s.values()) / len(s)
                if best is None or m > best[0]:
                    best = (m, (visit, kind))
        chosen.append(best[1])
        print(f"  + {best[1][0]}{best[1][1]}  {fmt(chosen)}", flush=True)


if __name__ == "__main__":
    main()
