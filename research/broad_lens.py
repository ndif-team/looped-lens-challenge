"""Train the answer lens on broad questions and test it on families it never saw, with a gate.

    .venv/bin/python research/broad_lens.py [--visit 44] [--epochs 40] [--out research/data/answer_lens-broad.safetensors]

Trains the read-position lens at the given visits on our first training set plus the broad one
(research/make_broad_questions.py), then scores designs on
- **held-out families** (heldout.jsonl: colours, professions, translations, animal classes,
  comparisons), never trained on, our stand-in for unfamiliar hidden datasets (A, D);
- the **dev set** (our first 8 families, other entities).

Each design reads visits 36 and 43-47 at the read position (24 has no collected states), with the
logit lens everywhere except one trained visit. The trained visit's readout is either the trained
lens, or a **gated** one: the trained lens's top ten when its own top token has probability of at
least ``tau`` (after the junk filter), else the logit lens's top ten at the same visit and
position, which the rules allow as an ensemble of lenses on one visit. The same ``tau`` applies to
every prompt. It reports the first-generation lens (research/data/answer_lens-read.safetensors) too,
to check that the held-out families show the failure dataset A showed on the leaderboard.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from answer_lens import HERE, MODEL_ID, VOCAB, Lens, lenses, load_states, pass_rate, target_mask, votes

LOGIT_VISITS = [36, 43, 44, 45, 46, 47]


def rows_for(directory, questions):
    rows, visits = load_states(directory, questions)
    return rows, visits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--visit", type=int, nargs="+", default=[44], help="visits to train (each as its own lens)")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--taus", type=float, nargs="+", default=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    parser.add_argument("--out", type=Path, default=HERE / "data" / "answer_lens-broad.safetensors")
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
    train_rows, visits = rows_for(HERE / "data" / "states" / "train", train_q)
    broad_rows, _ = rows_for(HERE / "data" / "states" / "broad", train_q)
    held_rows, _ = rows_for(HERE / "data" / "states" / "heldout", held_q)
    dev_rows, _ = rows_for(HERE / "data" / "states" / "dev", dev_q)
    train_rows += broad_rows
    print(f"train {len(train_rows)} (first set + {len(broad_rows)} broad), held-out families {len(held_rows)}, dev {len(dev_rows)}")

    def X(rows):
        return torch.stack([r["x"][:, 0] for r in rows]).float()  # read position: [N, visits, hidden]

    X_train, ids_train = X(train_rows), [r["id"] for r in train_rows]
    T_train = target_mask(tokenizer, train_q, ids_train)
    keep = T_train.any(1)
    X_train, T_train = X_train[keep], T_train[keep]

    first_gen = {k: v.float().to(device) for k, v in load_file(str(HERE / "data" / "answer_lens-read.safetensors")).items()}
    new_weights, tensors = {}, {}
    for visit in args.visit:
        k = visits.index(visit)
        lens = Lens(X_train.shape[-1], args.rank, unembed, gain).to(device)
        optimizer = torch.optim.AdamW(lens.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        x, t = X_train[:, k].to(device), T_train.to(device)
        for _ in range(args.epochs):
            order = torch.randperm(len(x))
            for start in range(0, len(x), 128):
                idx = order[start : start + 128]
                logits = lens(x[idx])
                loss = (torch.logsumexp(logits, -1) - torch.logsumexp(logits.masked_fill(~t[idx], float("-inf")), -1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        print(f"  trained visit {visit}: final loss {loss.item():.2f}")
        new_weights[visit] = {"U": lens.U.detach(), "V": lens.V.detach(), "b": lens.b.detach()}
        for name in "UVb":
            tensors[f"read.v{visit}.{name}"] = getattr(lens, name).detach().cpu().to(torch.bfloat16).contiguous()
    save_file(tensors, str(args.out))

    cache = {}

    def logits_of(h, w):
        s = h if w is None else h + (h @ w["U"]) @ w["V"].T + w["b"]
        s = s / s.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * gain
        return (s @ unembed.T).cpu().index_fill(1, junk, float("-inf"))

    def tables(rows, qs):
        ids = [r["id"] for r in rows]
        Xs = X(rows).to(device)
        out = {"logit": {}, "first": {}, "new": {}}
        conf = {"first": {}, "new": {}}
        with torch.no_grad():
            for visit in LOGIT_VISITS:
                h = Xs[:, visits.index(visit)]
                plain = logits_of(h, None)
                out["logit"][visit] = votes(plain.topk(10).indices, qs, ids, tokenizer, cache)
                for kind, w in (("first", {k[len(f"v{visit}."):]: v for k, v in first_gen.items() if k.startswith(f"v{visit}.")}), ("new", new_weights.get(visit))):
                    if not w:
                        continue
                    trained = logits_of(h, w)
                    out[kind][visit] = votes(trained.topk(10).indices, qs, ids, tokenizer, cache)
                    conf[kind][visit] = torch.softmax(trained, -1).max(-1).values
        gold = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in ids])
        fams = [qs[i]["family"] for i in ids]
        return out, conf, gold, fams

    for split, rows, qs in (("held-out families", held_rows, held_q), ("dev, chat", [r for r in dev_rows if dev_q[r["id"]]["style"] == "chat"], dev_q),
                            ("dev, plain", [r for r in dev_rows if dev_q[r["id"]]["style"] == "plain"], dev_q)):
        out, conf, gold, fams = tables(rows, qs)
        print(f"\n== {split} ({len(rows)} questions)")
        base, rates = pass_rate({v: out["logit"][v] for v in LOGIT_VISITS}, LOGIT_VISITS, gold, fams)
        print(f"  logit lens only (v4-style)              {base:.3f}  " + " ".join(f"{f[:8]} {x:.2f}" for f, x in rates.items()))
        for visit in args.visit:
            for kind in ("first", "new"):
                if visit not in out[kind]:
                    continue
                for tau in args.taus:
                    use = conf[kind][visit] >= tau
                    gated = torch.where(use, out[kind][visit], out["logit"][visit])
                    table = {v: out["logit"][v] for v in LOGIT_VISITS if v != visit}
                    table[visit] = gated
                    score, rates = pass_rate(table, list(table), gold, fams)
                    label = f"{'first-gen' if kind == 'first' else 'broad'} lens at {visit}, tau {tau:.1f} ({use.float().mean():.0%} trained)"
                    print(f"  {label:<40} {score:.3f}  " + " ".join(f"{f[:8]} {x:.2f}" for f, x in rates.items()))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
