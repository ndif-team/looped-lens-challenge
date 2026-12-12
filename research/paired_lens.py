"""Offline experiment on paired plain/chat prompts at visit 46.

    .venv/bin/python research/paired_lens.py --seed 0

Use the original v8 readouts for the five unchanged visits. Evaluate the v8 adapter
and both new checkpoints with the same local head and exact option matching.
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from answer_lens import HERE, MODEL_ID, VOCAB, Lens, lenses, target_mask
from proxy.fit import OUT, QUESTIONS, checked_readouts
from score import norm, passes, read_jsonl, votes_of

DATA = HERE / "data"
VISITS = [24, 36, 43, 44, 45, 46]
CONFIG = dict(rank=64, epochs=40, batch_groups=128, lr=0.003, weight_decay=0.01)


def group_rows(rows):
    """Index each prompt once. Singletons have the same index in both columns."""
    groups = defaultdict(dict)
    for i, q in enumerate(rows):
        group = groups[q["prompt"]]
        style = q["style"]
        if style not in ("chat", "plain") or style in group:
            raise ValueError(f"invalid or duplicate format for {q['id']}")
        if group:
            other = rows[next(iter(group.values()))]
            if any(q[k] != other[k] for k in ("intermediate", "options", "family")):
                raise ValueError(f"inconsistent pair for {q['id']}")
        group[style] = i
    return torch.tensor([(min(g.values()), max(g.values())) for g in groups.values()])


def load_46(split, rows):
    """Load only the prescribed position, independent of file and shard order."""
    states = {}
    for path in sorted((DATA / "states").glob(f"{split}*/batch-*.pt")):
        batch = torch.load(path, map_location="cpu", weights_only=True)
        index = batch["visits"].index(46)
        for r in batch["rows"]:
            if r["id"] in states:
                raise ValueError(f"duplicate state for {r['id']}")
            states[r["id"]] = r["x"][index, 0].float()
    if len(states) != len(rows) or states.keys() != {q["id"] for q in rows}:
        raise ValueError(f"question/state mismatch in {split}")
    return torch.stack([states[q["id"]] for q in rows])


def archived(split, rows):
    by_id = {q["id"]: q for q in rows}
    results = {}
    for path in sorted(QUESTIONS.glob(f"{split}*/questions.jsonl")):
        part = read_jsonl(path)
        if any(q != by_id[q["id"]] for q in part):
            raise ValueError(f"proxy questions changed in {path}")
        batch = checked_readouts(part, OUT / "v8" / path.parent.name / "readouts.jsonl")
        if results.keys() & batch.keys():
            raise ValueError("overlapping proxy parts")
        results.update(batch)
    if results.keys() != by_id.keys():
        raise ValueError("missing archived data")
    selected = [[r for r in results[q["id"]] if r["layer"] != 47] for q in rows]
    if any([r["layer"] for r in read] != VISITS for read in selected):
        raise ValueError("unexpected archived visits")
    return selected


def pair_loss(losses, first, second, hard_weight):
    """Mean plus a penalty on the gap, splitting the gradient equally at a tie."""
    a, b = losses[first], losses[second]
    return ((a + b) * 0.5 + (hard_weight - 0.5) * (a - b).abs()).mean()


def train(rows, x, tokenizer, head, gain, seed, hard_weight, config):
    groups = group_rows(rows)
    targets = target_mask(tokenizer, {q["id"]: q for q in rows}, [q["id"] for q in rows])
    if not targets.any(1).all():
        raise ValueError("training target has no single-token form")
    device = head.device
    x, targets = x.to(device), targets.to(device)
    torch.manual_seed(seed)
    lens = Lens(x.shape[1], config["rank"], head, gain).to(device)
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(lens.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    history = []
    start = time.monotonic()
    for epoch in range(config["epochs"]):
        order = torch.randperm(len(groups), generator=rng)
        total = torch.zeros((), device=device)
        for batch in groups[order].split(config["batch_groups"]):
            # Score a singleton only once, then use its loss for both sides.
            idx, inverse = batch.unique(return_inverse=True)
            first, second = inverse.to(device).unbind(1)
            idx = idx.to(device)
            logits = lens(x[idx])
            positive = logits.masked_fill(~targets[idx], -torch.inf)
            losses = logits.logsumexp(-1) - positive.logsumexp(-1)
            loss = pair_loss(losses, first, second, hard_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        history.append(total.item() / len(groups))
        if not torch.isfinite(total).item():
            raise ValueError(f"nonfinite loss in epoch {epoch + 1}")
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"w={hard_weight} epoch={epoch + 1} loss={history[-1]:.4f} elapsed={time.monotonic()-start:.1f}s", flush=True)
    weights = {f"read.v46.{k}": p.detach().cpu().bfloat16().contiguous() for k, p in lens.named_parameters()}
    return weights, history


@torch.no_grad()
def decode(x, weights, head, gain, junk, tokenizer):
    """Use the same float32 reconstruction for all bfloat16 checkpoints."""
    lens = Lens(x.shape[1], weights["read.v46.U"].shape[1], head, gain)
    lens.load_state_dict({k.removeprefix("read.v46."): v for k, v in weights.items()})
    lens.to(head.device)
    ids = []
    for chunk in x.split(128):
        logits = lens(chunk.to(head.device)).cpu()
        ids.extend(logits.index_fill_(1, junk, -torch.inf).topk(10).indices.tolist())
    return [[tokenizer.decode([t]) for t in row] for row in ids]


def evaluate(rows, saved, tokens=None):
    details = []
    for i, (q, read) in enumerate(zip(rows, saved, strict=True)):
        if tokens is not None:
            read = [*read[:-1], {"layer": 46, "tokens": tokens[i]}]
        votes = votes_of(q, read)
        gold = q["intermediate"]
        present = [any(norm(t) == norm(gold) for t in r["tokens"]) for r in read]
        passed = passes(q, votes)
        if passed:
            outcome = "passed"
        elif gold in votes.values():
            outcome = "vote_loss"
        elif any(present):
            outcome = "outranked"
        else:
            outcome = "absent"
        details.append(dict(passed=passed, outcome=outcome, vote46=votes.get(46),
                            at46=present[-1], anywhere=any(present)))
    return details


def summarize(rows, details, reference):
    counts = Counter(item["outcome"] for item in details)
    for i, q in enumerate(rows):
        counts[q["style"]] += details[i]["passed"]
    pairs = Counter()
    for i, j in group_rows(rows).tolist():
        if i == j:
            continue
        styles = [rows[k]["style"] for k in (i, j) if details[k]["passed"]]
        pairs["both" if len(styles) == 2 else styles[0] if styles else "neither"] += 1
    families = {}
    for family in sorted({q["family"] for q in rows}):
        idx = [i for i, q in enumerate(rows) if q["family"] == family]
        before = {i for i in idx if reference[i]["passed"]}
        after = {i for i in idx if details[i]["passed"]}
        families[family] = dict(n=len(idx), passed=len(after), gains=len(after-before), losses=len(before-after))
    macro = sum(f["passed"]/f["n"] for f in families.values()) / len(families)
    return dict(n=len(rows), macro=macro, counts=dict(counts), pairs=dict(pairs), families=families,
                changed_votes=sum(a["vote46"] != b["vote46"] for a, b in zip(details, reference, strict=True)),
                at46=sum(r["at46"] for r in details), anywhere=sum(r["anywhere"] for r in details))


def repeat_warranted(equal, hard):
    return (hard["dev"]["anywhere"] > equal["dev"]["anywhere"]
            and hard["dev"]["pairs"].get("both", 0) > equal["dev"]["pairs"].get("both", 0)
            and hard["heldout"]["macro"] >= equal["heldout"]["macro"] - 0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DATA / "paired")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    out = args.out / f"seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    head_file = load_file(str(DATA / "unembed.safetensors"))
    head = head_file["unembed"][:VOCAB].to(args.device, torch.float32)
    gain = head_file["norm"].to(args.device, torch.float32)
    junk = torch.tensor(lenses.junk_ids(tokenizer, VOCAB))
    train_rows, train_x = [], []
    for part in ("train", "broad"):
        rows = read_jsonl(DATA / part / "questions.jsonl")
        train_x.append(load_46(part, rows))
        train_rows.extend(rows)
    groups = group_rows(train_rows)
    all_prompts = {q["prompt"] for q in train_rows}
    report = dict(config=dict(**CONFIG, seed=args.seed, device=args.device, visits=VISITS,
                              groups=len(groups), pairs=len(train_rows)-len(groups), inputs=len(train_rows)),
                  scores={}, history={})
    print(report["config"], flush=True)
    datasets = {}
    for split, path in [("dev", "dev/questions.jsonl"), ("heldout", "broad/heldout.jsonl")]:
        rows = read_jsonl(DATA / path)
        prompts = {q["prompt"] for q in rows}
        if prompts & all_prompts:
            raise ValueError("prompt overlap between splits")
        all_prompts.update(prompts)
        datasets[split] = (rows, load_46(split, rows), archived(split, rows))

    details = {}
    def record(name, weights, compare):
        details[name] = {}
        scores = report["scores"][name] = {}
        for split, (rows, x, saved) in datasets.items():
            tokens = None if weights is None else decode(x, weights, head, gain, junk, tokenizer)
            results = details[name][split] = evaluate(rows, saved, tokens)
            summary = scores[split] = summarize(rows, results, details[compare][split])
            print(name, split, {k: v for k, v in summary.items() if k != "families"}, flush=True)
            if name == "archive" and (summary["counts"]["passed"], summary["pairs"]["both"]) != (
                (295, 113) if split == "dev" else (89, 8)
            ):
                raise ValueError("unexpected v8 baseline")
        (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    record("archive", None, "archive")
    record("local_v8", load_file(str(DATA / "publish" / lenses.WEIGHTS_FILE)), "archive")
    for name, weight in [("equal", 0.5), ("hard", 0.75)]:
        weights, history = train(train_rows, torch.cat(train_x), tokenizer, head, gain, args.seed, weight, CONFIG)
        save_file(weights, str(out / f"{name}.safetensors"))
        report["history"][name] = dict(hard_weight=weight, loss=history)
        record(name, weights, "local_v8")
    scores = report["scores"]
    scores["hard_vs_equal"] = {split: summarize(data[0], details["hard"][split], details["equal"][split])
                               for split, data in datasets.items()}
    report["repeat_warranted"] = repeat_warranted(scores["equal"], scores["hard"])
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Repeat warranted: {report['repeat_warranted']}. Results in {out}", flush=True)


if __name__ == "__main__":
    main()
