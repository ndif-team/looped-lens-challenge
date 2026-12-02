"""Score swap-trained coda lenses on NDIF (forward only), and run the swap audit.

    .venv/bin/python research/ndif_coda_eval.py --visit 44 [--split heldout dev] [--per-request 20]

For each question, read at its one position p (the last "?", else the read position):
- **readouts:** one trace of 2 rows. Row 0 gets the trained edit at visit v and runs on (the coda
  lens); row 1 is untouched, and gives the plain logit lens at visits 36 and 42-47 from the same
  forward pass. Top ten ids (junk filtered) come back per readout.
- **swap audit:** one more trace in which row 0's state at (v, p) is replaced by a donor question's
  state there (from research/data/states, collected at the same visit and position) before the
  edit. A lens that reads the state names the donor's intermediate; one that re-reads the prompt
  names the host's. The donor is the next question of another family in a fixed shuffle.

Results go to research/data/coda_eval/v{visit}-{split}.pt; research/coda_report.py turns them into
pass rates (research/answer_lens.py's votes and pass_rate) and donor/host rates.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from safetensors.torch import load_file
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "submission"))
import lenses  # noqa: E402
from answer_lens import load_states  # noqa: E402
from collect_states import question_end  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
LOGIT_VISITS = [36, 42, 43, 44, 45, 46, 47]
SPLITS = {"heldout": ("broad/heldout.jsonl", "states/heldout"), "dev": ("dev/questions.jsonl", "states/dev")}
OUT = HERE / "data" / "coda_eval"


def read_batch(model, junk, visit, weights, batch):
    """One request. batch: [(ids, pos, donor state [hidden] bf16)] -> per question (readouts, swap ids)."""
    layer, _ = lenses.visit_address(model.config.text_config, visit)
    logit_addresses = [lenses.visit_address(model.config.text_config, v) for v in LOGIT_VISITS]
    out = []
    with model.session(remote=True):
        A, B, b = weights["A"], weights["B"], weights["b"]
        for ids, pos, donor in batch:
            rows = ids.repeat(2, 1)
            with model.trace({"input_ids": rows, "attention_mask": torch.ones_like(rows)}) as tracer:
                plain = {}
                for v, (lay, run) in zip(LOGIT_VISITS, logit_addresses):
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[lay].input
                        plain[v] = lenses.top_tokens(lenses.logit_lens(model, h[1, pos]), junk, 10).cpu()
                        if lay == layer:
                            x = h[0, pos].float()
                            edited = x + (x @ A.to(x.device).float()) @ B.to(x.device).float() + b.to(x.device).float()
                            new = h.clone()
                            new[0, pos] = edited.to(h.dtype)
                            lenses.layers(model)[lay].input = new
                coda = lenses.top_tokens(model.output.logits[0, pos], junk, 10).cpu()
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}):
                h = lenses.layers(model)[layer].input
                x = donor.to(h.device).float()
                edited = x + (x @ A.to(x.device).float()) @ B.to(x.device).float() + b.to(x.device).float()
                new = h.clone()
                new[0, pos] = edited.to(h.dtype)
                lenses.layers(model)[layer].input = new
                swapped = lenses.top_tokens(model.output.logits[0, pos], junk, 10).cpu()
            out.append((coda, plain, swapped))
        out = nnsight.save(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--visit", type=int, required=True)
    parser.add_argument("--split", nargs="+", default=["heldout", "dev"])
    parser.add_argument("--per-request", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions (a quick check)")
    parser.add_argument("--at", choices=["qmark", "read"], default="qmark",
                        help="the position: the last ? (as trained), or the read position (results go to research/data/coda_eval_read)")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = TransformersModel(MODEL_ID)
    nnsight.register(lenses)
    junk = torch.tensor(lenses.junk_ids(tokenizer, model.config.text_config.unpadded_vocab_size))
    saved = load_file(str(HERE / "data" / f"coda_swap-v{args.visit}.safetensors"))
    key = f"coda.v{args.visit}"
    steps = int(saved[f"{key}.steps"].item())
    weights = {n: saved[f"{key}.{n}"].to(torch.bfloat16) for n in ("A", "B", "b")}  # bf16: ~0.3 MB in the request
    OUT.mkdir(parents=True, exist_ok=True)

    for split in args.split:
        qfile, sdir = SPLITS[split]
        questions = {q["id"]: q for q in map(json.loads, open(HERE / "data" / qfile))}
        rows, visits = load_states(HERE / "data" / sdir, questions)
        column = 1 if args.at == "qmark" else 0  # collected states: 0 = read position, 1 = the "?"
        state = {r["id"]: r["x"][visits.index(args.visit), column] for r in rows}
        ids_list = [r["id"] for r in rows]
        if args.limit:
            ids_list = ids_list[: args.limit]
        rng = random.Random(0)
        order = ids_list[:]
        rng.shuffle(order)
        donors = {}
        for i, qid in enumerate(order):  # an unrelated donor: the next question of another family
            for j in range(1, len(order)):
                cand = order[(i + j) % len(order)]
                if questions[cand]["family"] != questions[qid]["family"]:
                    donors[qid] = cand
                    break
        results = {}
        began = time.monotonic()
        for start in range(0, len(ids_list), args.per_request):
            chunk = ids_list[start : start + args.per_request]
            batch = []
            for qid in chunk:
                q = questions[qid]
                ids = tokenizer(q["model_input"], add_special_tokens=False)["input_ids"]
                pos = question_end(tokenizer, ids, q["read_position"]) if args.at == "qmark" else q["read_position"]
                batch.append((torch.tensor([ids]), pos, state[donors[qid]]))
            for attempt in range(3):
                try:
                    got = read_batch(model, junk, args.visit, weights, batch)
                    break
                except Exception as error:
                    print(f"request failed ({attempt + 1}): {type(error).__name__}: {str(error)[-300:]}", flush=True)
                    time.sleep(20 * (attempt + 1))
            else:
                sys.exit("three failed requests")
            for qid, (coda, plain, swapped) in zip(chunk, got):
                results[qid] = {"coda": coda, "plain": plain, "swap": swapped, "donor": donors[qid]}
            print(f"v{args.visit} {split}: {len(results)}/{len(ids_list)} in {time.monotonic() - began:.0f}s", flush=True)
        out = (OUT if args.at == "qmark" else OUT.parent / "coda_eval_read") / f"v{args.visit}-{split}.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"visit": args.visit, "steps": steps, "at": args.at, "results": results}, out)
        print(f"saved {out} (lens after {steps} steps)", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
