"""Legacy script runner for the hybrid lens. The function runner uses submission.yaml directly.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

For each question the lens reads six layer visits, all at the question's read position (one
position per prompt, as LENS_RULES.md requires), and reports the ten tokens it finds most likely at
each, with tokens that cannot name anything left out:

- visits 24, 36, 43, 44 and 45 with the plain logit lens (lenses.logit_lens), which reads
  question kinds unlike our own as well as the starter does;
- visit 46 with the answer lens (lenses.answer_lens): a trained low-rank correction of that state,
  then the model's own final norm and unembedding, trained on our first and broad question sets. It
  reads questions like our training ones far better and, unlike a trained readout at visit 44, it
  does not hurt question families it never saw (research/broad_lens.py).

The corrections were fitted on our own labelled questions (research/answer_lens.py) and are
published on the Hugging Face Hub; NDIF fetches them once per request (lenses.fetch).
"""

import os
import sys
import threading
import time

import nnsight
import torch
import yaml
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]

# The visits read, in the order the model runs them (numbered 0-47, lenses.visit_address; layers
# 6-17 run three times), and which of them the trained lens reads. The rest use the logit lens.
with open("submission.yaml") as config:
    entry = yaml.safe_load(config)
VISITS = entry["layers"]
assert entry["lens"] == "lenses.hybrid_lens"
assert VISITS == sorted(set(VISITS)) and 1 <= len(VISITS) <= questions.MAX_LAYERS

# One NDIF request runs this many forward passes. A scored dataset (90-100 questions) fits in one,
# so it waits in NDIF's queue once; only ten token ids per visit come back. Overridden by
# LENS_QUESTIONS_PER_REQUEST, so that a local test can make the run send several requests.
QUESTIONS_PER_REQUEST = int(os.environ.get("LENS_QUESTIONS_PER_REQUEST", 100))

# Robustness. The leaderboard gives all four Phase 1 datasets 45 minutes together and fails the whole
# submission if one run errors. A request that fails with an error is retried. One that has no
# answer yet is waited for until this dataset's budget runs out, not resent: a resent request
# joins the back of NDIF's queue, which under load only makes the wait longer. When the budget
# runs out the questions read so far are written. A run with no results fails explicitly.
ATTEMPTS = 3  # tries per request, after errors
DATASET_BUDGET = 10 * 60  # leave five minutes total for process startup and shutdown


STARTED = time.monotonic()
nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)

# Each visit as (layer, which of that layer's runs): what the trace below asks NDIF for.
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]


def read_batch(batch):
    """One NDIF request: one forward pass per question, the ten best token ids per visit back."""
    # Every visit of a question is read at its one read position.
    inputs = [(torch.tensor([item.ids]), item.position) for item in batch]
    best = []
    with model.session(remote=True):
        # Fetched by NDIF itself, once per request and before the first trace.
        lenses.prepare()
        for ids, position in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per_visit = []
                for (layer, run), visit in zip(addresses, VISITS):
                    # A looped layer runs three times in this one forward pass; tracer.iter
                    # picks which of its runs the next read is taken from.
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[layer].input[0, position]  # the state entering the visit: [hidden]
                        per_visit.append(lenses.hybrid_lens(model, h, None, visit).cpu())
            best.append(per_visit)
        best = nnsight.save(best)
    if len(best) != len(batch):
        raise RuntimeError(f"the request returned {len(best)} results for {len(batch)} questions")
    if any(len(row) != len(VISITS) for row in best):
        raise RuntimeError("incomplete visit results from NDIF")
    return best


def read_with_retries(batch):
    """``read_batch`` with a timeout and retries. Returns None when every attempt failed."""
    for attempt in range(1, ATTEMPTS + 1):
        remaining = DATASET_BUDGET - (time.monotonic() - STARTED)
        if remaining < 30:
            print(f"{questions.DATASET}: out of time, not sending more requests", flush=True)
            return None
        result = {}

        def run():
            try:
                result["best"] = read_batch(batch)
            except BaseException as error:  # reported below; a thread cannot raise into the caller
                result["error"] = error

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(timeout=remaining)
        if "best" in result:
            return result["best"]
        if worker.is_alive():
            print(f"{questions.DATASET}: no answer within the budget ({remaining:.0f}s)", file=sys.stderr, flush=True)
            return None
        reason = f"{type(result['error']).__name__}: {result['error']}"
        print(f"{questions.DATASET}: request failed (attempt {attempt} of {ATTEMPTS}): {reason}", file=sys.stderr, flush=True)
        if attempt < ATTEMPTS:
            time.sleep(5 * attempt)
    return None


readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    best = read_with_retries(batch)
    if best is None:
        print(f"{questions.DATASET}: giving up on questions {start} to {start + len(batch) - 1}", file=sys.stderr, flush=True)
        continue
    for item, per_visit in zip(batch, best):
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, token_ids.tolist())} for visit, token_ids in zip(VISITS, per_visit)]
    print(f"{questions.DATASET}: read {len(readouts)} of {len(items)} questions", flush=True)

questions.OUTPUT.parent.mkdir(parents=True, exist_ok=True)
questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} of {len(items)} questions at visits {VISITS} "
      f"(trained lens at {lenses.TRAINED_VISIT}) in {time.monotonic() - STARTED:.0f}s", flush=True)
sys.stdout.flush()
sys.stderr.flush()
# A request abandoned while it hung, or a connection nnsight leaves open, can keep the interpreter
# from exiting; the readouts are written, so leave now.
os._exit(1 if items and not readouts else 0)
