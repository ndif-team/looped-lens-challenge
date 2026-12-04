"""Run a lens function over one dataset, as the entry of a submission.

A ``submission.yaml`` entry names a function and the layer visits it reads:

    lens: lenses.logit_lens
    layers: [12, 24, 36, 47]

Run as a script (``python lens.py submission.yaml``) in the submission's directory, inside the
method's own process. The loop over the questions is ours, not the submission's. For each
question in ``$DATASET_PATH/questions.jsonl`` this script runs the model once on NDIF and keeps
the state entering each of those visits at the question's read position. After the forward
pass, still on NDIF, it calls ``lens(model, h, layer)`` once per visit: ``h`` is that state, a
tensor of shape [hidden], and the function returns up to ten token ids, best first. The function
is never given the prompt or another position, so it has nothing to run the model on again.
The readouts go to ``$OUTPUT_DIR/readouts.jsonl``.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import nnsight
import torch
import yaml
from nnsight import TransformersModel
from transformers import AutoTokenizer

MAX_LAYERS = 10  # layer visits read per question
MAX_TOKENS = 10  # tokens taken from the lens per visit
QUESTIONS_PER_REQUEST = 100  # one NDIF request runs this many forward passes


def visit_address(config, visit: int) -> tuple[int, int]:
    """Where a layer visit happens: which layer, and which of that layer's runs (0, 1 or 2).

    One token passes through 48 visits, numbered 0 to 47 in the order they run: layers 0-5 once,
    then layers 6-17 three times over, then layers 18-23 once. ``config`` is the model's text
    configuration, which holds those numbers.
    """
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    looped = end - start
    if not 0 <= visit < config.num_hidden_layers + looped * (passes - 1):
        raise ValueError(f"there is no layer visit {visit}")
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def token_strings(tokenizer, token_ids: list[int]) -> list[str]:
    """Each token's text, as the leaderboard's judge will be shown it."""
    return [tokenizer.decode([token_id]) or tokenizer.convert_ids_to_tokens(token_id) for token_id in token_ids]


def load(tokenizer) -> list[tuple[str, list[int], int]]:
    """Every question of this dataset as (id, token ids, read position), tokenized the way the
    questions were built: the model input as it is, with no special tokens added."""
    questions = []
    for line in (Path(os.environ["DATASET_PATH"]) / "questions.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        question = json.loads(line)
        ids = tokenizer(question["model_input"], add_special_tokens=False)["input_ids"]
        position = question["read_position"]
        found = token_strings(tokenizer, [ids[position]])[0]
        if found != question["read_token"]:
            raise ValueError(f"{question['id']}: the token at position {position} is {found!r}, not {question['read_token']!r}; is this the model's tokenizer?")
        questions.append((question["id"], ids, position))
    return questions


def read(model, lens, visits: list[int], questions: list) -> list:
    """One NDIF request: a forward pass per question, then the lens on each visit's state.
    Returns, for each question, the token ids the lens gave at each visit."""
    addresses = [visit_address(model.config.text_config, visit) for visit in visits]
    inputs = [(torch.tensor([ids]), position) for _, ids, position in questions]
    best = []
    with model.session(remote=True):
        for ids, position in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                states = []
                for layer, run in addresses:
                    # A looped layer runs three times in this one forward pass; tracer.iter
                    # picks which of its runs the next read is taken from.
                    for _ in tracer.iter[run]:
                        states.append(model.model.language_model.layers[layer].input[0, position].detach())
            # The forward pass is over. The participant's lens is called here, on NDIF, once per
            # layer visit. It gets that visit's state and nothing else of the question.
            per_visit = []
            for h, visit in zip(states, visits):
                token_ids = lens(model, h, visit)
                per_visit.append(torch.as_tensor(token_ids).flatten()[:MAX_TOKENS].cpu())
            best.append(per_visit)
        nnsight.save(best)
    return best


def main(path: str) -> None:
    sys.path[0] = os.getcwd()  # it was this script's directory; the lens is a module of the submission
    entry = yaml.safe_load(Path(path).read_text())
    visits = entry["layers"]
    if visits != sorted(set(visits)) or not 0 < len(visits) <= MAX_LAYERS:
        raise ValueError(f"layers must be 1 to {MAX_LAYERS} different layer visits in ascending order, not {visits}")
    module, _, name = entry["lens"].rpartition(".")
    lens = getattr(importlib.import_module(module), name)
    nnsight.register(sys.modules[module])  # the lens runs on NDIF, so its module is shipped with each request

    dataset = os.environ["DATASET_NAME"]
    tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL_ID"])
    model = TransformersModel(os.environ["MODEL_ID"])
    questions = load(tokenizer)
    with (Path(os.environ["OUTPUT_DIR"]) / "readouts.jsonl").open("w") as out:
        for start in range(0, len(questions), QUESTIONS_PER_REQUEST):
            batch = questions[start : start + QUESTIONS_PER_REQUEST]
            for (question, _, _), per_visit in zip(batch, read(model, lens, visits, batch)):
                readouts = [{"layer": visit, "tokens": token_strings(tokenizer, token_ids.tolist())} for visit, token_ids in zip(visits, per_visit)]
                out.write(json.dumps({"id": question, "readouts": readouts}, ensure_ascii=False) + "\n")
            print(f"{dataset}: read {start + len(batch)} of {len(questions)} questions", flush=True)
    print(f"{dataset}: wrote {len(questions)} questions at layer visits {visits} with {entry['lens']}")


if __name__ == "__main__":
    main(sys.argv[1])
