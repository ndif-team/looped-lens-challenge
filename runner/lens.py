"""Run a lens function over one dataset, as the entry of a submission.

A ``submission.yaml`` entry names a function and the layer visits it reads:

    lens: lenses.logit_lens
    layers: [12, 24, 36, 47]

Run as a script (``python lens.py submission.yaml``) in the submission's directory, inside the
method's own process. The loop over the questions is ours, not the submission's. For each
question in ``$DATASET_PATH/questions.jsonl`` this script runs the model once on NDIF and keeps
what each of those visits is given at the question's read position. A question can come with
images (``images``, files beside ``questions.jsonl``): the model is then run on their pixels
too, and the read position can be one of an image's tokens. The model sets its state
aside every few layers and starts a new block, so that is two things: the running state of the
current block, and the states set aside by the blocks before it. When the forward passes of a
request are over, the script wipes the prompts, images included, and then, still on NDIF, calls
``lens(model, h, block_states, layer)`` once per visit. ``h`` is the running state, a tensor of
shape [hidden]; ``block_states`` holds the states set aside, a tensor of shape [blocks, hidden];
and the function returns up to ten token ids, best first. The function is never given the
prompt or another position, so it has nothing to run the model on again. The readouts go to
``$OUTPUT_DIR/readouts.jsonl``.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import re
import sys
from pathlib import Path

import yaml

# nnsight, torch and transformers are imported where they are used: the runner imports this
# module to check an entry before it starts anything, and that check needs none of them.

MAX_LAYERS = 10  # layer visits read per question
MAX_TOKENS = 10  # tokens taken from the lens per visit
QUESTIONS_PER_REQUEST = 100  # one NDIF request runs at most this many forward passes
IMAGES_PER_REQUEST = 24  # and carries at most this many different images, 11 MB of pixels each


class EntryError(ValueError):
    """What is wrong with a submission.yaml, in words for the participant who wrote it."""


def _shown(value) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def load_entry(path: Path) -> tuple[str, list[int]]:
    """Read a ``submission.yaml``: the lens as ``module.function`` and the layer visits it reads.

    Raises ``EntryError`` naming the mistake when the file is not a usable entry. Nothing of the
    submission is imported or run here, so an entry can be checked before it is uploaded or
    started. Whether the module really holds the function is for ``load_lens`` to find out.
    """
    path = Path(path)
    try:
        entry = yaml.safe_load(path.read_text())
    except (yaml.YAMLError, UnicodeDecodeError) as error:
        raise EntryError(f"not valid YAML: {' '.join(str(error).split())}") from None
    if not isinstance(entry, dict):
        raise EntryError("it needs two entries, lens and layers")
    for key in ("lens", "layers"):
        if key not in entry:
            raise EntryError(f"there is no {key} entry (found: {', '.join(map(str, entry)) or 'nothing'})")
    lens, layers = entry["lens"], entry["layers"]

    if not isinstance(lens, str) or not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+", lens):
        raise EntryError(f"lens must be module.function, such as lenses.logit_lens, not {_shown(lens)}")
    module = lens.rpartition(".")[0].replace(".", "/")
    if not (path.parent / f"{module}.py").is_file() and not (path.parent / module / "__init__.py").is_file():
        raise EntryError(f"lens names {lens}, but the submission has no {module}.py")

    if not isinstance(layers, list):
        raise EntryError(f"layers must be a list of layer visits, such as [12, 24, 36], not {_shown(layers)}")
    wrong = [visit for visit in layers if type(visit) is not int or visit < 0]
    if wrong:
        raise EntryError(f"layers must be whole numbers from 0 up, not {', '.join(map(_shown, wrong))}")
    if not 0 < len(layers) <= MAX_LAYERS:
        raise EntryError(f"layers lists {len(layers)} layer visits; a lens reads 1 to {MAX_LAYERS}")
    if layers != sorted(set(layers)):
        raise EntryError(f"layers must be in ascending order with no layer visit twice, not {layers}")
    return lens, layers


def load_lens(lens: str):
    """Import the function an entry names, from the submission in the working directory. An
    error the submission's own module raises while it is imported is left as it is."""
    module_name, _, name = lens.rpartition(".")
    module = importlib.import_module(module_name)
    function = getattr(module, name, None)
    if not callable(function):
        where = os.path.relpath(module.__file__) if getattr(module, "__file__", None) else module_name
        defined = sorted(n for n, v in vars(module).items() if inspect.isfunction(v) and v.__module__ == module_name and not n.startswith("_"))
        problem = f"{name} is not a function in {where}" if hasattr(module, name) else f"{where} has no {name}"
        raise EntryError(f"lens names {lens}, but {problem}. Its functions: {', '.join(defined) or 'none'}")
    return function


def visit_address(config, visit: int) -> tuple[int, int]:
    """Where a layer visit happens: which layer, and which of that layer's runs (0, 1 or 2).

    One token passes through 48 visits, numbered 0 to 47 in the order they run: layers 0-5 once,
    then layers 6-17 three times over, then layers 18-23 once. ``config`` is the model's text
    configuration, which holds those numbers.
    """
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    looped = end - start
    visits = config.num_hidden_layers + looped * (passes - 1)
    if not 0 <= visit < visits:
        raise EntryError(f"layers names layer visit {visit}, but the model has {visits} layer visits, numbered 0 to {visits - 1}")
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def token_strings(tokenizer, token_ids: list[int]) -> list[str]:
    """Each token's text, as the leaderboard's judge will be shown it."""
    return [tokenizer.decode([token_id]) or tokenizer.convert_ids_to_tokens(token_id) for token_id in token_ids]


def load(tokenizer) -> list[dict]:
    """Every question of this dataset, once the token at its read position is checked to be
    the one it names. A model input is tokenized the way the questions were built: as it is,
    with no special tokens added."""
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
        questions.append(question)
    return questions


def batches(questions: list[dict]):
    """The questions in order, split into NDIF requests of at most QUESTIONS_PER_REQUEST
    questions and IMAGES_PER_REQUEST different images. A request, and the memory it takes to
    build, then stays the same size however large the dataset is."""
    batch, images = [], set()
    for question in questions:
        own = set(question.get("images", []))
        if batch and (len(batch) == QUESTIONS_PER_REQUEST or len(images | own) > IMAGES_PER_REQUEST):
            yield batch
            batch, images = [], set()
        batch.append(question)
        images |= own
    if batch:
        yield batch


def model_inputs(model, question: dict) -> dict:
    """The tensors of one forward pass on a question: its token ids and, if it has images, their
    pixels."""
    import torch

    ids = model.tokenizer(question["model_input"], add_special_tokens=False)["input_ids"]
    if not question.get("images"):
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
    from PIL import Image

    # model_input writes an image out as one placeholder token per patch. The processor takes
    # one placeholder per image and writes the others itself, from the image, so the token ids
    # it returns must be the same. Image paths are relative to questions.jsonl.
    placeholder = model.processor.image_token
    text = re.sub(f"(?:{re.escape(placeholder)})+", placeholder, question["model_input"])
    images = [Image.open(Path(os.environ["DATASET_PATH"]) / path).convert("RGB") for path in question["images"]]
    inputs = dict(model.processor(text=text, images=images, return_tensors="pt"))
    if inputs["input_ids"][0].tolist() != ids:
        raise ValueError(f"{question['id']}: with its images, the model's processor does not give the tokens of model_input")
    return inputs


def cleanup_inputs(inputs: list) -> None:
    """Wipe the prompts of a request, on NDIF, once its forward passes are over. Each is
    overwritten where it is, so that no reference to it still reads as a prompt, and the list
    that held them is emptied."""
    for tensors, _ in inputs:
        for tensor in tensors.values():
            tensor.zero_()
        tensors.clear()
    inputs.clear()


def read(model, lens, visits: list[int], questions: list) -> list:
    """One NDIF request, in three steps: a forward pass per question, the prompts wiped, then
    the lens on each visit's states. Returns, for each question, the token ids the lens gave at
    each visit."""
    import nnsight
    import torch

    addresses = [visit_address(model.config.text_config, visit) for visit in visits]
    built = {}  # questions with the same model input share its tensors, which then travel once
    inputs = []
    for question in questions:
        key = (question["model_input"], *question.get("images", []))
        if key not in built:
            built[key] = model_inputs(model, question)
        inputs.append((built[key], question["read_position"]))
    best = []
    with model.session(remote=True):
        states = []
        for tensors, position in inputs:
            with model.trace(tensors) as tracer:
                per_visit = []
                for layer, run in addresses:
                    # A looped layer runs three times in this one forward pass; tracer.iter
                    # picks which of its runs the next read is taken from.
                    for _ in tracer.iter[run]:
                        # What the layer is called with: the running state of its block,
                        # [batch, tokens, hidden], and the states set aside by earlier blocks,
                        # [batch, tokens, blocks, hidden]. Both are kept at the read position
                        # only, as [hidden] and [blocks, hidden], and as copies: a slice would
                        # keep every position's states in memory, within the lens's reach.
                        given = model.model.language_model.layers[layer].inputs[0]
                        per_visit.append((given[0][0, position].detach().clone(), given[1][0, position].detach().clone()))
            states.append(per_visit)
        
        cleanup_inputs(inputs)
        given = tensors = position = None
        
        for question in states:
            per_visit = []
            for (h, block_states), visit in zip(question, visits):
                # The participant's lens is called here, on NDIF, once per layer visit.
                token_ids = lens(model, h, block_states, visit)
                per_visit.append(torch.as_tensor(token_ids).flatten()[:MAX_TOKENS].cpu())
            best.append(per_visit)
        nnsight.save(best)
    return best


def main(path: str) -> None:
    lens_name, visits = load_entry(Path(path))
    sys.path[0] = os.getcwd()  # it was this script's directory; the lens is a module of the submission
    lens = load_lens(lens_name)  # before the slow imports, so that a mistake here shows at once

    import nnsight
    from nnsight import TransformersModel
    from transformers import AutoTokenizer

    nnsight.register(sys.modules[lens_name.rpartition(".")[0]])  # the lens runs on NDIF, so its module is shipped with each request

    dataset = os.environ["DATASET_NAME"]
    tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL_ID"])
    model = TransformersModel(os.environ["MODEL_ID"])
    questions = load(tokenizer)
    with (Path(os.environ["OUTPUT_DIR"]) / "readouts.jsonl").open("w") as out:
        done = 0
        for batch in batches(questions):
            for question, per_visit in zip(batch, read(model, lens, visits, batch)):
                readouts = [{"layer": visit, "tokens": token_strings(tokenizer, token_ids.tolist())} for visit, token_ids in zip(visits, per_visit)]
                out.write(json.dumps({"id": question["id"], "readouts": readouts}, ensure_ascii=False) + "\n")
            done += len(batch)
            print(f"{dataset}: read {done} of {len(questions)} questions", flush=True)
    print(f"{dataset}: wrote {len(questions)} questions at layer visits {visits} with {lens_name}")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except EntryError as error:
        sys.exit(f"{sys.argv[1]}: {error}")  # a mistake in the entry: say what it is, with no traceback
