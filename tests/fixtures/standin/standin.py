"""A lens that needs no model: it says the same three tokens at every layer visit, for every
question. It stands in for a real submission in the tests, so they run the runner's real script
(the entry, the question plumbing, the readout format) without calling NDIF. When that script
imports this module as the entry's lens, the module swaps out the two things in it that reach
for the model."""

import os

import __main__ as script  # runner/lens.py, which is importing this module
import nnsight
import torch
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(os.environ["MODEL_ID"])
SAID = [tokenizer.encode(word, add_special_tokens=False)[0] for word in (" the", " a", " of")]


def lens(model, h, block_states, layer):
    return torch.tensor(SAID)


def read(model, lens, visits, questions):
    """In place of the NDIF request: no forward pass, so the lens is given no states."""
    return [[lens(model, None, None, visit) for visit in visits] for _ in questions]


nnsight.TransformersModel = lambda model_id: None
script.read = read
