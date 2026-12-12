"""Read the active state entering one visit at the prescribed position.

hybrid_lens returns the ten best token ids. Only static vocabulary and adapter tensors
are cached across questions on NDIF.
"""

import torch

REPOSITORY = "pranavbelligundu/inkling-looped-lens"
WEIGHTS_FILE = "answer_lens_v3.safetensors"
TRAINED_VISIT = 46

# Each NDIF request gets its own module. Never cache a question's state or logits.
_weights = None
_junk = None


def prepare(device=None):
    """The legacy runner can prefetch before tracing. The function runner loads lazily."""
    global _weights
    if _weights is None:
        _weights = fetch(REPOSITORY, WEIGHTS_FILE)
    if device is not None:
        matrix = _weights["read.v46.U"]
        if matrix.device != device or matrix.dtype != torch.float32:
            _weights = {key: value.to(device, torch.float32) for key, value in _weights.items()}
    return _weights


def hybrid_lens(model, h, block_states, layer):
    """Read the active state alone. The runner supplies block_states at the same position."""
    global _junk
    if layer == TRAINED_VISIT:
        scores = answer_lens(model, h, prepare(h.device), "read.v46")
    else:
        scores = logit_lens(model, h)
    if _junk is None:
        _junk = torch.tensor(junk_ids(model.tokenizer, scores.shape[-1]), dtype=torch.long, device=scores.device)
    return top_tokens(scores, _junk, 10)


def layers(model):
    """The decoder layers: 24 of them, of which 6 to 17 run three times per forward pass."""
    return model.model.language_model.layers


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


def logit_lens(model, h):
    """The model's own final norm and unembedding, applied early. No trained weights.

    The model also soft-caps its logits, which does not change their order, so it is left out.
    """
    return model.lm_head(model.model.language_model.norm(h))


def answer_lens(model, h, weights, name: str):
    """The answer lens: a trained low-rank correction of one visit's state ``h`` [hidden], then the
    model's own final norm and unembedding, as the logit lens applies them.

        logits = lm_head(norm(h + (h @ U) @ V.T + b))

    ``weights`` are the published tensors (``lenses.fetch``); ``name`` picks one lens in them, such
    as ``"qmark.v46"``. They arrive on the CPU, so each is moved to ``h``'s device first; the
    correction is computed in float32 and handed back in ``h``'s dtype.
    """
    U = weights[name + ".U"].to(h.device).float()
    V = weights[name + ".V"].to(h.device).float()
    b = weights[name + ".b"].to(h.device).float()
    x = h.float()
    corrected = x + (x @ U) @ V.T + b
    return logit_lens(model, corrected.to(h.dtype))


def junk_ids(tokenizer, vocab_size: int) -> list[int]:
    """Token ids that cannot name anything: no letter or digit (punctuation, whitespace, stray
    bytes) or chat markup such as ``<|content_thinking|>``. A fixed property of the tokenizer,
    the same for every question. Also exclude tokens beyond the 64-character limit."""
    junk = []
    for token_id, text in enumerate(tokenizer.batch_decode([[i] for i in range(vocab_size)])):
        if len(text) > 64 or not any(ch.isalnum() for ch in text) or (text.startswith("<|") and text.endswith("|>")):
            junk.append(token_id)
    return junk


def top_tokens(scores, junk, k: int):
    """The ``k`` best token ids of ``scores`` [vocabulary], leaving out the ``junk`` ids, which
    would otherwise take top places at many visits (",", "\\n\\n", "<|content_thinking|>")."""
    scores = scores.float().index_fill(0, junk.to(scores.device), float("-inf"))
    return scores.topk(k).indices


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors.

    The starter lens has no weights and does not call this. A lens that does publishes them to
    the Hugging Face Hub as a safetensors file and calls this at the top of the session, before
    any trace, so that they are fetched once per request and never travel in it. The file is read
    straight into memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of
    its own, so a private repository needs yours passed as ``token``.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())
