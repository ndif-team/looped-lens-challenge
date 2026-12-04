"""A token lens: a function the leaderboard calls on NDIF, once per layer visit it reads.

``submission.yaml`` names the function and the layer visits. For each question the leaderboard
runs the model once and then, after the forward pass, calls the function for each visit:

    lens(model, h, layer) -> up to ten token ids, best first

``h`` is the state entering the visit at the question's read position: a tensor of shape
[hidden], on the model's device and in its dtype. ``layer`` is the visit's number, 0 to 47.
``model`` is the model on NDIF: its modules can be called (``model.lm_head(x)``), its weights
cannot be read. The function is not given the prompt or any other position.

Everything in this module executes on NDIF, so it can import only what NDIF has: the standard
library, torch, numpy, transformers and nnsight among others.
"""


def logit_lens(model, h, layer):
    """The model's own final norm and unembedding, applied early. No trained weights.

    The model also soft-caps its logits, which does not change their order, so it is left out.
    """
    scores = model.lm_head(model.model.language_model.norm(h))  # [vocabulary]
    return scores.float().topk(10).indices


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors on the CPU.

    The starter lens has no weights and does not call this. A lens that does publishes them to
    the Hugging Face Hub as a safetensors file. Its function calls this the first time it runs
    and keeps the result in a variable of this module, which lasts for one NDIF request, so the
    weights are fetched once per request and never travel in it. The file is read straight into
    memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of its own, so a
    private repository needs yours passed as ``token``: read it from the environment at the top
    of this module (``os.environ.get("HF_TOKEN")``), which runs on your side of the request.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())
