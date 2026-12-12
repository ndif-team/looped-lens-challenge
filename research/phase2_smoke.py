"""Exercise the official Phase 2 runner on plain, chat, image and non-final positions.

    .venv/bin/python research/phase2_smoke.py

Uses the cached processor and sends one small NDIF request. This checks the contract,
not accuracy. Fixtures and outputs stay under the ignored research/data directory.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image
from transformers import AutoProcessor
import yaml

from make_questions import CHAT, MODEL_ID
from proxy.fit import checked_readouts

ROOT = Path(__file__).resolve().parents[1]


def fixtures(folder):
    processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    tok = processor.tokenizer
    rows = []

    def add(name, text, position=-1, **extra):
        ids = tok.encode(text, add_special_tokens=False)
        rows.append(dict(id=name, model_input=text, read_position=position if position >= 0 else len(ids) - 1,
                         read_token=tok.decode([ids[position]]), **extra))

    add("plain", "The first day of the weekend is")
    add("chat", CHAT.format("Which direction is opposite to east?"))
    add("plain-chain", "Double three, then add five. The total is")
    add("chat-bridge", CHAT.format("What is the first letter of the capital of Peru?"))
    # A single synthetic RGB fixture spans several image tokens.
    image = Image.new("RGB", (80, 80), (20, 60, 220))
    image.save(folder / "patches.png")
    text = CHAT.format(processor.image_token + "\nWhat color fills the image?")
    ids = processor(text=text, images=[image], return_tensors="pt")["input_ids"][0].tolist()
    expanded = tok.decode(ids, clean_up_tokenization_spaces=False)
    assert tok.encode(expanded, add_special_tokens=False) == ids
    patches = [i for i, token in enumerate(ids) if token == processor.image_token_id]
    assert len(patches) > 1
    add("image-interior", expanded, patches[len(patches)//2], images=["patches.png"])
    add("image-end", expanded, images=["patches.png"])
    (folder / "questions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def main():
    base = ROOT / "research/data/phase2"
    base.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="smoke-", dir=base))
    rows = fixtures(folder)
    output = folder / "out"
    output.mkdir()
    env = dict(os.environ, DATASET_NAME="custom", DATASET_PATH=str(folder), OUTPUT_DIR=str(output),
               MODEL_ID=MODEL_ID, NDIF_HOST="https://api.ndif.us")
    subprocess.run([sys.executable, "../runner/lens.py", "submission.yaml"], env=env,
                   cwd=ROOT / "submission", check=True)
    results = checked_readouts(rows, output / "readouts.jsonl")
    visits = yaml.safe_load((ROOT / "submission/submission.yaml").read_text())["layers"]
    for qid, readouts in results.items():
        if [r["layer"] for r in readouts] != visits or any(len(r["tokens"]) != 10 for r in readouts):
            raise ValueError(f"incomplete readouts for {qid}")
    print(f"Verified {len(rows)} inputs, {len(visits)} visits, ten tokens each in {folder}")


if __name__ == "__main__":
    main()
