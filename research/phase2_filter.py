"""Check, or with --write rebuild, the lens's fixed junk filter from the Inkling tokenizer.

A token is junk if it has no letter or digit, is over 64 characters, or is a <|control|> token.
The list depends only on the vocabulary, never on a question.
"""
import argparse
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

MODULE = Path(__file__).resolve().parents[1] / "submission" / "lenses.py"
VOCAB = 200058


def junk(text):
    return len(text) > 64 or not any(c.isalnum() for c in text) or (text.startswith("<|") and text.endswith("|>"))


def ranges(ids):
    out, first = [], None
    for i, n in enumerate(ids):
        first = n if first is None else first
        if i + 1 == len(ids) or ids[i + 1] != n + 1:
            out.append((first, n))
            first = None
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    ids = [i for i, text in enumerate(tok.batch_decode([[i] for i in range(VOCAB)])) if junk(text)]
    runs = ranges(ids)
    body = ",\n".join("    " + ", ".join(f"({a}, {b})" for a, b in runs[k:k + 8]) for k in range(0, len(runs), 8))
    block = f"# (first, last) id ranges, inclusive: {len(ids)} ids in {len(runs)} runs.\n_JUNK_RANGES = (\n{body},\n)\n"
    source = MODULE.read_text()
    updated = re.sub(r"# \(first, last\) id ranges.*", lambda _: block, source, flags=re.S)
    if args.write:
        MODULE.write_text(updated)
    elif updated != source:
        sys.exit("stale filter: rebuild with --write")
    print(f"filter ok: {len(ids)} junk ids, {len(updated.encode())} bytes of lens source")


if __name__ == "__main__":
    main()
