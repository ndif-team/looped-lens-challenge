"""Offline regression tests. Run with .venv/bin/python -m unittest discover -s research/proxy."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from ablate import line_hits, paired_report, replay
from fit import checked_readouts, leave_one_out, ranks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "submission"))
import lenses  # noqa: E402


class ProxyTests(unittest.TestCase):
    def test_reject_partial_duplicate_or_invalid_results(self):
        valid = {"id": "a", "readouts": [{"layer": 46, "tokens": ["red"]}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "readouts.jsonl"
            for rows in ([], [valid, valid], [dict(valid, id="b")],
                         [dict(valid, readouts=[])], [dict(valid, readouts=valid["readouts"] * 2)]):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                    checked_readouts([{"id": "a"}], path)

    def test_omitting_a_vote_can_break_a_tie_or_lose_a_pass(self):
        questions = [dict(id=i, options=["red", "blue"], intermediate="red", family="color") for i in "ab"]
        rows = {"a": [{"layer": 46, "tokens": ["red"]}, {"layer": 47, "tokens": ["blue"]}],
                "b": [{"layer": 46, "tokens": ["other"]}, {"layer": 47, "tokens": ["red"]}]}
        hits, total = line_hits(questions, rows)
        self.assertEqual((hits.total(), total.total()), (2, 4))
        self.assertEqual(list(replay(questions, rows)), [(None, 0.5, 0, 0), (46, 0.5, 0, 0), (47, 0.5, 1, 1)])

    def test_paired_pass_needs_both_variants(self):
        questions = [dict(id=i, pair=1, options=["red", "blue"], intermediate="red", family="color") for i in "ab"]
        rows = {"a": [{"layer": 46, "tokens": ["red"]}, {"layer": 47, "tokens": ["blue"]}],
                "b": [{"layer": 46, "tokens": ["red"]}, {"layer": 47, "tokens": ["red"]}]}
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            paired_report(questions, rows, 47)
            self.assertIn("pairs 0 -> 1 / 1", output.getvalue())
        with self.assertRaises(ValueError):
            paired_report(questions[:1], rows, 47)

    def test_tied_ranks_and_constant_leave_one_out(self):
        self.assertEqual(ranks([2, 2, 1]), [1.5, 1.5, 0])
        self.assertEqual(leave_one_out([0, 1, 1], [1, 2, 3]), "undefined")


class EntryTests(unittest.TestCase):
    def test_manifest_and_cached_hybrid(self):
        entry = yaml.safe_load((ROOT / "submission/submission.yaml").read_text())
        self.assertEqual(entry["lens"], "lenses.hybrid_lens")
        self.assertEqual(entry["layers"], [44, 45, 46])
        language = SimpleNamespace(norm=lambda x: x)
        model = SimpleNamespace(model=SimpleNamespace(language_model=language), lm_head=lambda x: x)
        weights = {"read.v46.U": torch.zeros(14, 1), "read.v46.V": torch.zeros(14, 1),
                   "read.v46.b": torch.tensor([30] + [0] * 13)}
        with patch.object(lenses, "_weights", None), patch.object(lenses, "_junk", None), \
                patch.object(lenses, "_JUNK_IDS", (11, 12, 13)), \
                patch.object(lenses, "fetch", return_value=weights) as fetch:
            for sign in (1, -1):
                h = sign * torch.arange(14, dtype=torch.bfloat16)
                for layer in entry["layers"]:
                    result = lenses.hybrid_lens(model, h, torch.empty(0, 14), layer)
                    expected = h.float() + (weights["read.v46.b"] if layer == 46 else 0)
                    self.assertEqual(result.tolist(), expected[:11].topk(10).indices.tolist())
            fetch.assert_called_once()
            self.assertEqual(lenses._junk.tolist(), [11, 12, 13])


if __name__ == "__main__":
    unittest.main()
