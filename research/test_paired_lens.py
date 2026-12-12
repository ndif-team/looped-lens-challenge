"""Local tests for the paired training objective and its scorecard."""

import unittest

import torch

from paired_lens import VISITS, evaluate, group_rows, pair_loss, repeat_warranted, summarize


def example(prompt, style):
    return dict(id=f"{prompt}-{style}", prompt=prompt, style=style, family="color",
                intermediate="red", options=["red", "blue"])


class PairedTests(unittest.TestCase):
    def test_grouping_with_nonadjacent_formats_and_singleton(self):
        rows = [example("a", "plain"), example("b", "chat"), example("a", "chat")]
        groups = group_rows(rows)
        self.assertEqual(groups.tolist(), [[0, 2], [1, 1]])
        idx, inverse = groups.unique(return_inverse=True)
        self.assertTrue(torch.equal(idx[inverse], groups))
        for other in [example("a", "plain"), dict(example("a", "chat"), intermediate="blue"),
                      dict(example("a", "chat"), options=["blue", "red"])]:
            with self.assertRaises(ValueError):
                group_rows([rows[0], other])

    def test_gradients_follow_harder_format_and_preserve_singleton(self):
        for weight in (0.50, 0.75):
            losses = torch.tensor([3., 1., 2., 6., 5., 4., 4.], requires_grad=True)
            loss = pair_loss(losses, torch.tensor([0, 2, 4, 5]), torch.tensor([1, 3, 4, 6]), weight)
            loss.backward()
            expected = torch.tensor([weight, 1-weight, 1-weight, weight, 1., .5, .5]) / 4
            torch.testing.assert_close(losses.grad, expected)
            torch.testing.assert_close(loss, losses.detach() @ expected)

    def test_replace_only_46_and_distinguish_failures(self):
        rows = [example("a", "plain"), example("a", "chat"), example("b", "chat"), example("c", "chat")]
        saved = [[dict(layer=v, tokens=["other"]) for v in VISITS] for _ in rows]
        saved[1][0]["tokens"] = ["blue"]
        baseline = evaluate(rows, saved)
        result = evaluate(rows, saved, [[" Red"], ["red"], ["blue", "red"], ["other"]])
        self.assertEqual([r["outcome"] for r in result], ["passed", "vote_loss", "outranked", "absent"])
        self.assertEqual(evaluate(rows, saved), baseline)
        summary = summarize(rows, result, baseline)
        self.assertEqual(summary["families"]["color"], dict(n=4, passed=1, gains=1, losses=0))
        self.assertEqual(summary["pairs"], {"plain": 1})
        self.assertEqual(summary["changed_votes"], 3)
        self.assertEqual(summary["anywhere"], 3)

    def test_no_repeat_on_tied_coverage_or_excessive_regression(self):
        def metrics(hits, pairs, macro):
            return {"dev": {"anywhere": hits, "pairs": {"both": pairs}}, "heldout": {"macro": macro}}
        equal = metrics(20, 10, .6)
        self.assertTrue(repeat_warranted(equal, metrics(21, 11, .58)))
        for hard in (metrics(20, 11, .6), metrics(21, 10, .6), metrics(21, 11, .579)):
            self.assertFalse(repeat_warranted(equal, hard))


if __name__ == "__main__":
    unittest.main()
