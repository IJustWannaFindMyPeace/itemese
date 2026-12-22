import unittest
from math import log2
from ranking import demo, evaluate, metrics


class RankingTest(unittest.TestCase):
    def test_cutoff_and_misses(self):
        self.assertEqual(metrics([1, 3, 12, None], 10),
                         {"hits": 2, "HR": 0.5, "NDCG": 0.375})

    def test_collision(self):
        scores = demo()
        self.assertEqual(scores["sid"]["5"]["HR"], 1)
        self.assertEqual(scores["item"]["5"]["HR"], 0)
        self.assertAlmostEqual(scores["item"]["10"]["NDCG"], 1 / log2(7))

    def test_invalid_inputs(self):
        index = {"1": ["a", "b", "c"], "2": ["a", "b", "d"]}
        labels = [{"sample_id": "valid-1", "item_id": 1, "item_sid": "abc"}]
        for answer, candidates in [("abc", ["abc", "abc"]), ("abc", ["abc", "xyz"]),
                                   ("abd", ["abc", "abd"]), ("abc", ["abc"])]:
            with self.subTest(answer=answer, candidates=candidates):
                with self.assertRaises(ValueError):
                    evaluate(index, labels, [{"sample_id": "valid-1", "output": answer, "predict": candidates}],
                             width=2, cutoffs=(1, 2))

    def test_shared_sid_alignment(self):
        index = {"1": ["a", "b", "c"], "2": ["a", "b", "c"]}
        targets = [dict(sample_id=k, item_id=k, item_sid="abc") for k in index]
        rows = [dict(sample_id=k, output="abc", predict=["abc"]) for k in index]
        evaluate(index, targets, rows, 1, (1,))
        for labels, preds in [(targets, rows[::-1]), (targets[:1]*2, rows[:1]*2),
                              (targets, [dict(rows[0], sample_id=None), rows[1]])]:
            with self.assertRaisesRegex(ValueError, "sample_id"):
                evaluate(index, labels, preds, 1, (1,))

    def test_absent_target(self):
        result = evaluate({"1": ["a", "b", "c"], "2": ["a", "b", "d"]},
                          [{"sample_id": "valid-1", "item_id": 1, "item_sid": "abc"}],
                          [{"sample_id": "valid-1", "output": "abc", "predict": ["abd"]}], 1, (1,))
        self.assertEqual(result["item"]["1"]["NDCG"], 0)
