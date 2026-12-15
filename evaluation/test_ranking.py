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
        labels = [{"item_id": 1, "item_sid": "abc"}]
        for answer, candidates in [("abc", ["abc", "abc"]), ("abc", ["abc", "xyz"]),
                                   ("abd", ["abc", "abd"]), ("abc", ["abc"])]:
            with self.subTest(answer=answer, candidates=candidates):
                with self.assertRaises(ValueError):
                    evaluate(index, labels, [{"output": answer, "predict": candidates}],
                             width=2, cutoffs=(1, 2))

    def test_absent_target(self):
        result = evaluate({"1": ["a", "b", "c"], "2": ["a", "b", "d"]},
                          [{"item_id": 1, "item_sid": "abc"}],
                          [{"output": "abc", "predict": ["abd"]}], 1, (1,))
        self.assertEqual(result["item"]["1"]["NDCG"], 0)
