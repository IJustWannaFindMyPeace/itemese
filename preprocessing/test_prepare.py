from unittest import TestCase

from prepare import core, sequences


class TestSequences(TestCase):
    def test_iterative_filter(self):
        rows = [("a", "x", 1), ("a", "y", 2), ("b", "y", 3)]
        self.assertEqual(core(rows, 2), [])

    def test_equal_dates_and_repeats(self):
        rows = [("u", a, 1) for a in ("z", "a", "z")]
        ids, samples, _ = sequences(rows)
        self.assertEqual(ids, {"z": 0, "a": 1})
        self.assertEqual(samples[-1], (1, "A0", [0, 1], 0))

    def test_window(self):
        _, samples, _ = sequences([("u", str(i), i) for i in range(13)])
        self.assertEqual(len(samples), 12)
        self.assertEqual(samples[-1][2], list(range(2, 12)))
