import unittest
from collections import Counter

from training.reasoning_data import cases


class ReasoningDataTests(unittest.TestCase):
    def test_splits_are_reproducible_and_test_is_balanced(self):
        train = list(cases("train", 60, 42))
        validation = list(cases("validation", 60, 42))
        test = list(cases("test", 60, 42))
        self.assertEqual(test, list(cases("test", 60, 42)))
        self.assertEqual(Counter(case["category"] for case in test), {
            "arithmetic": 60, "ordering": 60, "memory": 60,
        })
        for left, right in ((train, validation), (train, test), (validation, test)):
            self.assertFalse({case["prompt"] for case in left} & {case["prompt"] for case in right})
            for category in ("arithmetic", "ordering", "memory"):
                left_answers = {case["answer"] for case in left if case["category"] == category}
                right_answers = {case["answer"] for case in right if case["category"] == category}
                self.assertFalse(left_answers & right_answers)
