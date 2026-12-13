import unittest

from gsm8k_test_support import FakeWorldModel, search


class ConfidenceSamplingTests(unittest.TestCase):
    def test_partial_last_batch_respects_sample_budget(self):
        model = FakeWorldModel(
            [
                "The answer is 1.",
                "The answer is 2.",
                "The answer is 3.",
                "The answer is 4.",
            ]
        )
        node = search(model, sample_count=3, batch_size=2)
        self.assertEqual(model.requests, [2, 1])
        self.assertEqual(len(node._ans_list), 3)
        self.assertAlmostEqual(node._r1, 1 / 3)

    def test_early_stop_compares_winner_with_samples_not_distinct_answers(self):
        model = FakeWorldModel(
            ["The answer is {}.".format(n) for n in [1, 1, 2, 3, 4, 2, 2, 2, 2, 2]]
        )
        node = search(model, sample_count=10, batch_size=5)
        self.assertEqual(model.requests, [5, 5])
        self.assertTrue(node.prompt.endswith("The answer is 2."))
        self.assertAlmostEqual(node._r1, 0.6)

    def test_agreement_still_allows_early_stopping(self):
        model = FakeWorldModel(["The answer is 1."] * 2)
        node = search(model, sample_count=10, batch_size=2)
        self.assertEqual(model.requests, [2])
        self.assertEqual(node._r1, 1.0)

    def test_oversized_batch_is_capped(self):
        model = FakeWorldModel(["The answer is 1."] * 4)
        search(model, sample_count=2, batch_size=4)
        self.assertEqual(model.requests, [2])

    def test_nonpositive_budget_is_rejected_before_model_call(self):
        for count in [0, -1]:
            with self.subTest(count=count):
                model = FakeWorldModel([])
                with self.assertRaisesRegex(ValueError, "n_sample_confidence"):
                    search(model, sample_count=count, batch_size=2)
                self.assertEqual(model.requests, [])

    def test_nonpositive_batch_is_rejected_before_model_call(self):
        for batch in [0, -1]:
            with self.subTest(batch=batch):
                model = FakeWorldModel([])
                with self.assertRaisesRegex(
                    ValueError, "speedup_confidence_batch_size"
                ):
                    search(model, sample_count=2, batch_size=batch)
                self.assertEqual(model.requests, [])

    def test_invalid_answers_still_consume_the_budget(self):
        model = FakeWorldModel(["I do not know."] * 4)
        node = search(model, sample_count=3, batch_size=2)
        self.assertEqual(model.requests, [2, 1])
        self.assertEqual(node._r1, -10)


if __name__ == "__main__":
    unittest.main()
