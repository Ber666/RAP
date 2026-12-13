from decimal import localcontext
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from gsm8k_test_support import FakeWorldModel, load_search_module, search
from rap.utils.gsm8k import judge_answer_gsm8k


class NumericAnswerTests(unittest.TestCase):
    def test_equivalent_answers_have_the_same_vote_key(self):
        for value in ["1", "1.0", "$1.00", "01.000"]:
            with self.subTest(value=value):
                self.assertEqual(
                    judge_answer_gsm8k("The answer is {}.".format(value), "1"),
                    ("1", True),
                )

    def test_commas_and_signed_zero_are_normalized(self):
        self.assertEqual(
            judge_answer_gsm8k("The answer is $1,200.00.", "1200"), ("1200", True)
        )
        self.assertEqual(judge_answer_gsm8k("The answer is -0.00.", "0"), ("0", True))
        self.assertEqual(
            judge_answer_gsm8k("The answer is -12.50.", "-12.5"), ("-12.5", True)
        )

    def test_comparison_does_not_round_large_decimal_values(self):
        self.assertEqual(
            judge_answer_gsm8k("The answer is 9007199254740993.0.", "9007199254740992"),
            ("9007199254740993", False),
        )

    def test_vote_key_preserves_digits_with_a_small_decimal_context(self):
        value = "123456789012345678901234567890.1234500"
        with localcontext() as context:
            context.prec = 2
            self.assertEqual(
                judge_answer_gsm8k("The answer is {}.".format(value), value[:-2]),
                (value[:-2], True),
            )

    def test_last_answer_is_still_selected(self):
        self.assertEqual(
            judge_answer_gsm8k("The answer is 9.\nThe answer is 2.00.", "2"),
            ("2", True),
        )

    def test_missing_and_malformed_answers_are_incorrect(self):
        for output in ["I do not know.", "The answer is ..", "The answer is $ ."]:
            with self.subTest(output=output):
                self.assertFalse(judge_answer_gsm8k(output, "1")[1])


class NumericVotingTests(unittest.TestCase):
    def test_search_combines_equivalent_numeric_samples(self):
        model = FakeWorldModel(
            ["The answer is {}.".format(n) for n in ["1", "1.0", "$1.00", "2", "2"]]
        )
        node = search(model, sample_count=5, batch_size=5)
        self.assertTrue(node.prompt.endswith("The answer is 1."))
        self.assertAlmostEqual(node._r1, 0.6)
        self.assertEqual(node._ans_list, ["1", "1", "1", "2", "2"])

    def test_search_does_not_count_malformed_numbers_as_agreement(self):
        model = FakeWorldModel(["The answer is $ .", "The answer is .."])
        node = search(model, sample_count=2, batch_size=2)
        self.assertEqual(node._r1, -10)
        self.assertEqual(node._ans_list, [])

    def test_weighted_aggregation_combines_equivalent_numeric_answers(self):
        search_module = load_search_module()
        fire = types.ModuleType("fire")
        path = Path(__file__).resolve().parents[1] / "aggregate_gsm8k.py"
        spec = importlib.util.spec_from_file_location("test_aggregate_gsm8k", path)
        aggregate_module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"rap.gsm8k_mcts": search_module, "fire": fire}):
            spec.loader.exec_module(aggregate_module)

        def node(answer, reward, depth):
            prompt = "Question 1.1: Now we can answer the question: What is one?"
            prompt += "\nAnswer 1.1: The answer is {}.".format(answer)
            result = search_module.ReasoningMCTSNode(
                prompt, "", None, None, depth, reward, 0.5, 1, r0=reward
            )
            result._visited = True
            return result

        root = node("0", 0.0, 1)
        root.prompt = "Question: What is one?"
        root.children = [node("1", 0.4, 2), node("1.0", 0.4, 2), node("2", 0.6, 2)]
        output, correct, reward, confidence = aggregate_module.aggregate(root, "1")
        self.assertEqual((output, correct), ("1", True))
        self.assertAlmostEqual(reward, 0.4)
        self.assertAlmostEqual(confidence, 4 / 7)


if __name__ == "__main__":
    unittest.main()
