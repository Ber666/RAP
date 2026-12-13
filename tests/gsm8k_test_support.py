"""Exercise GSM8K search with a deterministic model, without loading LLaMA."""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types
from unittest.mock import patch
import warnings


def load_search_module():
    models = types.ModuleType("rap.models")
    models.QueryLM = object
    path = Path(__file__).resolve().parents[1] / "rap" / "gsm8k_mcts.py"
    spec = importlib.util.spec_from_file_location("rap._test_gsm8k_mcts", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"rap.models": models}):
        spec.loader.exec_module(module)
    return module


class Probabilities:
    def __init__(self, count):
        self.count = count

    def __getitem__(self, index):
        assert index == (slice(None), 0)
        return [1.0] * self.count


class FakeWorldModel:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.requests = []

    def query_next_token(self, inputs):
        return Probabilities(len(inputs))

    def query_LM(self, prompt, *, num_return_sequences, **kwargs):
        self.requests.append(num_return_sequences)
        if len(self.requests) > 20:
            raise AssertionError("confidence sampling did not terminate")
        return [
            prompt + answer
            for answer in (next(self.answers) for _ in range(num_return_sequences))
        ]


def search(model, *, sample_count, batch_size):
    prompts = {
        "index": 1,
        "input": "",
        "question_prefix": "Question: ",
        "subquestion_prefix": "\nQuestion 1.{}: ",
        "overall_question_prefix": "\nQuestion 1.{}: Now we can answer the question: {}",
        "answer_prefix": "\nAnswer 1.{}: ",
    }
    question_prompts = {
        "input": "",
        "question_prefix": "Question: ",
        "subquestion_prefix": "\nQuestion 1.{}: ",
        "new_subquestion_prefix": "\nQuestion 1.{}: ",
        "answer_prefix": "\nAnswer: ",
    }
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="MCTSNode loaded from pickle is read-only"
        )
        _, _, trees = load_search_module().reasoning_mcts_search(
            "What is one plus one?",
            prompts,
            question_prompts,
            model,
            n_sample_subquestion=1,
            temperature=0.0,
            mcts_rollouts=1,
            w_exp=0.0,
            n_sample_confidence=sample_count,
            max_depth=1,
            r_alpha=0.5,
            r1_default=1.0,
            eos_token_id=0,
            speedup_confidence_batch_size=batch_size,
        )
    return trees[0].children[0]
