"""Tokenisation of Turkish continuations with a real (ungated) pilot tokenizer."""

import pytest

transformers = pytest.importorskip("transformers")

from scoring_rules.lm import LogLikScorer  # noqa: E402

pytestmark = pytest.mark.network


class _Config:
    max_position_embeddings = 32768


class _NoModel:
    """Stand-in model: tokenisation checks need only the tokenizer."""

    config = _Config()

    def eval(self):
        return self

    def parameters(self):
        import torch

        yield torch.zeros(1)


@pytest.fixture(scope="module")
def qwen():
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-Base",
                                                     revision="49e3418fbbbca6ecbdf9608b4d22e5a407081db4")
    return LogLikScorer(_NoModel(), tok)


@pytest.mark.parametrize("option", [" ağaçlardan", " İstanbul'da", " Yağmur yağdığı için gitmedi"])
def test_continuation_tokens_decode_back_to_the_option(qwen, option):
    ctx, cont, mismatch = qwen.encode_pair("Soru: Hangisi doğru?\nCevap:", option)
    assert not mismatch
    assert qwen.tokenizer.decode(cont) == option
