"""Checks the batched scorer against a plain one-sequence forward pass, on tiny random models."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from scoring_rules.lm import LogLikScorer  # noqa: E402

pytestmark = pytest.mark.network

TINY = {
    "llama": ("hf-internal-testing/tiny-random-LlamaForCausalLM", "9fb191250dd56d0ba7ec9785a025ed29c03d5998", None),
    "gemma2": ("hf-internal-testing/tiny-random-Gemma2ForCausalLM", "de7c11b6c25d26ddd1bf4324fcf479b61d18e440", "eager"),
}

CONTEXT = "Metin: Ağaçların yaprakları sonbaharda dökülür.\nSoru: Yapraklar ne zaman dökülür?\nCevap:"
OPTIONS = [" Sonbaharda", " İlkbaharda, çiçekler açtığında", " Kışın", " Yazın sıcak günlerde güneş varken"]


@pytest.fixture(scope="module", params=sorted(TINY))
def scorer(request):
    hf_id, rev, attn = TINY[request.param]
    return LogLikScorer.from_pretrained(hf_id, revision=rev, dtype="float32", attn_implementation=attn,
                                        device_map=None, max_batch=8)


def _reference(scorer, context, cont):
    ctx, cont_ids, _ = scorer.encode_pair(context, cont)
    ids = torch.tensor([ctx + cont_ids])
    with torch.inference_mode():
        logits = scorer.model(input_ids=ids).logits[0].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    positions = range(len(ctx) - 1, len(ctx) - 1 + len(cont_ids))
    return sum(float(logprobs[p, t]) for p, t in zip(positions, cont_ids))


def test_hub_kernels_are_off(scorer):
    assert not getattr(scorer.model, "use_kernels", False)


def test_batched_scores_match_single_sequence(scorer):
    batched = scorer.score(CONTEXT, OPTIONS)
    for opt, s in zip(OPTIONS, batched):
        assert s.sum_logprob == pytest.approx(_reference(scorer, CONTEXT, opt), abs=1e-4)
        assert s.sum_logprob == pytest.approx(sum(s.token_logprobs))
        assert s.n_tokens == len(s.token_logprobs) > 0


def test_full_logits_fallback_gives_the_same_scores(scorer):
    fast = scorer.score(CONTEXT, OPTIONS)
    scorer._keep_supported = False
    try:
        slow = scorer.score(CONTEXT, OPTIONS)
    finally:
        scorer._keep_supported = None
    for a, b in zip(fast, slow):
        assert a.sum_logprob == pytest.approx(b.sum_logprob, abs=1e-5)


def test_batch_size_does_not_change_scores(scorer):
    full = scorer.score(CONTEXT, OPTIONS)
    old = scorer.max_batch
    scorer.max_batch = 1
    try:
        single = scorer.score(CONTEXT, OPTIONS)
    finally:
        scorer.max_batch = old
    for a, b in zip(full, single):
        assert a.sum_logprob == pytest.approx(b.sum_logprob, abs=1e-4)


GROUPS = [
    (CONTEXT, OPTIONS),
    (CONTEXT + "\nA. bir\nB. iki\nC. üç\nD. dört\nCevap:", [" A", " B", " C", " D"]),  # shared input rows
    ("Soru: 2+2 kaçtır?\nCevap:", [" 4", " Dört", " Beş eksi bir"]),
    ("Question: Which planet is known as the red planet?\nAnswer:", [" Mars", " Venus", " Jupiter, the largest one"]),
]


@pytest.mark.parametrize("budget", [100000, 120, 1])
def test_left_padded_multi_item_batches_match_single_sequence(scorer, budget):
    packed = scorer.score_many(GROUPS, token_budget=budget)
    for (context, conts), scores in zip(GROUPS, packed):
        assert len(scores) == len(conts)
        for cont, s in zip(conts, scores):
            assert s.sum_logprob == pytest.approx(_reference(scorer, context, cont), abs=1e-4)
            assert s.sum_logprob == pytest.approx(sum(s.token_logprobs))


def test_score_many_agrees_with_score(scorer):
    packed = scorer.score_many(GROUPS)
    for (context, conts), scores in zip(GROUPS, packed):
        for a, b in zip(scores, scorer.score(context, conts)):
            assert a.sum_logprob == pytest.approx(b.sum_logprob, abs=1e-4)
            assert a.n_tokens == b.n_tokens and a.is_greedy == b.is_greedy


def test_trailing_space_moves_into_the_continuation(scorer):
    assert scorer.encode_pair("Cevap: ", "Evet")[:2] == scorer.encode_pair("Cevap:", " Evet")[:2]
