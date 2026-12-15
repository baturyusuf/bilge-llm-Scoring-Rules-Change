"""Continuation log-likelihoods from a causal language model.

Tokenisation follows lm-evaluation-harness: trailing whitespace of the context is moved into
the continuation, ``context + continuation`` is tokenised as a whole, and the continuation
tokens are the ones after the context's own token count. All continuations of one context are
scored in a single right-padded batch, so every option is scored at the same positions.

Per-token log-probabilities are kept, so every scoring rule can be computed afterwards without
another forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass
class Scored:
    sum_logprob: float
    token_logprobs: list[float]
    n_tokens: int
    is_greedy: bool
    context_tokens: int
    boundary_mismatch: bool


class LogLikScorer:
    def __init__(self, model, tokenizer, max_batch: int = 16):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_batch = max_batch
        self.device = next(model.parameters()).device
        # Padded positions are masked and never read; the id only has to be a valid embedding row.
        pad = tokenizer.pad_token_id
        if pad is None or pad < 0:
            pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None and tokenizer.eos_token_id >= 0 else 0
        self.pad_id = pad
        probe = tokenizer("a", add_special_tokens=True)["input_ids"]
        eos = tokenizer.eos_token_id
        self._strip_eos = bool(probe) and eos is not None and probe[-1] == eos and eos != tokenizer.bos_token_id
        self._keep_supported: bool | None = None
        self.max_length = getattr(model.config, "max_position_embeddings", None)

    @classmethod
    def from_pretrained(
        cls,
        hf_id: str,
        revision: str | None = None,
        dtype: str = "bfloat16",
        attn_implementation: str | None = None,
        device_map: str | None = "auto",
        max_batch: int = 16,
    ) -> "LogLikScorer":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
        kwargs = {"revision": revision, "dtype": getattr(torch, dtype), "device_map": device_map}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
        return cls(model, tokenizer, max_batch=max_batch)

    # ------------------------------------------------------------ tokenisation

    def _encode(self, text: str) -> list[int]:
        ids = list(self.tokenizer(text, add_special_tokens=True)["input_ids"])
        if self._strip_eos and ids and ids[-1] == self.tokenizer.eos_token_id:
            ids = ids[:-1]
        return ids

    def encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int], bool]:
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        whole = self._encode(context + continuation)
        ctx = self._encode(context)
        cont = whole[len(ctx):]
        if not ctx:
            raise ValueError("empty context: the model needs at least one token to condition on")
        if not cont:
            raise ValueError(f"continuation produced no tokens: {continuation!r}")
        return ctx, cont, whole[: len(ctx)] != ctx

    # ------------------------------------------------------------ scoring

    def score(self, context: str, continuations: Sequence[str]) -> list[Scored]:
        """Score several continuations of one context."""
        encoded = [self.encode_pair(context, c) for c in continuations]
        out: list[Scored] = []
        for i in range(0, len(encoded), self.max_batch):
            out.extend(self._forward(encoded[i : i + self.max_batch]))
        return out

    def _logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        if self._keep_supported is not False:
            try:
                logits = self.model(
                    input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=keep, use_cache=False
                ).logits
            except TypeError:
                self._keep_supported = False
            else:
                if logits.shape[1] == keep.numel():
                    self._keep_supported = True
                    return logits
                self._keep_supported = False
                return logits[:, keep]
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        return logits[:, keep]

    @torch.inference_mode()
    def _forward(self, encoded: list[tuple[list[int], list[int], bool]]) -> list[Scored]:
        inputs = [(ctx + cont)[:-1] for ctx, cont, _ in encoded]
        length = max(len(x) for x in inputs)
        if self.max_length and length > self.max_length:
            raise ValueError(f"sequence of {length} tokens exceeds the model limit {self.max_length}")
        batch = len(inputs)
        input_ids = torch.full((batch, length), self.pad_id, dtype=torch.long)
        attention = torch.zeros((batch, length), dtype=torch.long)
        for i, ids in enumerate(inputs):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention[i, : len(ids)] = 1
        start = min(len(ctx) for ctx, _, _ in encoded) - 1
        keep = torch.arange(start, length, device=self.device)
        logits = self._logits(input_ids.to(self.device), attention.to(self.device), keep).float()
        logprobs = torch.log_softmax(logits, dim=-1)

        results = []
        for i, (ctx, cont, mismatch) in enumerate(encoded):
            pos = torch.arange(len(ctx) - 1, len(ctx) - 1 + len(cont), device=self.device) - start
            target = torch.tensor(cont, dtype=torch.long, device=self.device)
            token_lp = logprobs[i, pos, target]
            greedy = bool((logits[i, pos].argmax(dim=-1) == target).all())
            values = token_lp.double().cpu().tolist()
            results.append(
                Scored(
                    sum_logprob=float(sum(values)),
                    token_logprobs=values,
                    n_tokens=len(cont),
                    is_greedy=greedy,
                    context_tokens=len(ctx),
                    boundary_mismatch=mismatch,
                )
            )
        return results
