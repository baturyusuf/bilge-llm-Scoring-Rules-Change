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
        self.device = self._input_device(model)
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

    @staticmethod
    def _input_device(model) -> torch.device:
        """Device of the first layers; with CPU offloading this is the GPU that runs them."""
        device_map = getattr(model, "hf_device_map", None)
        if device_map:
            for dev in device_map.values():
                if dev not in ("cpu", "disk"):
                    return torch.device(f"cuda:{dev}" if isinstance(dev, int) else dev)
            return torch.device("cpu")
        return next(model.parameters()).device

    @classmethod
    def from_pretrained(
        cls,
        hf_id: str,
        revision: str | None = None,
        dtype: str = "bfloat16",
        attn_implementation: str | None = None,
        device_map: str | None = "auto",
        max_batch: int = 16,
        max_memory: dict | None = None,
    ) -> "LogLikScorer":
        """``max_memory`` (e.g. {0: "4GiB", "cpu": "26GiB"}) keeps the layers that do not fit on
        the GPU in CPU memory; they are moved to the GPU for each forward pass, in the same dtype."""
        import os

        # transformers >= 5 swaps layers for Hub kernels (e.g. Liger) by default. Every model must run
        # its reference implementation, identically on every machine, so kernels are switched off.
        os.environ["USE_HUB_KERNELS"] = "NO"
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
        kwargs = {"revision": revision, "dtype": getattr(torch, dtype), "device_map": device_map,
                  "use_kernels": False}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if max_memory:
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = max_memory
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

    def score_many(
        self, groups: Sequence[tuple[str, Sequence[str]]], token_budget: int = 6000, max_seqs: int = 64
    ) -> list[list[Scored]]:
        """Score many (context, continuations) groups, packing sequences of different contexts into
        left-padded batches of at most ``token_budget`` padded tokens and ``max_seqs`` sequences.

        Left padding puts every continuation at the end of its row, so only the last
        ``max(continuation length)`` positions need logits; explicit position ids keep each row's
        positions identical to an unpadded forward pass.
        """
        flat = []
        for g, (context, continuations) in enumerate(groups):
            for c, cont in enumerate(continuations):
                ctx, cont_ids, mismatch = self.encode_pair(context, cont)
                flat.append((g, c, ctx, cont_ids, mismatch))
        results: list[list[Scored | None]] = [[None] * len(conts) for _, conts in groups]
        batch: list = []
        rows: set = set()
        longest = 0
        for rec in flat:
            key = tuple((rec[2] + rec[3])[:-1])
            if key not in rows:  # identical inputs (e.g. single-token letter answers) share one row
                n = len(key)
                if batch and (max(longest, n) * (len(rows) + 1) > token_budget or len(rows) >= max_seqs):
                    self._forward_left(batch, results)
                    batch, rows, longest = [], set(), 0
                rows.add(key)
                longest = max(longest, n)
            batch.append(rec)
        if batch:
            self._forward_left(batch, results)
        return results  # type: ignore[return-value]

    @torch.inference_mode()
    def _forward_left(self, batch: list, results: list) -> None:
        row_of: dict[tuple, int] = {}
        inputs: list[list[int]] = []
        for _, _, ctx, cont, _ in batch:
            key = tuple((ctx + cont)[:-1])
            if key not in row_of:
                row_of[key] = len(inputs)
                inputs.append(list(key))
        length = max(len(x) for x in inputs)
        if self.max_length and length > self.max_length:
            raise ValueError(f"sequence of {length} tokens exceeds the model limit {self.max_length}")
        rows = len(inputs)
        input_ids = torch.full((rows, length), self.pad_id, dtype=torch.long)
        attention = torch.zeros((rows, length), dtype=torch.long)
        for i, ids in enumerate(inputs):
            input_ids[i, length - len(ids):] = torch.tensor(ids, dtype=torch.long)
            attention[i, length - len(ids):] = 1
        positions = (attention.cumsum(dim=-1) - 1).clamp(min=0)
        tail = max(len(cont) for _, _, _, cont, _ in batch)
        input_ids, attention, positions = (t.to(self.device) for t in (input_ids, attention, positions))
        try:
            logits = self.model(input_ids=input_ids, attention_mask=attention, position_ids=positions,
                                logits_to_keep=tail, use_cache=False).logits
        except TypeError:
            logits = self.model(input_ids=input_ids, attention_mask=attention, position_ids=positions,
                                use_cache=False).logits
        logits = logits[:, -tail:]
        # Float32 log-softmax one row at a time: with a 256k vocabulary a whole-batch float copy
        # would not fit next to an offloaded model on an 8 GB GPU. The values are the same.
        for g, c, ctx, cont, mismatch in batch:
            i = row_of[tuple((ctx + cont)[:-1])]
            pos = torch.arange(tail - len(cont), tail, device=logits.device)
            target = torch.tensor(cont, dtype=torch.long, device=logits.device)
            row = logits[i, pos].float()
            values = torch.log_softmax(row, dim=-1)[torch.arange(len(cont), device=row.device), target]
            values = values.double().cpu().tolist()
            results[g][c] = Scored(
                sum_logprob=float(sum(values)),
                token_logprobs=values,
                n_tokens=len(cont),
                is_greedy=bool((row.argmax(dim=-1) == target).all()),
                context_tokens=len(ctx),
                boundary_mismatch=mismatch,
            )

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
