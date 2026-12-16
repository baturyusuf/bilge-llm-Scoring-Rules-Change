# Extension protocol

Written 2026-12-16, after the main study and before any extension item was scored. The commit
that adds this file and `configs/extension.toml` registers the extension.

## 1. Purpose

1. Do the main-study patterns (H1–H3) generalise beyond three models?
2. Are the H1 and H2 contrasts robust to 5-shot prompting?

The registered three-model conclusions of the main study stand as reported and are not re-tested.

## 2. Added models

| Key | Model | Revision | Role |
|---|---|---|---|
| llama3.1-8b | meta-llama/Llama-3.1-8B | d04e592b… | multilingual reference |
| turkish-llama-8b | ytu-ce-cosmos/Turkish-Llama-8b-v0.1 | 8493b0c5… | Llama-3 8B with continued pretraining on Turkish (Llama-3 tokenizer) |
| mistral-7b | mistralai/Mistral-7B-v0.3 | caa1feb0… | 32k vocabulary, English-centric |
| olmo3-7b | allenai/Olmo-3-1025-7B | a81bae42… | open training data, English-centric |
| eurollm-9b | utter-project/EuroLLM-9B | 86235dc2… | trained for European languages including Turkish |
| qwen3.5-9b | Qwen/Qwen3.5-9B-Base | 68c46c4b… | 2026 multilingual base model |

Instruction-tuned models are not included (Turkish-Gemma-9b-v0.1 was excluded for this reason).
A model that the harness cannot load unchanged is reported as not evaluated.

## 3. Tasks

Added models: the four main-study tasks. All nine models: Global-MMLU 5-shot on 2,000 paired items
(sampled with seed 20261216), with the first five dev items of the item's subject, in the item's
language, as demonstrations. Same prompts, formulations, rules, precision and hardware (Colab A100)
as the main study.

## 4. Analysis

- **Generalisation.** The main-study contrasts and verdict rules (`analyze_main.py`) on all nine
  models, Global-MMLU 0-shot. Holm adjustment within each family, which now contains every model
  pair. Reported: the share of meaningful and equivalent contrasts per family, and the contrasts
  that involve Bilge-9B-base.
- **5-shot robustness.** The same contrasts on the 5-shot data, compared with the same 2,000 items
  at 0-shot: direction agreement and the 5-shot minus 0-shot difference with a bootstrap interval.
  Descriptive; no new confirmatory claims.
- **Exploratory.** Tokeniser fertility against rule sensitivity across the nine models; Turkish
  continued pretraining under one tokeniser family (Turkish-Llama-8b against Llama-3.1-8B).
