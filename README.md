# Scoring rules and formats in likelihood-based LLM evaluation

Code for scoring open-weight base language models on multiple-choice benchmarks under different
answer formats (cloze vs. letter choice) and scoring rules (sum, per-token, per-character,
per-byte, per-word, PMI), on paired Turkish and English items.

Protocols: [pilot](docs/pilot_protocol.md), [main study](docs/main_protocol.md),
[extension](docs/extension_protocol.md), [deviations](docs/deviations.md).

## Usage

```bash
pip install -e ".[dev]"
pytest

python -m scoring_rules.run --config configs/main.toml --model bilge-9b
python -m scoring_rules.analyze_main --config configs/main.toml
```

`run` stores per-option, per-token log-probabilities in `results/<name>/raw/`; every scoring rule
is computed from them afterwards. GPU runs used the notebooks in `notebooks/` on Colab.

## Layout

| Path | |
|---|---|
| `src/scoring_rules/data.py` | dataset loaders pinned to Hub revisions |
| `src/scoring_rules/prompts.py` | prompt templates |
| `src/scoring_rules/lm.py` | continuation log-likelihoods |
| `src/scoring_rules/rules.py` | scoring rules |
| `src/scoring_rules/run.py` | scoring runs |
| `src/scoring_rules/analyze.py`, `analyze_main.py` | bootstrap analysis |
| `configs/`, `splits/` | run configurations, Belebele passage split |

## Models and data

Built with Bilge — https://bilge.gov.tr/license. This work is independent of TÜBİTAK BİLGEM.
Model and dataset licences apply as stated on their Hub pages.
