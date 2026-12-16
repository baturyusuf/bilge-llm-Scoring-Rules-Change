# Run log: timings, hardware and compute

Times are UTC unless marked TRT (Türkiye, UTC+3). Model start/finish times come from each run's
`*__meta.json`; per-task times from the modification times of the result files. Compute is in
Colab compute units (CU). This file records how long things took, not results.

## Pilot (2026-12-15)

| Run | Hardware | Bilge-9B-base | gemma-2-9b | Qwen3-8B-Base |
|---|---|---|---|---|
| Colab, browser runtime, commit `b7c4ea0` | A100-SXM4-80GB (High-RAM, ~13.1 CU/h) | 20:14:05–20:17:05 (3 min 00 s) | 20:19:08–20:23:25 (4 min 17 s) | 20:24:34–20:28:13 (3 min 39 s) |
| Local, commit `d2040b5` (hardware comparison only) | RTX 4060 Laptop 8 GB, CPU offloading | 19:51:11–20:25:29 (34 min 18 s) | – | – |

Pilot scope per model: Belebele pilot (306 questions × 2 languages) and ARC-Challenge (1,172 × 2),
cloze and letter formulations. The Colab pilot cost about 4.4 CU (381.89 → 377.52).

Colab CLI allocation attempts on 2026-12-15: L4 and A100 requests failed from about 16:48 to
19:05 (one timeout, then HTTP 502/503 on every attempt, 22 of them in an alternating loop
18:00–19:05), and again with `--public-api` and after the Google AI Pro subscription (19:26, 19:50).
A T4 was granted at once (17:50:07, 22 s end to end). The same account got an A100 from the
browser UI.

## Main study (2026-12-16)

Local attempt (RTX 4060, offloading, commit `96b98bd`): started 06:51:54, stopped at about 06:59
after 832 of 14,042 Global-MMLU Turkish items (0.50 s per item, both formulations). The computer
used 97% of its RAM. No task file was written.

Colab run (browser runtime, A100-SXM4-40GB Standard, ~9.6 CU/h, commit `fb406c4`):

| Step | Time (TRT) | Duration |
|---|---|---|
| Notebook start, A100 attached, install, secret and Drive permissions, smoke test | ~10:00–10:09 | ~9 min |
| Bilge-9B-base | 10:09:01–10:52:58 | 43 min 57 s |
| gemma-2-9b | 10:55:35–12:01:57 | 66 min 22 s |
| Qwen3-8B-Base | 12:03:07–12:57:24 | 54 min 17 s |
| Confirmatory analysis (10,000 bootstrap replicates) and runtime release | 12:57–12:58 | < 1 min |

Per-task completion times (TRT), model by model:

| Task | Bilge-9B-base | gemma-2-9b | Qwen3-8B-Base |
|---|---|---|---|
| Global-MMLU Turkish (14,042) | 10:27 (Turkish scoring 932 s) | 11:27 | 12:30 |
| Global-MMLU English (14,042) | 10:47 | 11:52 | 12:49 |
| Belebele held-out Turkish / English (594 each) | 10:48 / 10:49 | 11:54 / 11:55 | 12:51 / 12:52 |
| TurkishMMLU (897) | 10:51 | 11:57 | 12:54 |
| ARC-Challenge-TR 25-shot (300) | 10:52 | 12:01 | 12:57 |

gemma-2-9b took about 1.5 times as long as Bilge (eager attention for soft-capping, 256k
vocabulary, about 1.6 times as many Turkish tokens). Qwen3-8B-Base produces about 1.9 times as
many Turkish tokens per word as Bilge, which lengthened its Turkish tasks.

Scoring time for all three models: 10:09:01–12:57:24 (2 h 48 min). Compute for the main run,
including the CPU session used to read the results from Drive: about 27.9 CU (377.52 → 349.59).

The browser tab that started "Run all" was moved out of the extension's tab group and later
closed (between about 11:00 and 11:20 TRT); the runtime kept executing,
but no browser could reattach to it while the long cell ran. Progress was followed through the
per-model archives saved to Google Drive, read from a separate CPU session.

Local re-analysis of the downloaded raw files (analysis only, CPU): 9.8 s; every table identical
to the Colab output.
