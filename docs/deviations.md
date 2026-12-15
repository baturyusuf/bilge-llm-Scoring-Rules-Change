# Deviations from the pilot protocol

Every change to `docs/pilot_protocol.md`, `configs/pilot.toml` or `splits/` after the
pre-registration commit is listed here with its date and reason.

| Date | Change | Reason |
|---|---|---|
| 2026-12-15 | The pilot runs on a local NVIDIA RTX 4060 Laptop GPU (8 GB). Layers that do not fit on the GPU stay in CPU memory and are moved to the GPU for each forward pass (accelerate offloading). Precision is unchanged (BF16), and all three models run on the same hardware. The protocol did not name a GPU. | Colab L4 and A100 runtimes could not be allocated: 22 requests between 18:00 and 19:05 UTC were rejected with HTTP 502/503, while a T4 was granted at once. The account has compute units but no subscription, and Colab reserves premium GPUs for subscribers. A T4 (15 GB) cannot hold a 9B model in BF16. |
| 2026-12-15 | Hub kernels are switched off (`use_kernels=False`, `USE_HUB_KERNELS=NO`); the run metadata records it. | transformers 5.24 replaces model layers with Hub kernels (e.g. Liger) by default. The first local run stopped while loading Bilge-9B-base because the kernel needs `triton`, which Windows lacks; on Linux the swap would have succeeded silently and changed the numerics. No model had been scored. Every model now runs its reference implementation on every machine. |
| 2026-12-15 | Batching: options of several items are packed into left-padded batches with explicit position ids and a token budget, instead of one right-padded batch per item. | Offloading makes every forward pass expensive, so fewer, larger batches are needed. Tests check that every continuation log-likelihood matches an unpadded single-sequence forward pass (absolute difference below 1e-4 in float32, two architectures). Prompts, data, scoring rules, statistics and decision rules are unchanged. |
