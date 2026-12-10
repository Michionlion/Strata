# Keeping joint prefill fast on two RTX 2080 SUPERs

After the mixed workload warmed the engine, **ten consecutive three-slot coding waves showed 0 MiB of additional retained GPU memory** at the precision of NVIDIA’s process counters. Every wave started native prefill with 561/601 MiB free, used joint prefill and selected 16,384-token chunks on both cards. The live profile now reserves 1,280 MiB on GPU 0 and 1,152 MiB on GPU 1 when sizing the expert caches. [Live settings](profile-sanitized.json) · [Ten-wave summary](ten-wave-summary.json)

![Free VRAM on both GPUs drops during warmup, then stays flat across ten more waves.](joint-prefill-vram.png)

## Ten consecutive waves

The same native PID and start time were present throughout. All 30 requests had distinct hashes, the three prompt lengths were exactly 32,770 / 32,770 / 32,769 tokens in every wave, and each request generated 384 output tokens. All ten native co-reads completed. The 22 idle observations (two before testing, two after each wave) agreed on both device-free and per-process memory. No new graph captures, evictions or memory errors appeared in the per-wave logs. The median wall time was 67.15 s, with a 64.03–70.14 s range. This tests the warmed three-slot review workload; configurations introducing additional graph layouts or other GPU users can have different memory requirements. [Raw requests](ten-waves.jsonl) · [Idle memory readings](ten-waves-memory.jsonl) · [Native events](ten-waves-events.log)

| Wave | Free at native prefill, GPU 0 / 1 (MiB) | Common chunk (tokens) | Idle engine VRAM, GPU 0 / 1 (MiB) | Native prefill (s) | End to end (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 561 / 601 | 16,384 | 7,240 / 7,280 | 58.73 | 70.09 |
| 2 | 561 / 601 | 16,384 | 7,240 / 7,280 | 58.70 | 69.93 |
| 3 | 561 / 601 | 16,384 | 7,240 / 7,280 | 52.99 | 64.31 |
| 4 | 561 / 601 | 16,384 | 7,240 / 7,280 | 53.01 | 64.25 |
| 5 | 561 / 601 | 16,384 | 7,240 / 7,280 | 58.76 | 69.87 |
| 6 | 561 / 601 | 16,384 | 7,240 / 7,280 | 58.70 | 69.91 |
| 7 | 561 / 601 | 16,384 | 7,240 / 7,280 | 58.94 | 70.14 |
| 8 | 561 / 601 | 16,384 | 7,240 / 7,280 | 53.02 | 64.03 |
| 9 | 561 / 601 | 16,384 | 7,240 / 7,280 | 53.00 | 64.43 |
| 10 | 561 / 601 | 16,384 | 7,240 / 7,280 | 53.02 | 64.16 |

## Performance with the additional reserve

| Matched workload | 1,024 / 768 MiB | 1,280 / 1,152 MiB |
|---|---:|---:|
| First three warmed 32k waves, median completion time | 87.08 s | 64.77 s |
| Final two warmed 32k waves, individual completion times | 127.48 / 127.70 s | 65.30 / 64.22 s |
| Final two waves, mean native joint prefill time | 116.55 s | 52.49 s |
| Final two waves, native chunk on both GPUs | 2,048 tokens | 18,432 tokens |
| Final two waves, later-stage prefill entries | 50 | 6 |
| Solo 32k review, median input tok/s | 1,234.6 | 1,455.8 |
| Solo 32k review, median decode tok/s | 53.9 | 51.6 |
| Three short coding requests, median simultaneous decode tok/s | 131.1 | 121.0 |
| Cold 194,834-token review, end to end | 207.38 s | 212.65 s |

The two late review waves finished about 49% sooner. Reducing the automatic expert cache makes space for prefill and costs some decode throughput, about 4% on the solo 32k review and 8% during three-way short-prompt decode in this replay. Both profiles retrieved the expected identifier at the start of the near-limit prompt with zero cached input tokens and generated 256 output tokens. [Fresh, main and near-limit timings](main.jsonl) · [Late review timings](admissions.jsonl) · [Short decode timings](decode.jsonl)

## Why identical-length reviews started taking longer

Each request wave supplied about 98,300 prompt tokens across three slots. The engine replans its layer-major prefill workspace on every admission. It asks CUDA how much memory is free on each GPU, keeps the 96 MiB safety margin, and chooses a chunk that fits both stages in multiples of the 2,048-token prefill batch. The configured 20,480-token target is a ceiling. [Workspace sizing](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/prefill/prefill.cpp#L8624-L8672) · [Two-stage selection](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/prefill/prefill.cpp#L8730-L8779)

The prompts had similar lengths, but not every response accepted the same draft tokens or finished at the same time. That exposed new verification graph layouts. The old profile’s native log records captures for two rows of slots 0, 1 and 2, then single-slot layouts. After the remaining slot-0 layout first appeared, the free-memory readings went from 385/273 MiB to 307/217 MiB on GPUs 0/1. The same readings recurred on the next wave. Some of the change coincided with graph captures; there is no per-allocation trace attributing every byte. Strata releases temporary combined-prefill scratch after use and retains verification graphs for reuse. [Control graph capture log](control-graph-captures.log) · [Capture and graph-cache limits](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/core/verify.cpp#L6059-L6071) · [Workspace cleanup](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/prefill/prefill.cpp#L8814-L8823)

For this FP16 expert path, with pinned residual rows and the safety margin included, 4,096 tokens require about 241 MiB free on each card, 12,288 need 403 MiB, 16,384 need 484 MiB and 20,480 need 565 MiB. GPU 1's 217 MiB forced the 2,048-token choice for both stages. The second stage processed 50 prefill entries at 2,048, up from 26 at 4,096 and 14 at 8,192. Native joint prefill took roughly 116.5, 75.7 and 66.2 seconds respectively on those waves. [Earlier measurements](../2026-12-06-qwen4-matched-coding/cuda-native-admission-summary.json)

## Reading the chunk sizes

The two matched late-wave cases fit 18,432-token chunks with 561/601 MiB free. The ten-wave stress uses single-letter prefixes that make the joint engine read 98,302 rows. Strata balances these across six chunks. Six chunks of 16,384 can hold 98,304 rows; the earlier late-wave inputs were just over that boundary. Their even division rounded up one further 2,048-token step. A 16,384-token chunk for the slightly shorter input therefore fits the same allocation budget. [Even-size calculation](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/prefill/prefill.cpp#L8759-L8777)

## Comparison method

The same two-card Qwen4-35B-A3B server ran the same saved coding requests through its production manager. The native engine is from `68e42d53`. The model uses a Q6_K target, a Q8_0 drafter on all three slots, 196,608 tokens of context, FP16 KV and an 8,192-token GPU-resident window. GPU 0 runs layers 0–22 and GPU 1 runs layers 23–39 plus the drafters. The inner prefill batch is 2,048 and the maximum requested layer-major chunk is 20,480.

The control reserved 1,024 MiB on GPU 0 and 768 MiB on GPU 1. The revised profile changes the two automatic expert-cache reserve values to 1,280 MiB and 1,152 MiB. The fresh and main replays use the same request order on both profiles. For the final two warmed waves, the candidate had already run the simultaneous short-prompt decode test. The control ran that test after those waves. The final-wave comparisons match input hashes and token counts, with that difference in prior GPU state. The near-limit test checks an identifier from the first line of a 194,834-token coding prompt. [Control measurements and reproduction scripts](../2026-12-06-qwen4-matched-coding/README.md)

## Reproduce the ten-wave test

Use the [matched coding replay scripts](../2026-12-06-qwen4-matched-coding/) to warm the production profile with the fresh three-review test, the main replay (including a near-limit request), three short-prompt decode waves and the two extra 32k admissions. Keep the engine loaded. From the earlier report directory, run the following in the serving container, passing the production manager URL, native metrics URL, model ID and engine log already used by the replay. The native engine must be visible under Linux `/proc`, and NVIDIA process-memory accounting must be available through `nvidia-smi`.

```sh
python make_prompts.py prompts.json
PYTHONPATH=. python ../2026-12-07-qwen4-dual-turing-prefill/ten_wave.py \
  --endpoint "$MANAGER" --metrics "$METRICS" --model "$MODEL" \
  --prompts prompts.json --log "$ENGINE_LOG" --output ten-waves.jsonl
```

The harness waits until all slots and the manager are idle, verifies the native process start identity, and samples process and device memory twice, a second apart. It does this before the sequence and after each wave. Each request has a distinct one-letter prefix, with a fixed token count per slot and a 384-token output limit. Responses contain request hashes, usage, first-token timestamps and engine timings. The separate, per-wave native log records whether the joint prefill actually completed, as well as its chunk sizes, available VRAM and graph events.

Run `python verify_ten.py PROMPTS_JSON EVIDENCE_DIRECTORY` to verify all 30 request digests and output lengths, the ten completed native reads and the 22 snapshots from the same process.
