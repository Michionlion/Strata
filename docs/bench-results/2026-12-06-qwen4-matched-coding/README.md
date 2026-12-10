# Qwen4-35B-A3B coding throughput on an RTX 5070 Ti and two RTX 2080 SUPERs

The follow-up test measured per-GPU memory across ten consecutive warmed waves and updated the cuda reserve. [Follow-up report](../2026-12-07-qwen4-dual-turing-prefill/README.md)

Both production managers served fork commit `68e42d53fe7241d4413dfbc159807b176745ccaf` on December 6, 2026. The Windows engine was rebuilt for SM120 and the Linux engine was built for SM75. Their Python serving code has the same SHA-256 after normalizing line endings.

| Live setting | Winbe | cuda |
|---|---|---|
| GPU | RTX 5070 Ti, 16 GiB | 2 × RTX 2080 SUPER, 8 GiB each |
| CPU | Core i7-12700K | Core i7-11700KF |
| Target weights | Unsloth Q6_K_XL | Unsloth Q6_K |
| Drafter | Full-vocabulary NVFP4, up to 3 proposals | Q8_0, up to 5 proposals |
| Context per slot / slots | 196,608 / 3 | 196,608 / 3 |
| FP16 KV resident window / prefill batch | 12,288 / 4,096 | 8,192 / 2,048 |
| Manager | llama-swap | Docker LLM manager |

The Windows executable SHA-256 is `101b0f860003023f60c48efd930a656ea5daddbc442bfaa3be8df308ef76e9cb`. The Linux executable SHA-256 is `a6d376a2bb5df4ed86460dcd8c5b47e2f91fe143d53a66111b8b50fde560ba5d`. On cuda, GPU 0 ran layers 0–22 and GPU 1 ran layers 23–39 with all three drafters. [Winbe settings](winbe-profile-sanitized.json) · [cuda control settings](cuda-profile-sanitized.json) · [cuda tuned settings](cuda-tuned-profile-sanitized.json)

**The live cuda profile uses a 1,024 MiB expert-cache reserve on GPU 0 and 768 MiB on GPU 1.** With the original 768/768 MiB profile, the engine declined joint prefill on all three warmed 32k waves. With the selected settings it accepted all five warmed waves, as well as a separately measured fresh-start wave. Four of the five warmed waves ran after the 194,834-token review. [Native decisions and memory measurements](cuda-native-admission-summary.json)

| Tuned cuda wave | Maximum joint prefill chunk | Free on GPU 0 / GPU 1 at prefill | All three responses complete |
|---|---:|---:|---:|
| Fresh engine | 20,480 tokens | 913 / 685 MiB | 67.21 s |
| Warm 1 | 8,192 tokens | 467 / 337 MiB | 78.58 s |
| Warm 2 | 4,096 tokens | 385 / 273 MiB | 87.45 s |
| Warm 3 | 4,096 tokens | 385 / 273 MiB | 87.08 s |
| Warm 4 | 2,048 tokens | 307 / 217 MiB | 127.48 s |
| Warm 5 | 2,048 tokens | 307 / 217 MiB | 127.70 s |

The last two native joint prefills each took about 116.5 seconds. GPU 1 needed 50 stage-prefill entries at the 2,048-token chunk size, compared with 26 at 4,096. Those waves completed more slowly than the original profile’s 122.56-second median. Engine memory then held at 7,494 MiB on GPU 0 and 7,664 MiB on GPU 1 across the final two waves and the decode check. Five warmed observations describe this replay; they do not establish a long-run success probability. [Extra requests](cuda-tuned-admissions.jsonl) · [Extra native events](cuda-tuned-admissions-events.log)

## Performance and latency

The table reports the median of three matched rounds for short solo, solo 32k, three 32k and three short requests. The fresh-backend wave and 194,834-token test each ran once per profile. For the 32k workload, a single prompt was approximately 32,770 tokens and returned 384 output tokens. Each three-request wave returned 1,152 tokens.

On cuda the larger reserve cut median three-review completion time by 29%, from 122.56 to 87.08 seconds. Aggregate output throughput including prefill rose 41%. With successive admissions, one client could start answering much sooner. Joint prefill moved the first client’s median first token from 35.49 to 76.86 seconds, while the last client’s improved from 113.00 to 77.28 seconds. Solo 32k decode changed from 54.7 to 53.9 tok/s; its faster prefill shortened the entire request from 41.95 to 33.84 seconds.

In two of Winbe’s three long waves, the first reply finished before the last reply began. Its third wave provided only 0.20 seconds of simultaneous three-slot decode. The independent short-prompt wave gives both hosts a sustained all-slot interval. [Winbe main runs](winbe.jsonl) · [cuda control](cuda.jsonl) · [cuda tuned](cuda-tuned-main.jsonl)

| Workload and metric | Winbe | cuda, 768 MiB | cuda, 1,024 MiB |
|---|---:|---:|---:|
| Short solo, input tok/s | 140.7 | 63.0 | 68.8 |
| Short solo, decode tok/s | 132.8 | 64.9 | 64.2 |
| Solo 32k, input tok/s | 4,067.5 | 948.7 | 1,234.6 |
| Solo 32k, decode tok/s | 118.5 | 54.7 | 53.9 |
| Solo 32k, seconds end to end | 11.33 | 41.95 | 33.84 |
| Three 32k, seconds to earliest first token | 8.44 | 35.49 | 76.86 |
| Three 32k, seconds to latest first token | 33.11 | 113.00 | 77.28 |
| Three 32k, aggregate input tok/s to latest first token | 2,969.3 | 870.0 | 1,272.2 |
| Three 32k, seconds end to end | 39.00 | 122.56 | 87.08 |
| Three 32k, end-to-end output tok/s | 29.54 | 9.40 | 13.23 |
| Three short, simultaneous decode tok/s | 169.7 | 135.7 | 131.1 |
| Three short, end-to-end output tok/s | 143.7 | 112.4 | 109.6 |
| Freshly loaded, three 32k, seconds end to end | 38.41 | 67.18 | 67.21 |
| 194,834-token review, input tok/s | 3,681.4 | 971.2 | 965.8 |
| 194,834-token review, decode tok/s | 102.4 | 52.6 | 49.3 |
| 194,834-token review, seconds end to end | 55.59 | 205.93 | 207.38 |

## Near-limit KV behavior

On every completed 194,834-token trial, the engine reported zero cached input tokens, returned the correct identifier from the start of the prompt, and generated 256 tokens. Winbe finished in 55.59 s. Tuned cuda finished in 207.38 s. A second Winbe trial with 194,837 input tokens finished in 54.67 s and read 953.0 MiB from RAM. [Winbe repeat](winbe-kv.jsonl)

| 194,834-token cold request | GPU-resident tokens | Reported VRAM hit rate | Reported KV block reads | Reported KV fetched from RAM |
|---|---:|---:|---:|---:|
| Winbe | 12,288 | 83.58% | 1,494,310 | 988.5 MiB |
| cuda, 768 MiB reserve | 8,192 | 79.73% | 780,515 | 637.4 MiB on GPU 0 |
| cuda, 1,024 MiB reserve | 8,192 | 77.37% | 813,890 | 742.1 MiB on GPU 0 |

Winbe’s count covers its full single-GPU engine. Cuda has a second GPU with its own layers and counters, so the dual-GPU total exceeds the primary-device figure when that second GPU also reads from RAM.

## Why joint prefill stopped

The native planner requires enough free memory for a 2,048-token prefill chunk and its 96 MiB safety margin. On this model and build the combined threshold was 201 MiB on GPU 0. The manager’s message that two requests are waiting is a scheduling attempt. The decisive native message is `2 more prompt(s) read in the same pass`. On a decline, the engine serves each prompt in turn. [Chunk sizing](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/prefill/prefill.cpp#L8623-L8672) · [Native success and fallback](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/program/generate.cpp#L21791-L21814)

With the original 768 MiB reserve, a fresh cuda backend handled all three prompts together in 67.18 s. After that wave and a solo review, the next three-way admission saw 129 MiB free. The two admissions following a near-limit request each saw 49 MiB. All three fell back to successive prefills. Other GPU compute applications were absent during the post-pause control. A separate, earlier series that overlapped other work also declined all three batches, with 127, 49 and 49 MiB free. [Post-pause native log](cuda-clean-events.log) · [Earlier decisions](cuda-initial-scheduling.json) · [Earlier raw requests](cuda-initial.jsonl)

The 1,024 MiB setting changes how much GPU 0 memory the automatic expert cache may claim. The explicit 768 MiB reserve on GPU 1 preserves its earlier budget. Immediately after warmup, available memory on GPU 0 rose from 655 to 913 MiB. GPU 1 reported 685 MiB in both cases. The verify path builds and retains CUDA graphs for recurring token-window sizes and slot layouts. The sequence of free-memory readings is consistent with first-use allocations and a higher steady memory footprint. The measurements do not identify the owner of every byte or establish a long-term leak rate. [Expert-cache sizing](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/program/generate.cpp#L9910-L9928) · [Graph reuse and eviction](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/core/verify.cpp#L6059-L6071)

One external manager image update occurred between the two cuda reserve tests. The updated image added progress reporting and admin changes. The engine executable, Strata serving code and relevant runtime library build IDs matched. The absolute HTTP wall times include that manager change. The native scheduling outcomes and free-memory readings were captured inside the engine. All runs used production settings appropriate to each host, including different quantization and drafters. The measurements apply to these two complete systems.

## How the requests were matched

Both clients ran on the machine hosting the model and sent streaming chat completions through its production manager. Each manager had a warm model with three slots. We compared the deployed configurations so the differences include quantization, drafting, scheduling, GPU placement, CPU and OS.

We ran a 256-output-token connection-pool coding question, a single 384-output-token Python code review and a simultaneous wave of three 384-output-token reviews. We repeated each workload three times. The solo review used the same source as the first review in the wave. Each request had its own conversation and a fresh leading word. The first two wave prompts used the same excerpts from `difflib.py` and `typing.py` with different leading tokens. The third used `contextlib.py` and `inspect.py`. The prompt generator verifies SHA-256 hashes against the original fixture.

Both endpoints received temperature 0, seed 42, thinking disabled and the request flag `cache_prompt: false`. For Qwen4 we checked cold input using the fresh leading tokens, response counters and native scheduler logs. The three-way cuda scheduler can read waiting requests during the first admission. Their API responses then mark the tokens already read for those individual requests as cached. The filtered engine log in each raw result records jointly read prompt lengths.

Standalone prefill and decode rates use the native engine timers. For a wave, aggregate input throughput divides all three prompt lengths by elapsed time from the earliest send to the latest first token. This includes admission and any overlapping generation. Aggregate decode uses the change in server token counters over the sampled interval when all three slots were decoding with no admission in progress. End-to-end output throughput divides total generated tokens by elapsed time from the earliest send to the last response ending.

Three additional waves of independent short coding prompts about a connection pool, an async rate limiter and a duplicate-file finder isolated simultaneous decode. Each response had a 512-token limit. The requests used the same seeds and streaming settings as the reviews.

Each profile also received an identical 194,834-token solo review using repeated public Python source. It asked for an identifier from the first line, followed by a code review with a 256-token output limit. Winbe received a second, independently prefixed 194,837-token trial. A second cuda trial was interrupted when the host was paused for other work. The primary comparison uses the completed 194,834-token request on each profile. KV RAM traffic is inferred by the engine from missed 4,224-byte block reads. The cold-resume path resets the session maps. On the split Turing host the log covers only the primary GPU's layers. [Counter reset](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/program/generate.cpp#L20995-L21003) · [Counter scope](https://github.com/Michionlion/Strata/blob/68e42d53/engine/src/program/generate.cpp#L24869-L24885)

## Reproduction

Install the desired three-slot profile and start the service. Put the scripts in one directory, then generate the public inputs and select the workloads below. Substitute the local manager URL, native metrics URL, routed model ID and live engine log path. Each invocation requires a fresh output filename. For the fresh-start control, unload the idle backend through its manager, verify that it exits, and let the first request load it again with the same profile. The warmup is separate from the timed reviews.

```sh
python make_prompts.py prompts.json
python replay.py --prompts prompts.json --endpoint "$MANAGER" --metrics "$METRICS" --model "$MODEL" --log "$ENGINE_LOG" --output replay.jsonl
python kv_probe.py --prompts prompts.json --endpoint "$MANAGER" --metrics "$METRICS" --model "$MODEL" --log "$ENGINE_LOG" --output kv.jsonl
python decode_wave.py --endpoint "$MANAGER" --metrics "$METRICS" --model "$MODEL" --log "$ENGINE_LOG" --output decode.jsonl
python fresh_wave.py --prompts prompts.json --endpoint "$MANAGER" --metrics "$METRICS" --model "$MODEL" --log "$ENGINE_LOG" --output fresh.jsonl
python warm_admissions.py --prompts prompts.json --endpoint "$MANAGER" --metrics "$METRICS" --model "$MODEL" --log "$ENGINE_LOG" --output admissions.jsonl
```

Each JSONL entry records server timing, usage, finish reason and request/response hashes. Stream timestamps are seconds on the local monotonic clock relative to the start of the wave. Common-decode samples have a timestamp and a token counter for each slot. The benchmark measures a custom coding workload. A maximum-length three-slot wave and code-review quality were outside its scope.

## Verification and raw measurements

The independent verifier matched prompt hashes, token counts and finish reasons across all three profiles. It also checked that the warmed tuned waves had two accepted followers apiece, using native receipts and the corresponding per-request counters. The published summary includes the exact command to reproduce it after generating the input file. [Verified output and command](summary.json) · [Offline verifier](summarize.py) · [Winbe simultaneous decode](winbe-decode.jsonl) · [cuda control simultaneous decode](cuda-decode.jsonl) · [cuda tuned simultaneous decode](cuda-tuned-decode.jsonl)
