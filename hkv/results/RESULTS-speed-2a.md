# Test #2A results: fixed-row incremental staging speed + recall

Date: 2027-01-01
Script: `speed_bench_v2.py`, raw data `scratch/speed_bench_v2.json`.

## What changed from Phase 1 to 2A

- Staging rows are **fixed by logical position** (`row = pos`) instead of compact `[sinks][cold][hot]` packing where hot rows shift on every spill.
- Sinks and cold records are uploaded only once per row (incremental cold delta from `llama_tiered_cache` cold records; only missing hot rows uploaded on rare fallback, in contiguous runs).
- Current ubatch K/V written by graph `cpy_k`/`cpy_v` directly at position rows; post-ubatch readback appends them to host `llama_tiered_cache` and cold `.kv` archives as before.
- Result: GPU holds full cold data at position order, and math matches Phase 1 exactly (28k parity check: 4/4 needles JS = 0.0 and character-for-character identical 48-token greedy outputs vs Phase 1 `fp16` and `int8` runs).

## Matched non-speculative speed and recall (64k, 124k, 150k)

Flags common to all three runs: `-c 163840 -b 1024 -ub 1024 -ctk q4_0 -ctv q4_0 --cache-type-k-swa f16 --cache-type-v-swa f16 --flash-attn on -ngl 99 --fit off --parallel 1 --load-mode none --no-warmup -t 20 -tb 20 --port 8095`.
Tiered runs add `--hkv-stage-dtype cache` (so staging is `q4_0`), `hot_window = 512`, `sink = 4`.

Each prompt used 4 planted facts (`amber` 2%, `violet` 25%, `delta` 60% in cold; `reactor` 250 tokens from end in hot ring), `n_predict = 32`, `temperature = 0`, `ignore_eos = true`, `n_probs = 50`. First query fresh (`cache_prompt: false`), queries 2–4 reuse document prefix (`cache_prompt: true`).

### Fresh prefill (query 1, processing the whole ~64k / 124k / 150k prompt)

| Context | Stock non-spec prefill | Tiered `fp16` cold prefill | Tiered `int8` cold prefill |
|---|---|---|---|
| 64,089 prompt tokens | **2,320 t/s** (27.6s) | 1,634 t/s (39.2s) | **1,731 t/s** (37.0s) |
| 124,089 prompt tokens | **2,066 t/s** (60.1s) | 1,426 t/s (87.0s) | **1,504 t/s** (82.5s) |
| 150,089 prompt tokens | **1,958 t/s** (76.6s) | 1,370 t/s (109.5s) | **1,421 t/s** (105.7s) |

### Pure decode throughput (32 tokens generated)

| Context | Stock non-spec decode | Tiered `fp16` cold decode | Tiered `int8` cold decode |
|---|---|---|---|
| 64k | **45.4–45.7 t/s** | 44.4–44.5 t/s | **44.5–44.8 t/s** |
| 124k | **39.1 t/s** | 38.3–38.5 t/s | **38.2–38.4 t/s** |
| 150k | **36.8 t/s** | 36.2 t/s (33.7 on one follow-up) | **35.9–36.1 t/s** |

Comparison to Phase 1 tiered decode: Phase 1 ran at **~0.22 t/s at 150k** and ~5 t/s at 28k. Phase 2A achieves **35.9 t/s at 150k (~160x faster)** and **44.7 t/s at 64k**, i.e. **~97–98% of non-speculative stock decode speed** and **~70–75% of stock non-spec prefill speed**.

### Recall and distribution shift

- **Exact recall (`hit` on first output codes):** **100% for every mode and every context length** — stock non-spec, tiered `fp16`, tiered `int8` all hit **12/12 exact needles at 64k, 12/12 at 124k, and 12/12 at 150k** (note: `reactor` at all three lengths is inside the 512 hot window by construction; the other 3 needles per length are in cold).
- `fp16` cold JS divergence vs stock non-spec stays low: ~0.0004–0.0038 across most queries (with staging `q4_0` + physical row order accounting for part of this floor).
- `int8` cold JS vs stock non-spec: ~0.0009–0.007 at 64k; ~0.0026–0.028 at 124k and ~0.004–0.025 at 150k (phrasing drift after exact answers; on `delta` at 150k `int8` answered `94.7 megahertz` then drifted into a "sensitive information... I should not reveal it" tangent while still containing the exact number).

## Follow-up query latency (prefix reuse, `cache_prompt: true`)

Follow-ups (`~14–16` new prompt tokens after prefix trim + 32 generated tokens) on tiered took ~2.5–6s of `prompt_ms` plus ~0.8s decode. Stock follow-up `prompt_ms` is ~0.09s. Remaining overhead on follow-ups comes from tail `seq_rm` truncating into the hot ring (promoting cold records back into hot host ring + partial GPU row sync + full staging mask rebuild). Pure decode throughput is unaffected (~stock non-spec).

## Comparison to Portside's daily-driver baseline (DFlash-2 speculative)

Portside's normal launch (see `docs/BASELINE-portside-espresso.md`) uses DFlash-2 Lean drafting + backend sampling and measured **~116 tok/s median decode** (up to ~197 median on 100–300 token turns) and **~1,850 tok/s prefill** on ~100k prompts.

So non-speculative 2A at **~36–45 tok/s decode** is ~2.5–3x slower on decode than Portside's speculative setup — because it lacks speculative decoding — even though it matches non-speculative stock decode. Getting DFlash-2 to cooperate with tiered target memory is the key to matching daily-driver speed.

Raw logs: `scratch/stock_nospec.server.log`, `scratch/hkv_fp16_2a.server.log`, `scratch/hkv_int8_2a.server.log`.
