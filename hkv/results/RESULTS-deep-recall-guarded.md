# Deep-context recall test (guarded up to ~192k–213k filled) — L2 `int8` with and without DFlash-2

Date: 2027-01-01. Script: `test_deep_recall_safe.py` (published at `hkv/benchmarks/test_deep_recall_safe.py`).
Raw results: `scratch/deep_recall_safe_results.json` (published at `hkv/evidence/raw/deep_recall_safe_results.json`), harness log `deep_recall_safe.log`.
Build: clean production binary with all temporary debug env switches removed (`test-tiered-cache` all checks passed before launch). Also includes `spill_cold` cleanup (reused stack scratch for quantization/record encoding and flushing once per 1,024 records instead of every token — same on-disk byte format, all unit tests pass).

## Setup and safety guard

- Model: Muse Glimmer 1.5 CoffeyRoast NVFP4 Espresso, `-c 524288`, `-ngl 99 --fit off -ctk q4_0 -ctv q4_0 --cache-type-k-swa f16 --cache-type-v-swa f16 -b 1024 -ub 512 -t 20`.
- L2 config: `--hkv-tiered --hkv-cold-dtype int8 --hkv-l2-tokens 2048 --hkv-stage-dtype f16 --hkv-sink 4 --hkv-hot-window 512`.
- Pass A: non-speculative greedy (`temperature: 0`, direct `<|start|>assistant to=user<|message|>` prompt, `n_predict = 40`).
- Pass B: same target config plus Portside's full DFlash-2 flags/env (`temperature: 0` greedy target verification).
- Corpus: varied logistics lines with 6 exact needles planted at fixed positions:
  - `amber` at pos ~10,000 -> `FALCON-8041` (vault access code for project amber)
  - `cobalt` at pos ~45,019 -> `Captain Marlowe` (harbor master of port cobalt)
  - `violet` at pos ~105,034 -> `KESTREL-3917` (vault access code for project violet)
  - `harbor` at pos ~170,053 -> `63.2` megahertz (backup frequency for station harbor)
  - `delta` at pos ~235k and `cinder` at pos ~330k (planted in full doc prefix, never reached by fill before RAM guard stop -> never probed; excluded from recall denominators).
- Prompt cache reuse on both fill chunks and milestone probes (`timings.cache_n` verified: e.g., 16,384 new tokens evaluated per chunk with 16,384+ previously cached).
- Hard RAM guard: if `GlobalMemoryStatusEx` free physical RAM fell below **6.0 GB** before a fill chunk, prefill stopped immediately and probes ran at the last filled depth.

## Measured recall and decode speed by context length

### Pass A — L2 `int8`, non-speculative greedy

| Milestone | Filled context tokens | Cold `.kv` size on SSD | Total GPU memory used (flat!) | `amber` (~10k) | `cobalt` (~45k) | `violet` (~105k) | `harbor` (~170k) | Hits | Non-spec decode t/s |
|---|---|---|---|---|---|---|---|---|---|
| `m64000` | 64,000 | 416 MB | **12,690 MiB** | **Y** `FALCON-8041` | **Y** `Marlowe` | — | — | 2/2 | 43.6–44.0 |
| `m128000` | 128,000 | 835 MB | **12,690 MiB** | **N** -> `KESTREL-3917` | **Y** `Marlowe` | **Y** `KESTREL-3917` | — | 2/3 | 39.3–41.4 |
| `m192000` | 192,000 | 1,254 MB | **12,690 MiB** | **N** -> `KESTREL-3917` | **Y** `Marlowe` | **Y** `KESTREL-3917` | **Y** `63.2` | 3/4 | 40.6–40.7 |
| `guardstop_192000` (repeat probes at same 192k depth) | 192,000 | 1,254 MB | **12,690 MiB** | **N** -> `KESTREL-3917` | **Y** `Marlowe` | **N** -> `VIOLET-4821` | **Y** `63.2` | 2/4 | 39.3–41.7 |

Guard tripped before planned 196,608 fill (`free RAM = 2.67 GB` during probes). Pass A total wall time including fill and all probes: **186.5 s (~3.1 min)**.

### Pass B — L2 `int8` + DFlash-2 (greedy target verify)

| Milestone | Filled context tokens | Cold `.kv` size | Total GPU memory used | `amber` | `cobalt` | `violet` | `harbor` | Hits | DFlash decode t/s |
|---|---|---|---|---|---|---|---|---|---|
| `m64000` | 64,000 | 416 MB | 14,598 MiB | **Y** | **Y** | — | — | 2/2 | **66.7–90.7** |
| `guardstop_212992` (guard tripped at 212,992 fill, free RAM 5.13 GB) | 212,992 | 1,391 MB | 14,755 MiB | **N** -> `KESTREL-3917` | **Y** | **Y** | **Y** | 3/4 | **55.7–89.8** |

Pass B total wall time: **170.5 s (~2.8 min)**.

Prefill throughput during fill dropped gradually with depth: **~1,990 t/s** at 16k -> **~1,760 t/s** at 64k -> **~1,400 t/s** around 180k -> **~1,330 t/s** around 197k–213k. (Chunks immediately after milestone probes were smaller, e.g. 1,536–3,072 uncached tokens, with lower apparent t/s due to short-batch overhead.)

## What the recall pattern tells us (honest interpretation)

1. **Recall on L2 sparse retrieval at ~192k–213k depth is decent, not catastrophic — and much better on most needles than our small 24k L2 tests suggested.** At ~192k–213k context, 3 of 4 needles were recalled verbatim on milestone probes (`Captain Marlowe`, `KESTREL-3917`, `63.2` MHz), and Pass B with DFlash also got 3/4 at 212,992 tokens.
2. **Misses are specific and structured, not random garbage:**
   - The **earliest needle `amber` (~10k)** consistently lost to `violet`'s code (`KESTREL-3917`) — both are `"vault access code for project <name>"` memos with near-identical sentence templates. Because `violet`'s block is often fetched into L2 (or scores higher on mean-K similarity to the query proxy) and `amber`'s deep-cold block is not on GPU, the model reads a *real* code out of context (`KESTREL-3917`) and attaches it to `amber`. That is a classic **confusable-neighbor retrieval substitution**, directly matching what HorizonKV's own multi-key benchmarks struggle with.
   - Borderline stability: on immediate repeat probes at 192k with identical wording but appended prompt position, `violet` flipped from exact `KESTREL-3917` to confabulated `VIOLET-4821`. So marginal block ranking near the top-N cutoff makes exact-string recall slightly sensitive to query position/phrasing.
3. **Where this fits the Portside review/tooling intuition:** single, unambiguous facts (`harbor` frequency, `cobalt` name) recalled cleanly at 200k depth. The failure mode was **two near-identical code memos competing** (`amber` vs `violet` vault codes) — exactly the kind of fact that a tool check (`grep` for `"project amber"` memo on disk or in original log) can disambiguate, whereas trusting raw memory on duplicate-shaped identifiers is risky.
4. **DFlash speed on L2 holds up at ~200k depth:** decode rose from ~40 tok/s non-spec to **~56–91 tok/s** greedy with DFlash (~1.5–2.2x). Note `n_predict = 40` is a short generation window so per-turn speculative acceptance varies; longer 200-token prompts earlier measured ~120 tok/s on L2+DFlash.

## Memory findings (the real blocker to filled-1M on 32 GB RAM today)

- **GPU VRAM is genuinely O(1) flat:** `12,690 MiB` from 16k all the way to 192k in Pass A (and ~14.6 GB with DFlash). Bounded GPU staging works.
- **Host RAM grew far beyond cold data size:**
  - On-disk cold `.kv` across 13 layers was **1.25 GB** at 192k tokens (~6.6 KB/token).
  - Process RSS grew from ~2.0 GB at load to **~12.7 GB** around 190k fill — roughly **40 KB of RSS per context token** during fill.
  - Additionally, **milestone probe batches caused multi-GB temporary commit spikes** (~5 GB during 192k probes — free RAM dropped from 7.91 GB before probes to 2.67 GB right after probes, which is what tripped the guard, and similarly 6.84 GB -> 5.13 GB during Pass B probes).
- When servers stopped cleanly, all RAM returned (**22.41 GB** free after Pass A, **23.10 GB** free after all runs) and GPU dropped back to **257 MiB** after Pass A (408 MiB at final idle desktop). No leaked persistent memory after process exit — so this is live heap/allocator/buffer retention inside the running process, which is fixable.
- Isolation tests run during diagnosis (all cleaned up, debug switches since removed):
  - Stock KV on same fork: host RSS flat after warmup (~2.65 GB at `-c 131072`).
  - Skipping `post_ubatch_append` (`cold_n` stays 0): tiered host RSS flat (`2,639 -> 2,641 MB` from 16k to 28k).
  - Skipping only GPU D2H copies while still calling `cache->append`: RSS still grew at full slope -> not a CUDA readback issue.
  - Pure stack-buffer `spill_cold` + pre-reserved `cold_ram_`: same RSS slope -> not per-token `std::vector` churn in `spill_cold`.
  - `VirtualQueryEx`: growth comes from large retained private blocks (~17 MB per-layer blocks and ~250–300 MB blocks), not small heap fragments.

**Conclusion on 1M recall:** filling toward 1,000,000 tokens on 32 GB RAM is blocked today by this ~40 KB/token host retention (+ probe spikes), NOT by model KV size and NOT by GPU VRAM. Fix path is (a) pinpoint the exact allocation stack retaining host buffers once `cold_n > 0` via heap stack tracing, and/or (b) architectural change for L2: store only block mean summaries (~1.7 KB/token) in private heap and read selected cold blocks from `.kv` on demand (letting Windows file cache — which is pageable under pressure — hold hot cold pages instead of private heap).
