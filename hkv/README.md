# HorizonKV on llama.cpp — SWA-aware tiered KV cache, bounded-VRAM L2, and DFlash compatibility

An experimental, opt-in integration of **HorizonKV** (tiered KV cache: pinned attention sinks + hot window + quantized cold archive on host RAM / SSD) into a llama.cpp fork, with extensions for:

- **Hybrid SWA + full-attention models** (e.g., models with a 4:1 SWA-to-full-attention pattern such as Muse Glimmer 1.5: 39 SWA layers on stock KV + 13 full-attention layers on HorizonKV).
- **DFlash-2 speculative decoding** without per-step GPU stalls (pipelined async D2H readback + non-rewriting `truncate` + rollback drain filtering).
- **Bounded-VRAM sparse working set (`--hkv-l2-tokens`)** with fixed GPU hot slots and optional **moment residuals** (`--hkv-residual-tokens`) computed natively in flash-attention via mean-K/mean-V virtual rows and `log(n_b)` mask bias.

Tested on **Windows 11, RTX 5080 (16 GB), CUDA 13.5**, using Muse Glimmer 1.5 30B CoffeyRoast NVFP4 Espresso and its DFlash-2 Lean drafter.

All source changes live in the llama.cpp source tree (`src/llama-memory-tiered.*`, `src/llama-tiered-cache.*`, `src/llama-graph.cpp`, `src/llama-context.cpp`, `common/arg.cpp`, etc.). This `hkv/` folder holds the design notes, all measured result reports, and the Python/PowerShell benchmark harnesses.

---

## 1. Architecture

### SWA vs non-SWA split

Only non-SWA (full-attention) layers are tiered (`il % 4 == 3` on Glimmer 1.5 -> 13 of 52 layers). The 39 sliding-window layers (2,048-token window) stay on a stock `llama_kv_cache` with normal masks, positions, and SWA cache type.

### Full-staging tiered mode (default when `--hkv-tiered` is passed)

Each tiered layer owns:
- `llama_tiered_cache` on host: sinks in RAM, hot ring in RAM, cold archive on SSD (`int8` default, `fp16` control mode) mirrored in host RAM in exact on-disk format to avoid SSD reads per token.
- GPU staging tensors `k_stage`/`v_stage` (`f16` by default, or `cache` = `-ctk/-ctv` type to save VRAM) holding `[sinks][cold][hot]` in position order at fixed row indices, so incremental prefill/decode writes new rows without re-uploading surviving rows.

After each ubatch compute (`post_ubatch`), new GPU K/V rows are read back and appended to `llama_tiered_cache`, spilling evicted hot tokens to the cold archive. Cold readback uses a 4-slot CUDA event pipeline (async `cudaMemcpyAsync` + event sync instead of blocking device synchronize).

### Bounded-VRAM L2 mode (`--hkv-l2-tokens N`)

Instead of a GPU staging row per context token (`O(n_ctx)` VRAM), L2 keeps a fixed GPU working set of `N` selected cold tokens + hot window + sinks:
- Cross-layer cold block scoring on host selects the top cold blocks shared across all 13 tiered layers (one shared mask works across layers).
- Fixed modulo GPU hot slots + non-blocking FIFO drain keep hot tokens resident without GPU-to-GPU full restage.
- Optional moment residuals (`--hkv-residual-tokens R`): per cold block, its mean K/V are exposed as virtual rows with attention bias `log(n_b)` so they act as a count-weighted expectation contribution.

---

## 2. CLI flags (all opt-in; default is stock KV cache)

| Flag | Values | Default | Meaning |
|---|---|---|---|
| `--hkv-tiered` | flag | off | Enable tiered memory on non-SWA layers |
| `--hkv-cold-dtype` | `int8` \| `fp16` | `int8` | Cold archive format. `fp16` is a control to isolate pipeline bugs from quantization |
| `--hkv-stage-dtype` | `f16` \| `cache` | `f16` | GPU staging dtype (`cache` uses `-ctk/-ctv`, e.g., `q4_0`) |
| `--hkv-l2-tokens` | N | `0` | `>0` enables bounded GPU working-set L2 mode with N exact cold-token slots per non-SWA layer |
| `--hkv-residual-tokens` | R | `0` | Number of virtual moment-residual rows (block means with `log(n_b)` mask bias) |
| `--hkv-sink` | N | `4` | Pinned attention sink tokens |
| `--hkv-hot-window` | N | `512` | Hot ring window in tokens |
| `--hkv-dir` | PATH | `./hkv-tiered-cache` | Folder for cold `.kv` files (point at an SSD scratch directory) |

Draft contexts never enable tiered memory (`hkv_tiered = false` in `common/speculative.cpp`), so DFlash drafters keep stock KV.

---

## 3. Summary of measured results

All numbers below come from real runs on the same RTX 5080 and Espresso weights; full methodology, sample outputs, and caveats are in [`results/`](results/) and the linked reports.

### Quality / recall degradation (non-speculative, greedy)

| Test | Stock KV | HorizonKV full cold (`int8` / `fp16`) | Notes |
|---|---|---|---|
| `fp16` cold control | F16 reference | **JS divergence = 0.0, character-identical greedy outputs** | Proves pipeline/masking is exact when cold K/V are unquantized |
| Long-context sparse needles (64k / 124k / 150k) | pass | **100% on tested needles (both `fp16` and `int8` cold)** | Tiered cold did not lose tested sparse needles up to 150k |
| `int8` cold logit/prob shift at 28k | F16 ref | ~0.3–0.5% first-token prob shift | 10–60x closer to F16 than stock `q4_0` KV at 28k |
| 48 random exact codes (dense) | 48/48 | 47/48 (`int8` cold) | One cross-entry mixup |
| Sparse L2 (`--hkv-l2-tokens 2048` + 128 residuals) | 4/4 needles | **3/4 needles** | Missed unfetched cold block -> model confidently confabulated plausible fake code (`AMBER-7741`); 16-token mean block summaries dilute sharp single-key cues (Jensen lower-bound gap), so moment residuals smooth background alignment (e.g., JS 0.365 -> 0.109) without rescuing an unfetched needle |
| Iterative compaction vs tiered (4 compactions on 71.4k tokens, 48 random codes) | 48/48 verbatim, 4/4 gist | **tiered_full: 47/48 verbatim, 4/4 gist** vs **iterative compaction: 23/48 (47.9%) verbatim, 3/4 gist** | Compaction produced confident fake codes on misses; segment 1 compacted 4x fell to 0/12 verbatim ([report](results/RESULTS-compaction-vs-tiered.md)) |

### Speed and VRAM (Espresso, RTX 5080 16 GB)

Portside's real daily-driver baseline (DFlash-2 Lean + `q4_0` global KV + `f16` SWA KV on 54 real turns) measured **~116 tok/s median decode** and **~1,850 tok/s prefill**.

| Mode | Decode speed | Prefill | VRAM / context notes |
|---|---|---|---|
| Non-spec stock KV (matched control) | ~54 tok/s @28k, ~45.5 @64k, ~36.8 @150k | ~2,000+ tok/s | Stock `q4_0` global KV on 13 layers is only ~0.6 GB at 150k |
| Phase 1 naive full restage (superseded) | 0.22 tok/s @150k | ~10 min @150k | Re-uploaded all cold rows every step; fixed in 2A |
| **2A incremental fixed-row staging (non-spec)** | **~53 tok/s @28k/64k, ~36 tok/s @150k (~98% of non-spec stock)** | ~1,420–1,730 tok/s (~73% of stock) | Full staging grows linearly with `n_ctx` |
| **Full cold + async D2H readback + DFlash-2** | **167–186 tok/s on long prompt, ~277 tok/s follow-up** (~97% of same-run stock DFlash) | ~1,850+ tok/s | Started at 74/108 tok/s before async readback & rollback fixes |
| L2 v2 (`2048` slots) non-spec | ~45.4 tok/s (L2-only) / ~43.0 tok/s (+128 residuals) @24k | ~1,490–1,558 tok/s | **Flat O(1) VRAM:** 13,496 MiB total GPU used at `-c 262144` vs 14,796 MiB full staging (~1.3 GB saved) |
| L2 v2 + DFlash (after rollback cache-preservation fix) | **120.5 tok/s long prompt, 102.9 tok/s follow-up** (was 19.1/11.3 before fix) | 1,419 tok/s long | L2 host block selection still costs some non-spec time |

### 1M context load test (`-c 1048576`, verified true `1,048,576` tokens via `/props`)

All three loaded healthy in ~4.5 s with `--fit off -ngl 99`:

| 1M config (no DFlash drafter loaded) | Total GPU memory used | Free VRAM left | Tiny prompt decode |
|---|---|---|---|
| **L2 tiered (`--hkv-l2-tokens 2048`, `f16` stage)** | **13,404 MiB (~13.1 GiB)** | **~2.9 GiB free** | **56.7 tok/s** |
| Stock `q4_0` KV on GPU | 15,569 MiB (~15.2 GiB) | ~0.7 GiB free (tight — WDDM cliff risk) | 3.79 tok/s |
| Stock `--no-kv-offload` (`q4_0` KV in RAM) | 14,837 MiB (~14.5 GiB) | ~1.4 GiB free | 43.1 tok/s |

Note: *loading* 1M context and answering short prompts is proven above; *filling* 1M tokens and recalling buried facts accurately with sparse L2 is **not** solved (retrieval recall on 65k cold blocks with a ~2k-slot working set is the bottleneck). See [RESULTS-1m-load-and-looptest.md](results/RESULTS-1m-load-and-looptest.md) — including an honest account of a mini agent-loop test with tools and unit-test gates where Glimmer's own summaries and tool-calling instinct preserved owner specs on all four context arms.

---

## 4. Full reports (`results/`)

- [`docs/hkv-tiered-cache.md`](../docs/hkv-tiered-cache.md) — Glimmer's original design / tiered cache doc
- [`results/BASELINE-portside-espresso.md`](results/BASELINE-portside-espresso.md) — Portside daily-driver launch config and measured baseline from real turns
- [`results/RESULTS-degradation-1.md`](results/RESULTS-degradation-1.md) — 4-mode degradation benchmark (`fp16` / `int8` cold vs stock F16/`q4_0`)
- [`results/RESULTS-longctx-1.md`](results/RESULTS-longctx-1.md) — 64k / 124k / 150k long-context recall and speed
- [`results/RESULTS-speed-2a.md`](results/RESULTS-speed-2a.md) — 2A incremental fixed-row staging parity and speed
- [`results/RESULTS-dflash-compat.md`](results/RESULTS-dflash-compat.md) — DFlash-2 integration, #3 async readback and rollback fixes (74 -> 167–186 / ~277 tok/s)
- [`results/RESULTS-2b-l2.md`](results/RESULTS-2b-l2.md) — First L2 bounded VRAM test
- [`results/RESULTS-l2v2-residuals.md`](results/RESULTS-l2v2-residuals.md) — L2 v2 fixed hot slots, moment residuals, sparse misses, and L2+DFlash rollback fix
- [`results/RESULTS-compaction-vs-tiered.md`](results/RESULTS-compaction-vs-tiered.md) — Two rounds of compaction vs tiered recall (16/16 tie on category prompt, then 23/48 vs 47/48 on hard random codes)
- [`results/RESEARCH-context-systems.md`](results/RESEARCH-context-systems.md) — Related work (HorizonKV, Quest, NSA, sparse retrieval) and design notes
- [`results/RESULTS-1m-load-and-looptest.md`](results/RESULTS-1m-load-and-looptest.md) — 1M context load measurements and mini agent-loop benchmark (rounds 1 and 2)

---

## 5. Build & run

### Build on Windows (Visual Studio + CUDA + Ninja)

```powershell
# From hkv/scripts (uses HKV_VSDEVCMD and HKV_CUDA_NVCC if set, else searches standard VS paths)
.\hkv\scripts\configure.bat
.\hkv\scripts\build-server.bat
```

Unit tests for the tiered cache primitive (int8, fp16 cold, truncate, save/load):

```powershell
.\build\bin\test-tiered-cache.exe
```

### Run a test server

Set `HKV_MODEL` to your model `.gguf` path and (on Windows if CUDA runtime DLLs are in a nonstandard dir) `HKV_CUDA_BIN` to the CUDA `bin\x64` folder:

```powershell
$env:HKV_MODEL = "C:\path\to\Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf"
$env:HKV_CUDA_BIN = "C:\path\to\cuda\bin\x64"   # optional

# Full cold int8 staging, 32k context, port 8095
.\hkv\scripts\run-server.ps1 -ColdDtype int8 -StageDtype f16 -Ctx 32768

# Bounded-VRAM L2 with 2048 exact cold slots + 128 moment residual rows
.\hkv\scripts\run-server.ps1 -ColdDtype int8 -L2Tokens 2048 -ResidualTokens 128 -Ctx 262144
```

### Benchmarks (`benchmarks/`)

The Python harnesses run an isolated `llama-server` on **port 8095** (never 8094), manage and terminate their own PIDs in `finally` blocks, and write scratch/cold `.kv` files under `HKV_ROOT\scratch` (or `scratch/` next to the repo root).

Environment variables:
- `HKV_ROOT` (defaults to repo root inferred from script location)
- `HKV_MODEL` (target model `.gguf`)
- `HKV_MODEL_DIR` (folder holding model + DFlash drafter GGUFs, for DFlash scripts)
- `HKV_CUDA_BIN` (optional extra `PATH` entry for CUDA DLLs)

Examples:
- `degradation_bench.py`, `stress_and_state.py` — quality / save-restore / confusable-code tests
- `test_2a_speed.py`, `speed_bench_v2.py` — non-spec speed and staging benchmarks
- `test_dflash_compat.py`, `test_l2_dflash.py` — DFlash-2 compatibility & speed
- `test_l2v2.py`, `test_2b_l2.py` — L2 bounded VRAM / residuals benchmarks
- `test_compaction.py`, `test_compaction_hard.py` — compaction vs tiered recall
- `test_1m_load.py` — 1M context load test
- `test_agent_loop.py`, `test_agent_loop_v2.py` — mini tool+gate+review loop experiments (all writes sandboxed to temporary repo folders under `scratch/`)

---

## 6. Known limitations

- Designed and tested on Glimmer 1.5's SWA layout (only non-SWA layers are tiered; requires an SWA split).
- Context shifting (`get_can_shift()`) disabled; cross-sequence `seq_cp` and `seq_id != 0` tier storage are not implemented (`--parallel 1` recommended).
- `mem_other` sharing / speculative draft memory uses stock KV for drafts (deliberate — keeps DFlash fast and correct).
- Sparse L2 mode can miss unfetched cold blocks on exact-string queries and cause confident confabulation; full cold attention (`--hkv-l2-tokens 0`) has near-zero needle loss in our tests.

## Credits & license

- Built on llama.cpp (MIT license) and the moe-tier fork working state.
- `llama-tiered-cache.{h,cpp}` base cache primitive and integration task breakdown: **Glimmer**.
- HorizonKV method & tiered-cache concept: HorizonKV paper authors (see `results/RESEARCH-context-systems.md`).
- HorizonKV `llama_memory_tiered` integration, 2A fixed-row staging, 2B/L2 bounded working set, moment residuals, DFlash async readback/rollback compatibility, and benchmark suite: `bradl3y21` with OpenCode assistant sessions.
