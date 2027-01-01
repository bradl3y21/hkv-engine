# Test #2B results: L2 bounded GPU working set (small fixed VRAM for cold blocks)

Date: 2027-01-01
Script: `test_2b_l2.py`, raw data `scratch/l2_results.json`.

## How L2 mode works (`--hkv-l2-tokens N`, default `0` = off)

When `N > 0` (requires `--hkv-tiered`), `llama_memory_tiered` switches to a fixed-size GPU staging tensor per non-SWA layer of `n_stage = GGML_PAD(sink + hot_window + n_ubatch + N, 64)` rows — independent of total context length `n_ctx_seq`. Layout:

- Sink slots `[0, sink_n)` — pinned exact sinks (uploaded from host once until reset).
- Hot region `l2_hot_base .. l2_hot_base + hot_n` — current host hot ring uploaded each step; current ubatch K/V written by graph `cpy_k`/`cpy_v` immediately after into `[row0, row0 + n_tokens)` so hot + current tokens are contiguous.
- L2 region `l2_base .. n_stage` — `n_l2_blocks` slots of `B = 16` cold tokens each, shared across all 13 full-attention layers (cross-layer selection; single shared mask works for all layers).

Cold blocks live in host RAM (`cold_ram_` mirror) and SSD `.kv` files. Selection runs every 4 steps (and after resets): each cold block's cached mean K vector (computed incrementally once per full 16-token block) is scored by dot product against the mean of the last 16 hot K vectors of each layer, normalized per layer and summed across layers (`KVDrive`-style cross-layer aggregation), with a small stickiness bonus (`+0.05`) for blocks already resident in L2 to avoid churn. Slot assignment preserves existing resident blocks in their current slots so blocks already on GPU are **not re-uploaded**; only changed slots get uploaded via `decode_cold_records` + `pack_rows` + `ggml_backend_tensor_set`.

Every staging slot's true logical position is put into `kpos` and converted into a standard causal mask (`0` if allowed else `-inf`); sinks, hot, and L2 cold positions are disjoint (cold `< cold_end <= hot positions`), so no token is duplicated. `n_kv` is fixed to `n_stage` so graph topology stays constant and graph reuse works across steps.

## 1. Measured GPU VRAM footprint via `nvidia-smi` at `-c 262144` (256k context)

Total GPU `memory.used` measured externally by `nvidia-smi` (idle desktop baseline before launch = **1,081 MiB**). Both modes ran a short generation cleanly (story prompt, `n_predict = 32`).

| Mode (server context `-c 262144`) | Total GPU `memory.used` | Delta vs idle | Decode speed on short story | Remaining free VRAM on 16 GB card |
|---|---|---|---|---|
| Full staging (`q4_0` staging, `-ctk q4_0 -ctv q4_0`) | **14,796 MiB** (~14.45 GiB) | 13,715 MiB | 58.3 tok/s | ~1.51 GiB |
| **L2 bounded** (`--hkv-l2-tokens 2048`, `f16` staging) | **13,500 MiB** (~13.18 GiB) | 12,419 MiB | 55.1 tok/s | **~2.76 GiB** |

Key observations:
- **L2 used 1,296 MiB (~1.27 GiB) less total GPU memory** than full staging even though L2 used `f16` staging and the baseline used `q4_0` staging. Savings come from two places:
  1. Fixed small staging (`~39 MiB` of fp16 K/V rows for 3,072 slots × 13 layers vs `q4_0` full staging of `~468–1,000 MiB` at 262k).
  2. **Flash-attention workspace reservation**: worst-case compute reserve uses `n_kv = n_stage`, so full staging reserved FA workspace for `262k` KV columns while L2 reserved for only `3k` columns.
- L2's GPU footprint is **flat in `-c` and barely varies with `N`**:
  - L2 1,024 at `-c 32768`: `13,506 MiB` used after requests.
  - L2 2,048 at `-c 32768`: `13,518 MiB` used; at `-c 262144`: `13,500 MiB` used (within ~12 MiB — pure fixed working set!).
  - L2 8,192 at `-c 32768`: `13,602 MiB` used.
- Because L2 keeps GPU usage around ~13.5 GB (leaving ~2.8 GB free on the 16 GB card), it stays well clear of the **WDDM oversubscription cliff** that Portside's notes documented at 256k with DFlash (~15.7–15.9 GiB used -> spill -> 20–37 tok/s).

## 2. Recall and speed with sparse L2 budgets at ~24k tokens

All modes in this comparison: `--hkv-tiered --hkv-cold-dtype int8`, F16 staging for tiered (`--hkv-stage-dtype f16`), `-ctk f16 -ctv f16` (SWA f16), `-c 32768 -b 1024 -ub 512 -t 20 -tb 20`, `temperature = 0`, `n_predict = 32`. Four needles: 3 at cold depths (3%, 25%, 65% of 24k -> ~23.5k cold tokens in cold storage) and 1 hot-ring control 220 tokens from end.

- `ref_full` = full staging (all ~23.5k cold tokens attended on GPU per step).
- `l2_1024`, `l2_2048`, `l2_8192` = only that many cold tokens resident on GPU in L2 slots per layer (so L2 1,024 holds **~4.4%** of cold tokens on GPU at a time, L2 2,048 holds ~8.5%, L2 8,192 holds ~34%).

| Mode | Exact recall (`hit` count out of 4) | Avg non-spec decode tok/s | GPU `memory.used` after queries |
|---|---|---|---|
| `ref_full` (all cold on GPU) | **4 / 4** | **53.44 tok/s** | 13,922 MiB |
| `l2_1024` (~4% cold resident on GPU) | **4 / 4** | 38.20 tok/s | 13,506 MiB |
| `l2_2048` (~8.5% cold resident on GPU) | **4 / 4** | 37.59 tok/s | 13,518 MiB |
| `l2_8192` (~34% cold resident on GPU) | **4 / 4** | 34.65 tok/s | 13,602 MiB |

### Output probability / phrasing differences (JS divergence vs `ref_full`)

| Mode | amber (cold) | violet (cold) | delta (cold) | reactor (hot control) |
|---|---|---|---|---|
| `l2_1024` | 0.3195 | 0.3839 | 0.3879 | 0.0846 |
| `l2_2048` | 0.3464 | 0.2963 | **0.0129** | 0.0745 |
| `l2_8192` | 0.3476 | **0.00061** | **0.0125** | 0.0134 |

**Interpretation:**
- **Retrieval into L2 worked on these 4 targets:** even at L2 1,024 (~4% cold resident on GPU) all 4 exact strings were still recalled (`FALCON-8041`, `Valerius`, `94.7`, `BLUEBELL`) — cross-layer block scoring pulled the relevant blocks into L2 slots. However, **4 targets is a small sample**: with larger multi-needle sets, any target whose block is *not* currently selected into L2 would be attended over poorly (only summarized via other blocks, which here are simply absent from attention). This is the classic sparse-fetch tail risk from the papers (Compression Square + HKV zero-drop warnings).
- **Why JS divergence is large (~0.3) even when recall hits on L2 1k–2k:** most cold non-selected blocks are *absent* from attention in L2 mode, so hidden states on earlier layers shift — changing phrasing/template choices. Where models wrapped the answer (`"The harbor master ... is **Captain Valerius**."`) vs stock's direct `"Captain Valerius..."`, `p_expected` on the first token dropped even though the exact answer still appeared. When a needed block IS in L2 and wording matches (`l2_2048` delta JS 0.0129; `l2_8192` violet JS 0.00061), divergence drops to near-reference levels — confirming the mechanism is selection/fetch completeness + earlier-layer hidden state differences.
- **Speed of v1 L2 (34–38 tok/s) is currently slower than full staging (53.4 tok/s at 24k):** smaller GPU attention helps, but v1's orchestration pays for it on CPU:
  - Full drain of pipelined readback FIFO (`drain_pending_to_cache(0)`) on every `prepare` stalls CPU until newest GPU D2H readback completes each step.
  - Re-uploading all ~512 hot rows per layer each step from host floats (~6.6 MB/step) instead of leaving unchanged hot rows on GPU and letting `cpy_k` write new rows.
  - Cross-layer block scoring + L2 slot upload bookkeeping on the critical path.
  Optimizations are straightforward (fixed GPU hot slots via `cpy_k` like full mode, position-indexed slot flags without full FIFO stall, less frequent selection refresh), so v1 speed is an implementation cost, not an inherent L2 floor.

## Bottom line for #2B vs #2A

- **#2A (full fixed-row staging)** is the best mode for speed and recall today: ~53 tok/s non-spec at 24k (and 167–186 / 277 tok/s with DFlash after #3), near-zero int8 cold loss, but VRAM scales linearly with context (`n_stage = n_ctx`) -> uses ~14.8 GB at 256k (`q4_0` staging).
- **#2B (L2 bounded working set)** proves **flat O(1) VRAM works in llama.cpp on Windows** (~13.5 GB total GPU footprint even at `-c 262144`, saving ~1.3 GB vs full q4 staging and avoiding 256k compute-buffer bloat). Recall on 4 targets held even at 4% cold residency, but distribution shifts are larger than full cold attention (JS ~0.01–0.35 depending on whether needed blocks stay selected) and v1 host orchestration reduces non-spec decode speed to ~35–38 tok/s.
- A strong candidate for a practical hybrid next step is **moment-residual / summary support for unfetched cold blocks** (HKV's zero-drop residual) + the non-blocking hot-row GPU layout from 2A — keeping L2's flat low VRAM while reducing both distribution shift and host stalls.
