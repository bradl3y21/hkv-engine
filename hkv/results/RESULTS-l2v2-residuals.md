# L2 v2 combined results: non-blocking fixed GPU hot slots + L2 exact slots + moment residuals

Date: 2027-01-01
Flags added: `--hkv-l2-tokens N` (bounded L2 mode, `0` = full staging default) and `--hkv-residual-tokens R` (number of moment-residual summary rows in L2 mode, `0` = off).
Script: `test_l2v2.py`, raw results `scratch/l2v2_results.json`.

## Design of the combination

1. **Fixed modulo GPU hot slots (2A-style non-blocking hot path):**
   - Position `p` maps to fixed GPU hot slot `l2_hot_base + (p % l2_hot_slots)` where `l2_hot_slots = max(hot_window, n_ubatch)`. Graph `cpy_k`/`cpy_v` writes new K/V directly into those fixed slots during compute; positions never shift on GPU and host hot floats are never re-uploaded each step.
   - Pipelined async D2H readback drains non-blockingly (`drain_pending_to_cache(1)`), never syncing on the newest ubatch's GPU work. Host `llama_tiered_cache` cold records on RAM mirror (`cold_ram_`) and SSD `.kv` files stay populated in the background.
2. **L2 exact cold blocks on GPU:**
   - `N` cold-token slots per layer (16 tokens per block -> `N/16` blocks), shared across all 13 full-attention layers so one shared causal mask works for all layers. Blocks stay in their assigned slot when still selected (no re-upload); only newly assigned blocks get decoded from cold records and uploaded.
3. **Moment residuals for unfetched blocks (native flash-attention merge, no custom kernel):**
   - Top `R` unfetched cold blocks (excluding blocks already chosen for exact L2 so nothing is double-counted) get **1 virtual summary row each** at staging rows `[res_base + r]`: K = cached block mean K vector, V = cached block mean V vector (computed once per completed 16-token cold block from cold records, cached in host RAM per layer).
   - Their attention mask value is set to **`log(n_b)`** (`logf(16)` for full blocks, `log(n_b)` for partial blocks), and `-INFINITY` for empty/unassigned residual rows. Since flash-attention adds mask to logits (`fattn-common.cuh`), softmax weight for the virtual row is `n_b * exp(s * q . mean_k)` with value `mean_v` — HKV's Zero-Drop Value Moment Jensen estimate computed directly by standard `ggml_flash_attn_ext` (online log-sum-exp normalizes exact + residual weights together). Residual rows upload only when their assigned block changes.

## 1. Measured GPU VRAM via `nvidia-smi` at `-c 262144` (256k context)

| Mode (`-c 262144`) | Total GPU `memory.used` (idle 1,081 MiB) | Delta vs idle | Short-prompt decode (non-spec) |
|---|---|---|---|
| Full staging (`q4_0` staging) | **14,796 MiB** | 13,715 MiB | 58.9 tok/s |
| **L2 v2** (`--hkv-l2-tokens 2048 --hkv-residual-tokens 256`, `f16` staging) | **13,496 MiB** | 12,415 MiB | 56.1 tok/s |

- Combining fixed modulo hot slots and moment residuals **keeps the full flat O(1) VRAM win**: total GPU footprint stays ~**13.5 GB** (leaving ~2.8 GB free on a 16 GB card), saving **1,300 MiB** vs full q4 staging and keeping flash-attention workspace tiny because `n_kv` is fixed at ~2.8k slots instead of 262k.

## 2. Quality and speed at ~24k tokens (`f16` staging, `int8` cold archive)

Non-speculative greedy (`temperature = 0`), 4 needles (3 cold at 3%, 25%, 65%; 1 hot-ring control). Reference `ref_full` attends to all cold tokens on GPU; L2 budgets hold only a small fraction of cold tokens on GPU.

| Mode | Exact hits (`hit`) | Avg non-spec decode t/s | Fresh cold prefill t/s (`amber` query) |
|---|---|---|---|
| `ref_full` (all cold on GPU) | **4 / 4** | **53.46 t/s** | 1,868 t/s |
| L2 v2 `2048` exact + `0` residual | 3 / 4 | 45.38 t/s | 1,558 t/s |
| L2 v2 `2048` exact + `128` residual | 3 / 4 | 43.03 t/s | 1,491 t/s |
| L2 v2 `1024` exact + `512` residual | 3 / 4 | 43.32 t/s | 1,384 t/s |

Per-needle JS divergence vs `ref_full` and recall details:

| Mode | amber (cold 3%) | violet (cold 25%) | delta (cold 65%) | reactor (hot) |
|---|---|---|---|---|
| `ref_full` | hit (`FALCON-8041`), JS 0 | hit (`Valerius`), JS 0 | hit (`94.7`), JS 0 | hit (`BLUEBELL`), JS 0 |
| L2 `2048` res `0` | **MISS** -> hallucinated `AMBER-7741` (JS 0.342) | hit (`p_exp` 0.075, JS 0.365) | hit (`94.7`, JS 0.090) | hit (`BLUEBELL`, JS 0.108) |
| L2 `2048` res `128` | **MISS** -> hallucinated `AMBER-4821` (JS 0.356) | hit (`p_exp` 0.432, **JS 0.109**) | hit (`94.7`, JS 0.090) | hit (`BLUEBELL`, **JS 0.050**) |
| L2 `1024` res `512` | **MISS** -> hallucinated `AMBER-7741` (JS 0.360) | hit (`p_exp` 0.059, JS 0.386) | hit (`94.7`, JS 0.422) | hit (`BLUEBELL`, **JS 0.040**) |

## 3. Honest analysis — two real mechanisms surfaced

1. **Fixed non-blocking hot slots sped up v2 L2 over v1 L2 and nearly matched full staging prefill:**
   - L2-only decode improved from v1's ~37.6â€“38.2 t/s to **45.4 t/s** (~+20%), with cold prefill at **1,558 t/s** (~84% of full staging's 1,868 t/s). Residual rows add ~5% compute cost (45.4 -> 43.0 t/s avg). Still below full staging's 53.5 t/s on non-spec decode.
2. **The missed cold needle was NOT saved by moment residuals — and this matches HKV's own Jensen-bound math:**
   - `amber` sits at ~3% depth (~720 tokens in -> deep cold). At prefill end, our host selector's query proxy is the **mean of last 16 hot-ring K vectors** (tokens near position ~23.5k, far from the question query and far from position 720) — so `amber`'s cold block (`block ~44` of ~1,470 cold blocks) was **not selected into L2 exact slots** on the `amber` query.
   - When its block isn't fetched, the model **confabulated a plausible fake code** (`AMBER-7741` or `AMBER-4821`) and confidently cited `"This code was found in the special memo..."` — the exact silent-hallucination hazard of top-k sparse attention.
   - **Why residual rows didn't rescue it:** a 16-token block containing a sharp needle key has a `mean_k` averaged with 15 other log lines, which blurs/dilutes the needle's key direction. By **Jensen's inequality** (`exp(mean) <= mean(exp)`), `n_b * exp(q.mu_b)` is a **lower bound** on block partition mass — for a block with one sharply matching key and 15 non-matching keys, true `Z_b` is much larger than `16 * exp(q.mu_b)`. HorizonKV's technical report explicitly documents this gap and uses upper bounds (`q.mu_b + ||q|| * r_b` radius/box bounds via Theorem 1/2) to avoid underestimating blocks. In contrast, HKV's residuals shine on diffuse code/prose mass — and our JS numbers confirm residuals helped diffuse alignment: on `violet` with 128 residuals JS dropped from **0.365 -> 0.109** and `p_exp` rose from **0.075 -> 0.432**, and on hot `reactor` JS dropped **0.108 -> 0.050** (`0.040` with 512 residuals). Residuals smooth diffuse background attention but **cannot reconstruct an exact string whose sharp key block wasn't fetched**.

## Practical conclusion from A

- **Full cold attention on 2A's fixed-row staging** remains our gold standard for zero-confabulation recall (`int8` cold gave ~0.3â€“0.5% first-token prob shift and near-perfect recall because *every* cold token's exact (quantized) K vector participates in attention).
- **L2 + moment residuals** achieves **flat ~13.5 GB VRAM at 256k context** and can pair with non-spec (~43â€“45 t/s) — and if paired with DFlash (#3 async readback) target verification attention is tiny, though sparse L2 introduces real tail miss/confabulation risk for unfetched exact strings under a weak host query proxy.
- To make bounded-VRAM L2 trustworthy for exact retrieval, selection must be **query-aware (using real Q vectors, not hot-K means)** and/or use **outlier/radius-aware bounds (`qÂ·mu + c*||q||*r` or coordinate min/max block envelopes like Quest)** so sharp needle keys aren't diluted — while keeping `log(n_b)` moment residuals for diffuse mass. That is the clear technical next step if pursuing bounded VRAM further.

## 4. Follow-up: L2 v2 + DFlash-2 compatibility speed (`test_l2_dflash.py`)

Tested L2 v2 (`2048` L2 slots with `0` or `128` residual rows, `f16` staging) with Portside's DFlash flags on `long_q1` (~26k tokens), `follow`, and `short`:

| Mode | long_q1 decode | follow decode | short decode | long_q1 prefill t/s | Exact code present on long runs |
|---|---|---|---|---|---|
| L2 2048 + res 0 + DFlash | 19.1 t/s | 11.3 t/s | 105.4 t/s | 1,078 t/s | yes |
| L2 2048 + res 128 + DFlash | 20.6 t/s | 11.8 t/s | 119.4 t/s | 1,014 t/s | yes |

Compare with 2A full staging + #3 async readback + DFlash (`167–186 t/s` on long Q1, `~277 t/s` on follow-up). Cause of L2+DFlash slowdown (implementation-specific, not fundamental): `rewind_staging_tracking()` (called on every `seq_rm` speculative rollback) called `reset_l2_tracking()`, which wiped `l2_initialized`, reset `l2_gpu_slot_block` (forcing all ~2,048 L2 rows/layer to be re-decoded and re-uploaded to GPU on every draft rollback), and cleared `block_mean_k`/`block_mean_v` caches (`cached_mean_blocks = 0`, forcing re-decode and re-averaging of all ~24k cold records per layer on CPU on every rollback). Keeping `block_mean` caches for surviving cold blocks and preserving `l2_gpu_slot_block` on tail rollback (only invalidating blocks beyond `keep`) is the clear fix.

All test servers stopped cleanly and GPU memory returned to ~14.9 GB free.

## 5. Item 1 fix: preserving L2 caches on tail rollback (`rewind_staging_tracking`)

Fixed `rewind_staging_tracking` so on `seq_rm(p0, -1)` it no longer calls `reset_l2_tracking()`. It now:
- Keeps `l2_initialized = true` and preserves all `block_mean_k`/`block_mean_v` caches for surviving cold blocks (immutable cold records -> cached means stay exact).
- Clears only L2 and residual slots whose assigned cold block is entirely past the surviving `cold_n`; leaves surviving `l2_gpu_slot_block` and `res_gpu_block` upload markers intact so resident blocks on GPU are NOT re-uploaded.
- Clears only hot-slot flags for positions `>= keep_pos`, leaving surviving hot GPU slots valid.
- Sets `l2_step_counter = 0` so next step runs a cheap refresh with preserved state rather than a full rebuild.

Result with DFlash (`test_l2_dflash.py` rerun):
- L2 2048 (`res=0`): long_q1 decode jumped **19.1 -> 120.5 tok/s**, long prefill **1,078 -> 1,419 tok/s**, follow-up decode **11.3 -> 102.9 tok/s** (follow wall 11.81s -> 1.93s), short **116.2 tok/s**.
- L2 2048 + 128 residuals: long_q1 decode **20.6 -> 109.6 tok/s**, follow-up **11.8 -> 92.6 tok/s**, short **158.4 tok/s**.
- Exact code `FALCON-8041` recalled on all long runs. Still below 2A full-staging DFlash (`167–186` long, `~277` follow) due to L2 host block-selection work on refresh steps, but now comfortably within Portside's real-world turn band (~116 median).
