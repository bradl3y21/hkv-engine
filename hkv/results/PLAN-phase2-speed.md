# Plan for Test #2: speed phases 2A and 2B (each measured for quality + speed)

## Why current Phase 1 is slow

Current staging layout is packed `[sinks][cold][hot]` with compact indices `0..n_total-1`.
Every time one token spills from hot ring to cold, `cold_n` grows by 1 and hot rows shift left by 1.
Result: almost every row in staging changes position each step -> host re-gathers all K/V and re-uploads
all `n_prev` rows over PCIe on every prefill ubatch and every decode token (`O(T^2 / ubatch)` on prefill,
`O(T)` per decode token).

## Phase 2A: position-indexed staging + incremental cold sync (zero math change)

Keep full cold tokens in GPU staging (same VRAM as stock `q4_0` KV when `--hkv-stage-dtype cache -ctk q4_0`),
but store each token at **staging row = its logical position** (`row = pos`).

Invariant:
- Rows `[0, sink_n)` hold sink tokens (written once, never move).
- Rows `[sink, cold_end)` hold **dequantized cold records** (cold record `r` corresponds to logical position
  `sink + r`; cold records are immutable and write-once). Once uploaded to row `pos = sink + r`, a cold row
  **never needs re-uploading**.
- Rows in the hot ring already on GPU hold the exact `cpy_k`/`cpy_v` values written by the graph during their
  ubatch at row `pos` — they **never move** either (because cold spill no longer compacts hot rows).

Changes needed:
1. `self_k_idxs[i]` / `self_v_idxs[i]` = `ubatch->pos[i]` (row = logical position for single sequence starting at 0).
2. `prepare_tiered_inputs`:
   - Track per-layer `synced_cold_n` (`uint32_t`) and `sinks_synced` (`bool`).
   - If `needs_full_resync` (initial load, `clear`, `state_read`, or after `truncate`/`seq_rm`): upload all current
     sinks + cold rows to their fixed position rows once, then set flags clean.
   - Otherwise: decode only the newly appended cold records `r` in `[synced_cold_n, cold_n_new)` from `cold_ram_`
     (`llama_tiered_cache` helper to decode a record range to float), pack to staging dtype, and upload to
     staging rows `[sink + sync_from, sink + cold_n_new)` — a single contiguous slice of size `delta_cold` rows
     (typically `0` or `1` rows on decode, `<= ubatch_tokens` rows per prefill ubatch).
   - Hot rows require no host upload because graph `cpy_k` writes them directly at row `pos`.
   - Mask: row `j` position is simply `j` for `j < n_total` and invalid (`-inf` mask) for `j >= n_kv_cur` where
     `n_total = prev_total + n_tokens`.
3. Keep `post_ubatch_append` readback: on decode it only reads back `n_tokens` (=1) rows per layer from GPU to
   feed `llama_tiered_cache` (host mirror + state save + spill), so host RAM/disk tiers stay populated and tested.
4. Cache an open `FILE*` handle for cold append in `llama_tiered_cache` (or avoid `fopen`/`fclose` per token)
   to eliminate per-step file open/close syscalls across 13 layers. Flush on close / state / truncate.

Expected result of 2A:
- GPU compute (flash-attn) runs over `n_kv` tokens on device every step at **stock-like decode speed**.
- Host->GPU staging traffic drops from `O(T)` per token to `O(1)` (0–1 cold rows per step).
- Quality must match Phase 1 (`int8` cold records identical, `fp16` cold identical) — verify on 28k/124k needles
  that greedy outputs and probabilities match the Phase 1 tiered run.
- Cold `.kv` files on disk and host tiered state still exist and work (state save/restore still tested).

## Phase 2B: bounded GPU working set + cold RAM fetch (true O(1) GPU KV footprint, tests quality tradeoff)

Once 2A is verified fast and faithful, test bounded GPU memory where cold tokens are NOT all resident in GPU staging:

- GPU staging capacity = `sink + hot_window + gpu_working_rows` (small, e.g. `gpu_working_rows = 1024` or `2048`).
- Layout in staging uses fixed-size slots:
  - Sinks in slots `[0, sink)`
  - Hot ring in dedicated slots (or ring-mapped by position modulo hot_window + offset)
  - `L2` working-set slots holding selected cold blocks (plus optional moment residual summary tokens).
- Selection per step uses fresh query-to-block-summary scores computed on current Q (from graph or CPU mirror of Q/K)
  — mindful of the Compression Square warning (weight-quantized Espresso + attention-scored dropping) and HKV's
  zero-drop residual finding.
- Two arms measured side-by-side against the 2A full-cold-on-GPU reference:
  - Arm A: block fetch + non-selected cold dropped from attention (simplest; measure how much recall drops on Espresso NVFP4 weights).
  - Arm B: block fetch + zero-drop moment residuals for unfetched cold blocks (HKV/MomentKV approach; measure whether residuals recover the gap).
- Metrics for both arms: tok/s decode, prefill tok/s, VRAM of staging buffer, exact needle recall and `p_expected`/JS vs 2A reference.

## Sequencing with Test #3

Run #1 (long-context Phase 1 quality at 64k/124k/150k) -> document.
Implement and run #2A -> document -> implement and run #2B (if 2A solid) -> document.
Then run #3 (repeated compaction vs tiered recall benchmark) -> document.
