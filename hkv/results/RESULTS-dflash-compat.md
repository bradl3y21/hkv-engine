# Test #2 continuation: HKV 2A + DFlash-2 speculative decoding compatibility

Date: 2027-01-01
Script: `test_dflash_compat.py`, raw results `scratch/dflash_compat_results.json`.

## Setup

Both runs used Portside's exact `tuned_args` for `muse-espresso` (except `-c 32768` for quick prompt load and `--port 8095`) and exact `tuned_env` flags:

- Target: Espresso NVFP4 `-ngl 99`, mmproj `Q4_K_M` with `--no-mmproj-offload`.
- Drafter: CoffeyRoast `Lean` NVFP4 drafter, `--spec-type draft-dflash2`, `--spec-draft-n-max 15`, `--spec-draft-p-min 0`, `--spec-draft-sampling probabilistic`, `--spec-draft-n-ubatch 256`, `-ngld 99`.
- KV: `-ctk q4_0 -ctv q4_0` global, `--cache-type-k-swa f16 --cache-type-v-swa f16` SWA, `-ctkd f16 -ctvd f16` draft.
- Other: `--backend-sampling`, `--load-mode none`, `-b 512 -ub 256`, `-np 1 -t 20 -tb 20`, `--flash-attn on --fit off --jinja --no-warmup`.
- Env: `LLAMA_DFLASH_SWA_BOUND=1`, `LLAMA_DFLASH_SWA_SKIP_PREFILL=1`, `LLAMA_DFLASH_DEFER_INJECT=1`, `LLAMA_DFLASH2_PROB_TEMP_SCALE=0.85`, `LLAMA_DFLASH2_PROB_TOP_P=0.95`.

Prior code change required: in `common/speculative.cpp` draft `common_params` derived from target set `result.hkv_tiered = false` so the draft model uses stock KV cache (`--hkv-tiered` applies only to the target). Also note `temperature = 0.2` used (matching Portside's probabilistic sampling).

Two configurations compared on the same machine state back-to-back:
1. `dflash_stock`: above flags, stock target memory (no `--hkv-tiered`).
2. `dflash_tiered`: above flags + `--hkv-tiered --hkv-cold-dtype int8 --hkv-stage-dtype cache` on target only.

## Results

| Prompt | Metric | DFlash stock (target) | DFlash + tiered 2A int8 (target) |
|---|---|---|---|
| Load to healthy | wall | 11.7s | 5.6s |
| ~26k-token prompt Q1 (needle buried) | Prefill | **2,251 tok/s** (11.6s) | **1,767 tok/s** (14.8s) |
| | Decode (200 tok) | **182.8 tok/s** (acc 0.36, mean len 6.19) | **74.0 tok/s** (acc 0.32, mean len 5.53) |
| | Exact needle `FALCON-8041` present | yes | **yes** |
| Long follow-up (reuse, 120 tok) | Decode | **225.4 tok/s** (wall 0.7s, acc 0.38) | **108.1 tok/s** (wall 1.8s, acc 0.43) |
| | Exact code present | yes | **yes** |
| Short general prompt (256 tok) | Decode | **126.2 tok/s** (acc 0.16) | **146.2 tok/s** (acc 0.20) |

## Takeaways

- **Compatibility confirmed:** tiered target memory and DFlash-2 drafting run together without crashes on target `seq_rm` rollback (`seq_cp` not exercised because `--parallel 1`), speculative KV verification, and deferred injection flags. Draft acceptance stays in the same ballpark as stock.
- **Speed versus alternatives:**
  - Non-speculative tiered 2A decode was ~36â€“45 tok/s.
  - With DFlash-2 enabled, tiered 2A decode jumped to **74â€“146 tok/s** (2â€“3x faster), and prefill is **~1,770 tok/s** (within ~21% of same-flags DFlash stock prefill).
  - Remaining decode gap vs same-flags DFlash stock (74â€“108 vs 183â€“225 tok/s on long prompts): our `post_ubatch_append` calls `lctx->synchronize()` + host K/V readback on **every target verification ubatch** (serializing the GPU pipeline per verification step), plus hot-row rewind work on draft rejections (`seq_rm`). Removing the forced per-step synchronize from the critical path (or deferring readback) is the next lever if we optimize DFlash further.
- No WDDM shared-memory spill observed (decode stayed in the ~74â€“225 tok/s band; spill collapses to ~20â€“37 tok/s per Portside notes). GPU freed cleanly after all runs.

---

## Test #3 results: removing per-step GPU sync on the DFlash path

Goal: close the DFlash decode gap between tiered target and stock DFlash target. Three surgical changes, all with **zero change to memory math**:

1. **Pipelined async D2H readback (replaces `lctx->synchronize()` per ubatch):**
   - 4-slot ring of reusable host readback buffers with persistent CUDA `ggml_backend_event_t` handles.
   - `post_ubatch` only enqueues `ggml_backend_tensor_get_async` into the slot and records events on backend streams (non-blocking).
   - `prepare_tiered_inputs` drains and appends older completed slots to `llama_tiered_cache` (leaves at most 1 newest slot in flight), so host cache stays current without stalling the current ubatch. Metadata edits (`seq_rm`, `clear`, `state_write`, `state_read`) synchronize pending slots safely.
   - `n_prev_cur` and `n_kv` for masks computed from `ubatch.pos` rather than lagging host `cache->size()`.
2. **No full cold `.kv` rewrite on tail rollback (`truncate`):** speculative `seq_rm` calls `truncate`, which previously rewrote the entire `cold_ram_` mirror to SSD even when `cold_n` did not change (hundreds of MB per rejected-draft step at 26k context). Now `.kv` on disk is untouched unless `cold_n` actually changes, plus scratch vectors reused instead of per-record allocations.
3. **Filter rejected draft rows during rollback drain (`filter_drain_before_rm`):** on tail `seq_rm(p0, -1)` we synchronize pending readback events and append only positions `< keep_pos` to host cache, discarding rejected draft rows before they enter `llama_tiered_cache` — making subsequent `truncate(keep)` an instant no-op and avoiding appending-then-truncating.

### Measured results (same script `test_dflash_compat.py`, same Portside flags + env, port 8095)

Probabilistic drafting uses `temperature = 0.2`, so stock acceptance varies a bit per run; shown below are two consecutive runs after #3 alongside the pre-#3 baseline from the first #2 DFlash run.

| Prompt | Pre-#3 tiered DFlash | Stock DFlash (run A / run B) | Tiered + #3 DFlash (run A / run B) |
|---|---|---|---|
| Long 26k prompt Q1 (200 tok) | 74.0 t/s | 168.6 / 235.3 t/s | **167.3 / 186.3 t/s** |
| Long follow-up reuse (120 tok) | 108.1 t/s | 286.0 / 285.8 t/s | **278.7 / 276.6 t/s** |
| Short general prompt (256 tok) | 146.2 t/s | 124.0 / 156.3 t/s | **154.2 / 163.6 t/s** |
| Long Q1 prefill throughput | 1,767 t/s | 2,253 / 2,253 t/s | **1,774 / 1,775 t/s** |
| Exact code `FALCON-8041` present | yes | yes / yes | **yes / yes** |

### Takeaway

- Tiered DFlash decode rose from **74–108 t/s to ~167–186 t/s on long Q1 and ~277–279 t/s on follow-up reuse** (roughly **2.2x–2.6x faster decode**). On follow-up and short prompts tiered is at **~97–105% of same-run stock DFlash decode**; long Q1 sits around ~75–99% depending on stochastic draft acceptance.
- For context, Portside's daily `server-8094.log` baseline across 54 real turns had **median 116 t/s** (range 82–290 t/s) — tiered + DFlash now sits **at or above that median band** on these tests.
- Prefill remains ~1,770 t/s (~79% of same-flags DFlash stock prefill of ~2,250 t/s). Remaining differences on long-prompt steps come from host cache maintenance (cold delta dequant/upload on spill) and rollback readback event synchronization.

All test servers stopped cleanly and VRAM returned to ~14.9 GB free after each run.
