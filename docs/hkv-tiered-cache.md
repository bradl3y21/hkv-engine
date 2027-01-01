# HorizonKV tiered cache — fork integration

## What this is

`src/llama-tiered-cache.{h,cpp}` is a C++ port of `horizonkv/torch_gqa.py`
(the Python torch GQA backend for dense models, e.g. Muse-Glimmer-1.5-30B:
52 layers, 32 query heads / 2 KV heads, head_dim 128, no experts). It is a
pure cache primitive:

- **attention sinks** — the first `sink` positions, pinned in RAM, never evicted
- **hot ring** — a fixed-size ring buffer resident in RAM (O(1) footprint)
- **cold archive** — evicted tokens stored on disk as per-head int8 records
  with per-head fp16 (min, scale) pairs, appended in position order
  (positions are implicit: cold tokens occupy `[sink, next_pos - hot_n)`)

The caller drives it with precomputed float K/V rows. It does not do
projections, RoPE, or attention. `tests/test-tiered-cache.cpp` covers
sinks/hot/cold, quantize round-trip, and the Glimmer dimensions.

## Why this is the first step, not the whole integration

The fork's KV cache (`llama_kv_cache`) is graph-op based: a single
contiguous K/V tensor on a backend buffer, written by `ggml_set_rows` and
read by flash-attn / `ggml_flash_attn_ext`. A tiered cache cannot be
dropped in as a `llama_memory_i` without changing how attention reads K/V:

1. **Staging on spill.** When a hot-ring slot is evicted, the graph must
   copy the evicted K/V rows out of the GPU tensor to host memory before
   quantizing them into the int8 archive. The current `llama_kv_cache`
   never reads its own tensor back.
2. **Reassembly for attention.** Decode attention needs the full K/V in
   position order (sinks + dequantized cold + hot). That requires either
   a per-layer staging tensor rebuilt each step (cold dequantized on
   host, copied back to GPU) or a new attention op that reads three
   sources. Rebuilding a full staging tensor each step costs O(T)
   traffic per layer per token — acceptable for correctness, not for
   performance.
3. **Cell bookkeeping.** `llama_kv_cells` tracks positions per cell;
   tiered eviction would need a mapping from logical position to
   tier (sink / cold record index / hot ring slot), replacing the
   contiguous cell index assumption used by `find_slot` and the
   `input_k_idxs` / `input_v_idxs` builders.
4. **State save/restore.** `state_write`/`state_read` would need to
   serialize the hot ring, sink state, and cold archive (or reference
   the on-disk archive files) instead of the contiguous tensor dump.

## Integration path (next steps)

1. Add a `llama_memory_params` flag (`use_tiered_cache`) and a
   `--hkv-tiered` CLI option; select a new `llama_memory_tiered` in
   `llama_model::create_memory_attn` for dense GQA models only.
2. Implement `llama_memory_tiered` as a wrapper around
   `llama_tiered_cache` per layer, with a staging ggml tensor per layer
   for attention reads.
3. On ubatch apply: write new K/V rows into the staging tensor, then
   spill evicted ring rows to the archive (host-side readback).
4. On decode: rebuild the staging tensor from sinks + dequantized cold
   + hot ring before the attention op.
5. Extend `state_write`/`state_read` to persist ring/sink state and
   reference the cold archive files.

Until steps 1–5 are done, the C++ core above is the tested,
behavior-identical port of the Python backend and the reference for the
graph integration.
