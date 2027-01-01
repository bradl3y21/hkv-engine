# Test #1 results: long context (64k, 124k, 150k tokens) on Glimmer 1.5 Espresso

Date: 2027-01-01
Hardware: RTX 5080 16 GB, Windows, CUDA 13.5, FA on.
Model: Muse Glimmer 1.5 CoffeyRoast NVFP4 Espresso (13 full-attention layers, 39 SWA layers window 2048).
Server: `-c 163840 -b 1024 -ub 1024 --parallel 1 --flash-attn on`, stock `q4_0` KV vs tiered with `q4_0` staging (`--hkv-stage-dtype cache -ctk q4_0 -ctv q4_0`, hot window 512, sink 4).

Note on `p_expected` at 150k `stock_q4`: the quick follow-up script summed token-string substrings for `amber`/`reactor` (`p_expected` printed 0.0 due to `'F'` subword split). The `JS` numbers below use full top-50 token-ID distributions and are consistent across modes; all `hit` booleans are exact substring checks on the greedy output.

## Recall results (exact substring in 16-token greedy output)

| Context length | Needles in cold (`amber` 2%, `violet` 25%, `delta` 60%) | Hot control (`reactor`, 250 tok from end) | All exact recalls |
|---|---|---|---|
| 64,000 tokens | `FALCON-8041` / `Valerius` / `94.7` right in stock_q4, hkv_fp16, hkv_int8 | `BLUEBELL` right in all three | **12 / 12 (100%)** |
| 124,000 tokens | All three cold codes right in all three modes | `BLUEBELL` right in all three | **12 / 12 (100%)** |
| 150,000 tokens (past 131k!) | All three cold codes right in both tiered modes AND stock_q4 | `BLUEBELL` right in both tiered modes and stock_q4 | **16 / 16 (100%)** |

Cold archives written on disk at end of last (150k) run:
- `hkv_fp16` (cold_dtype fp16): 13 `.kv` files, **1,991,315,456 bytes** (~1.85 GiB).
- `hkv_int8` (cold_dtype int8): 13 `.kv` files, **1,026,772,032 bytes** (~0.96 GiB).

## Distribution similarity (Jensen-Shannon divergence, lower = closer; 0 = identical)

| L | Needle | `hkv_fp16` JS vs `stock_q4` | `hkv_int8` JS vs `stock_q4` | `hkv_int8` JS vs `hkv_fp16` (pure cold-format diff) |
|---|---|---|---|---|
| 64k | amber | 0.000730 | 0.001217 | 0.000484 |
| 64k | violet | 0.000716 | 0.001130 | 0.000734 |
| 64k | delta | 0.002639 | 0.001518 | 0.001565 |
| 64k | reactor | 0.006220 | 0.013837 | 0.005069 |
| 124k | amber | 0.009306 | 0.000992 | 0.011401 |
| 124k | violet | 0.000567 | 0.003767 | 0.005622 |
| 124k | delta | 0.001397 | 0.002631 | 0.001615 |
| 124k | reactor | 0.003046 | 0.018472 | 0.007644 |
| 150k | amber | 0.001695 | 0.001132 | 0.001444 |
| 150k | violet | 0.000166 | 0.001641 | 0.001471 |
| 150k | delta | 0.000905 | 0.026186 | 0.031898 |
| 150k | reactor | 0.004870 | 0.017647 | 0.032890 |

### Interpretation

1. **No recall failures at all up to 150k context** in these tests — both stock `q4_0` and tiered `int8`/`fp16` cold retained exact codes/names/numbers.
2. **Why `q4_0` staging adds baseline noise:** stock `q4_0` KV uses Hadamard rotation (`n_rot_k=128`) while tiered staging in `q4_0` mode writes unrotated K/V via `set_rows`, and physical cell order in stock ring buffers differs from our chronological staging rows (changes FA floating-point reduction order). Even `hkv_fp16` vs `stock_q4` showed JS ~0.001–0.009 on some items because of staging numerics rather than cold compression. The cleanest controlled comparisons remain our f16-staging tests at 28k (`docs/RESULTS-degradation-1.md`), where `fp16` cold had JS = 0.0 vs stock.
3. **At 150k, int8 cold can shift phrasing choice without losing facts:** on `delta` (numeric) at 150k, `hkv_int8` chose opener `The` ("The backup frequency ... is 94.7 megahertz") instead of `"94.7 megahertz"` while `fp16` cold and stock started with `"94.7"` — hence lower `p_exp` on `"94"` (0.448 vs 0.685) and higher JS (~0.032), despite **identical correct fact recall**.
4. **Capacity vs. speed reality check on this model:** stock `q4_0` KV for the 13 full-attention layers at 150k is only ~0.6 GB VRAM (the other 39 layers are 2048-window SWA). So stock `q4_0` did not OOM on a 16 GB card at 150k context. The user's observed bottleneck on Glimmer (attention slowing as context fills, and prefill cost) is the more pressing constraint than raw KV OOM at `q4_0` on only 13 layers.

## Speed at 150k on Phase 1 (full O(T) rebuild per token) — motivates Phase 2A

- Fresh 150k prefill + 16 tokens:
  - `hkv_fp16`: **750.3 s** (~12.5 min)
  - `hkv_int8`: **603.6 s** (~10 min)
  - `stock_q4` (follow-up reference run): **~76 s** fresh prefill
- Follow-up decode (`n_predict=16` tokens, tiny suffix):
  - Tiered `hkv_int8` decode rate: **~0.225 tok/s** (~4.4 s/token, 16 tokens ~70s decode alone).
  - Tiered `hkv_fp16` decode rate: **~0.166 tok/s** (~6 s/token).
  - `stock_q4` follow-up query wall (incl. tiny suffix + 16 tokens): **~0.5 s**.

Raw data: `scratch/longctx_results.json`, log `scratch/longctx_bench.log`.
