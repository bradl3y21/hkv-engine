# Degradation results #1: Glimmer 1.5 Espresso on RTX 5080

Date: 2027-01-01
Model: `Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf` (NVFP4 weights, 52 layers: 13 full-attention non-SWA, 39 SWA window 2048).
Hardware: Windows, RTX 5080 16 GB, CUDA 13.5, FlashAttention on.
Server context: `-c 32768 -b 512 -ub 512 --parallel 1`.
Tiered settings: `--hkv-hot-window 512 --hkv-sink 4 --hkv-stage-dtype f16`.
Cold archive layers: only the 13 non-SWA layers.

## Test design

Four server configurations run sequentially on port 8095 (each server stopped and VRAM freed between modes):

- `stock_f16`: stock KV cache, `-ctk f16 -ctv f16` (clean reference).
- `stock_q4`: stock KV cache, `-ctk q4_0 -ctv q4_0` (user's daily-driver KV quantization).
- `hkv_fp16`: `--hkv-tiered --hkv-cold-dtype fp16 --hkv-stage-dtype f16 -ctk f16 -ctv f16` (tiered pipeline, fp16 cold records = pipeline control).
- `hkv_int8`: `--hkv-tiered --hkv-cold-dtype int8 --hkv-stage-dtype f16 -ctk f16 -ctv f16` (tiered pipeline, int8 cold records).

Each prompt was ~8,000 or ~28,000 tokens of generated logistics records with 4 planted facts:
- `amber` (`FALCON-8041`, code word) at 3% depth -> in cold storage for both sizes.
- `violet` (`Captain Valerius`, name) at 35% depth -> in cold storage.
- `delta` (`94.7 megahertz`, number) at 65% depth -> in cold storage.
- `reactor` (`BLUEBELL`, phrase) at 99% depth -> intended hot-ring control.

Prompts were passed as exact token-ID arrays ending with Glimmer's `<|start|>assistant to=user<|message|>` header so the model answers directly. Each request used `n_predict = 48`, `temperature = 0.0`, `n_probs = 50`. Query 1 of each length ran with `cache_prompt: false` (fresh prefill); queries 2–4 ran with `cache_prompt: true` (prefix reuse + tail truncation via `seq_rm`).

Metrics:
- `hit`: whether expected substring appeared in greedy 48-token output.
- `p_exp`: probability mass on expected first token(s) at position 0 from top-50 logprobs.
- `JS`: Jensen-Shannon divergence between top-50 next-token distributions and `stock_f16` (nats).

## Results summary

| Context | Fact (tier) | Mode | Exact code hit | `p_exp` | `JS` vs stock_f16 |
|---|---|---|---|---|---|
| 8k | amber (cold) | stock_f16 | yes | 0.8160 | 0.0 |
| 8k | amber (cold) | stock_q4 | yes | 0.8232 | 0.000386 |
| 8k | amber (cold) | hkv_fp16 | yes | 0.8160 | 0.0 |
| 8k | amber (cold) | hkv_int8 | yes | 0.8251 | 0.000088 |
| 8k | violet (cold) | stock_f16 | yes | 0.8181 | 0.0 |
| 8k | violet (cold) | stock_q4 | yes | 0.8299 | 0.000686 |
| 8k | violet (cold) | hkv_fp16 | yes | 0.8181 | 0.0 |
| 8k | violet (cold) | hkv_int8 | yes | 0.8206 | 0.000106 |
| 8k | delta (cold) | stock_f16 | yes | 0.7474 | 0.0 |
| 8k | delta (cold) | stock_q4 | yes | 0.7270 | 0.001764 |
| 8k | delta (cold) | hkv_fp16 | yes | 0.7474 | 0.0 |
| 8k | delta (cold) | hkv_int8 | yes | 0.7437 | 0.000026 |
| 28k | amber (cold) | stock_f16 | yes | 0.8427 | 0.0 |
| 28k | amber (cold) | stock_q4 | yes | 0.7440 | 0.008625 |
| 28k | amber (cold) | hkv_fp16 | yes | 0.8427 | 0.0 |
| 28k | amber (cold) | hkv_int8 | yes | 0.8396 | 0.000157 |
| 28k | violet (cold) | stock_f16 | yes | 0.8243 | 0.0 |
| 28k | violet (cold) | stock_q4 | yes | 0.8492 | 0.001042 |
| 28k | violet (cold) | hkv_fp16 | yes | 0.8243 | 0.0 |
| 28k | violet (cold) | hkv_int8 | yes | 0.8208 | 0.000107 |
| 28k | delta (cold) | stock_f16 | yes | 0.8165 | 0.0 |
| 28k | delta (cold) | stock_q4 | yes | 0.7257 | 0.006875 |
| 28k | delta (cold) | hkv_fp16 | yes | 0.8165 | 0.0 |
| 28k | delta (cold) | hkv_int8 | yes | 0.8116 | 0.000187 |
| 28k | reactor (hot) | stock_f16 | yes | 0.8217 | 0.0 |
| 28k | reactor (hot) | hkv_fp16 | yes | 0.8217 | 0.0 |
| 28k | reactor (hot) | hkv_int8 | yes | 0.8214 | 0.000092 |

### Note on `reactor` at 8k

At 8k context all four modes (including `stock_f16`) produced the same hallucinated phrase `OVERRIDE-9-DELTA` because the script's hard slice to 8,000 tokens trimmed the 0.99-fraction fact off the end of the document. `hkv_fp16` still matched `stock_f16` with JS = 0.0 and identical greedy text (even matching stock's hallucination). At 28k the fact survived inside the document and all four modes recalled `BLUEBELL`.

## Key findings

1. **Pipeline is numerically faithful (`fp16` control passes).** On every recalled fact at 8k and 28k, `hkv_fp16` matched `stock_f16` to 4 decimal places in `p_exp`, with `JS = 0.0` and **character-for-character identical 48-token greedy completions**. Positions, causal masks, staging layout, cold archive write/readback, and tail truncation on prefix reuse introduce no measurable output shift.
2. **int8 cold quantization causes negligible loss on Glimmer 1.5 at 8k and 28k.** All cold needles were recalled with exact code words/numbers. `p_exp` for `int8` stayed within ~0.3–0.5 percentage points of `stock_f16` (0.8396 vs 0.8427 at 28k amber; 0.8116 vs 0.8165 at 28k delta).
3. **Tiered int8 is substantially closer to exact fp16 KV than stock `q4_0` KV is.** At 28k, `stock_q4` dropped `p_exp` by ~9–10 percentage points on amber (`0.7440` vs `0.8427`) and delta (`0.7257` vs `0.8165`), with JS 0.0086 and 0.0069. `hkv_int8` had JS `0.00016`–`0.00019` (roughly 10x–60x smaller divergence from fp16 than stock q4_0), while keeping exact per-token cold compression plus disk persistence.
4. **Hot ring behaves as expected.** At 28k the hot-ring needle matched stock closely (`p_exp` 0.8214 vs 0.8217, JS 0.000092).
5. **Speed cost is large (expected in Phase 1).** Fresh 28k prefill was ~13.4s stock vs ~104–116s tiered; tiered decode of 48 tokens at 28k cold context plus partial prefix work took ~45–49s per follow-up query (~0.5s/token decode due to O(context) staging rebuild every step).

Raw data: `scratch/degradation_results.json`, summary `scratch/degradation_summary.txt`.

## Follow-up #2: live state save/restore and confusable-code stress (28k)

Script: `stress_and_state.py`, raw data `scratch/stress_and_state_results.json`.

### Live slot save/restore (`hkv_int8`)

Server launched with `--slot-save-path hkv-engine\scratch\slot-save`.

1. Fed ~8,045-token prompt (needle `FALCON-8041` at 3% -> in cold archive, thousands of tokens spilled past 512-token hot ring) and generated greedy output. Baseline output: `"FALCON-8041"`.
2. Saved slot 0 via `POST /slots/0?action=save`: `n_saved = 8045`, `n_written = 438,105,012` bytes, wall `0.22s` (serializes SWA stock cache plus our `state_write` for 13 tiered layers: counters, sinks, hot ring, cold archive records).
3. Erased slot 0 and ran an unrelated 5k-token prompt to overwrite GPU KV and rewrite cold `.kv` files on disk.
4. Restored slot 0 via `POST /slots/0?action=restore`: `n_restored = 8045`, `n_read = 438,105,012` bytes (exact byte count).
5. Re-ran the original question with `cache_prompt: true` (reusing restored KV rather than recomputing): output `"FALCON-8041"` — **identical to pre-save greedy output**.

This closes all four remaining items from Glimmer's Dec 31 list with live model evidence on Espresso:
`llama_memory_tiered` wrapper + staging tensor, host-side K/V readback on spill, state save/restore, and graph integration.

### Confusable near-identical codes at 28k context

8 codes sharing prefix `KX-48..` differing in final 1-2 digits (`KX-4821`, `KX-4827`, `KX-4812`, `KX-4871`, `KX-4129`, `KX-4219`, `KX-4811`, `KX-4817`) placed at 4%, 12%, ..., 60% of a 28,000-token document (all in cold storage). Exact token-ID splicing used so no fact was trimmed.

| Bay | Expected code | stock_f16 first line | hkv_fp16 first line | hkv_int8 first line | stock_q4 first line |
|---|---|---|---|---|---|
| alpha | KX-4821 | KX-4821 | KX-4821 | KX-4821 | KX-4821 |
| bravo | KX-4827 | KX-4827 | KX-4827 | KX-4827 | KX-4827 |
| charlie | KX-4812 | KX-4812 | KX-4812 | KX-4812 | KX-4812 |
| delta | KX-4871 | KX-4871 | KX-4871 | KX-4871 | KX-4871 |
| echo | KX-4129 | KX-4129 | KX-4129 | KX-4129 | KX-4129 |
| foxtrot | KX-4219 | KX-4219 | KX-4219 | KX-4219 | KX-4219 |
| golf | KX-4811 | KX-4811 | KX-4811 | KX-4811 | KX-4811 |
| hotel | KX-4817 | KX-4817 | KX-4817 | KX-4817 | KX-4817 |

- All four configurations recalled **8/8 exact codes** on the first output line.
- `hkv_fp16` matched `stock_f16` next-token probabilities to 4 decimals on all 8 items.
- `hkv_int8` `p_kx` (probability mass on the `KX` prefix token) stayed within ~0.3-1.2 percentage points of `stock_f16` (range `-1.2%` to `+1.2%`). Slight phrasing changes occurred in later explanatory sentences, never in the recalled code itself.
- Conclusion so far: per-head `int8` cold records preserve Glimmer 1.5's exact retrieval well on clean tasks up to ~28k context, with minor open-ended phrasing drift but no observed fact-recall errors. This is consistent with upstream HorizonKV's RULER GQA finding that `int8` cold is near-lossless on pure-RoPE GQA models.
