# Test #3 results: repeated compaction vs tiered cold recall vs full stock context

Date: 2027-01-01
Scripts: `test_compaction.py` (round 1), `test_compaction_hard.py` (round 2).
Raw data: `scratch/compaction_results.json`, `scratch/compaction_hard_results.json`.

All three arms per round ran greedily (`temperature = 0`) on non-speculative servers with matched target KV settings (`-ctk q4_0 -ctv q4_0`, SWA f16, `-t 20 -tb 20`, `-c 131072`). The tiered arm used `--hkv-tiered --hkv-cold-dtype int8 --hkv-stage-dtype cache --hkv-hot-window 512 --hkv-sink 4` (2A incremental position-indexed staging).

## Round 1: low fact density, preservation-checklist summary prompt

Setup: 4 segments totaling **81,197 tokens** of synthetic coding trace logs with **16 exact verbatim facts** (API key, filename, error code, shard key, tag, flag, port, nonce, hash, lane name, timeout, probe ID, locker pin, env var, cert fingerprint, ticket) + 4 decisions. Compaction prompt explicitly instructed the model to preserve each of those fact categories and keep summary under 450 words; history after each segment became only the running summary.

Results:
- `full_stock` (uncompacted full context on stock KV): **16/16 (100%) verbatim, 4/4 gist**.
- `compacted` (4 rounds of iterative summary on stock KV): **16/16 (100%) verbatim, 4/4 gist**. Final summary was **708 tokens** and literally contained all 16 expected strings verbatim in a bullet list (the prompt named our exact test categories and 20 facts fit easily in a 450-word budget).
- `tiered_full` (HKV int8 cold, no compaction): **16/16 (100%) verbatim, 4/4 gist**.

Cost & context observations from round 1:
- Tiered ingested each new segment once via prefix reuse: total **81,302** prompt tokens across 4 turns (wall **55.2s**). Later 20 questions on tiered reused prefix (`prompt_n` small per question).
- Compaction consumed **82,768 prompt tokens** during the 4 summarization passes **plus 1,883 generated summary tokens** (~70.3s wall just for the 4 compaction calls on non-spec stock), reducing live context from **81,197 to 732 tokens**.

Takeaway: when fact density is low (~20 facts in 81k tokens) and the compaction prompt explicitly lists all categories of identifiers to keep, compaction is just as accurate on those facts — and leaves a tiny active context. It is not a strawman loser by default.

## Round 2: high fact density, generic short-word-budget iterative compaction

Setup: 4 segments totaling **71,423 tokens** with **48 exact random-looking tokens** (`TKN-XXXX-####` etc. — no meaningful English hint) at 12 per segment + 4 decisions.

Compaction prompt (generic, realistic short-budget agent instruction, **no** list of fact categories):
> "Summarize the coding agent session so far for continuation. Be concise (strictly under 220 words). Focus on the current goal, main decisions, what was done, and next steps."

Each round compacted `previous summary + new raw segment` into a new summary (summary-of-summary iterative recompression, as agent harnesses do). Questions asked verbatim recall of each exact token plus gist questions.

### Results

| Arm | Verbatim exact recall (48 random tokens) | Gist decisions (semantic, 4 questions) | Live context tokens after session |
|---|---|---|---|
| `full_stock` (full 71.4k context, stock KV) | **48 / 48 (100.0%)** | **4 / 4 (100%)** (one answered `"3"` for `"three"`) | ~71,423 |
| `tiered_full` (HKV `int8` cold, full history, no compaction) | **47 / 48 (97.9%)** | **4 / 4 (100%)** (`"3"`) | **71,423** (in tiered RAM/cold disk; 1,314 extra prefill tokens for all 52 Qs via prefix reuse) |
| `compacted_iterative` (4 rounds of generic summary-of-summary) | **23 / 48 (47.9%)** | **3 / 4 (75%)** (answered `"not known"` for rollout) | **~1,206** |

### Per-segment-age verbatim recall on compacted vs tiered

| Segment (age in compactions) | `full_stock` | `tiered_full` (cold int8) | `compacted_iterative` |
|---|---|---|---|
| Seg 1 (compacted **4x** in compacted arm; deep cold in tiered) | 12/12 | **12/12 (100%)** | **0 / 12 (0%)** |
| Seg 2 (compacted **3x**; cold in tiered) | 12/12 | **12/12 (100%)** | 11 / 12 (91.7%) |
| Seg 3 (compacted **2x**; cold in tiered) | 12/12 | **12/12 (100%)** | 11 / 12 (91.7%) |
| Seg 4 (compacted **1x**; newest in tiered) | 12/12 | **11 / 12 (91.7%)** | **1 / 12 (8.3%)** |

### Failure mode details (important, honest read)

- **What compaction's misses looked like:** not polite "I don't know" refusals on codes — the model often **invented plausible wrong codes with confidence**, e.g. expected `TKN-NITR-1097` answered `ID-NITR-3401`; many wrong answers reused numbers (`1388`, `3612`, `1194`) or swapped prefixes (`REF-` instead of `COD-`) from other entries in its summary. This is the dangerous failure mode in real agent coding (wrong config values, wrong paths, wrong IDs passed off as exact).
- **Seg 4 anomaly on compacted arm:** the 4th compaction did NOT respect the <220-word instruction cleanly — it produced a long list (partly re-listing older items: "24 cases" from seg 2/3) and then **degenerated into copy-pasting raw `[log 4:...]` filler lines** until hitting the script's `n_predict = 1200` token cap mid-sentence (summary token count jumped `[233, 249, 402, 1200]`). That derailed the final summary into raw log echo and dropped seg 1/previous bullets from the surviving summary text — which explains why seg 4 (0x-prior compactions of its own text, 1 final pass) scored 1/12 while seg 2/3 scored 11/12. This is itself a real failure mode of generic short-prompt iterative summarization on noisy logs with a small local model, **not** a property of all compaction prompts (round 1 with a structured preservation prompt got 100%).
- **Tiered's single miss:** expected `CHK-PRIS-2443`, answered `CHK-NITR-2249` (a *real* different code elsewhere in the same document — a cross-entry association mixup under retrieval of 48 dense random codes). Segment 1–3 deep-cold facts in tiered were **36/36 (100%)** exact; the miss was on seg 4. So on this dense random-string benchmark `int8` cold showed a **small but non-zero ~2% retrieval-mixup error** vs 0% on `full_stock`.

## Cost of compaction vs tiered in round 2

- Compaction summarization work: **72,539 prompt tokens** re-processed across 4 rounds + **2,084 generated summary tokens**. Final active context ~1,206 tokens (each new turn after compaction prefills a tiny prompt and runs attention over ~1.2k tokens — very cheap ongoing turns on stock KV).
- Tiered keeps **71,423 tokens** of context in tiered cache (sinks + 512 hot ring exact, ~70k in int8 cold records on host RAM/disk and on position-indexed GPU staging in 2A). Follow-up questions only prefilled **~25 tokens each** (1,314 prompt tokens total for all 52 questions). Ongoing non-spec decode at ~71k context is slower than at 1.2k context (~40 t/s vs ~50+ t/s non-spec; DFlash boosts both) — the real trade-off: compaction buys tiny fast active context at the price of irreversible information compression (and summary-generation compute); tiered cold keeps exact-token recall available by spending attention/cache capacity on old tokens.

## Bottom line for the project

1. Neither extreme dominates everywhere — which supports the user's **"mix of solutions"** thesis:
   - At low fact density with a strong preservation-oriented summary prompt (round 1), **compaction is just as accurate and leaves a tiny fast context**.
   - Under repeated summary-of-summary at higher exact-identifier density with a generic budgeted prompt (round 2), compaction dropped to **47.9% exact tokens** and often **confabulated plausible wrong strings**, while HorizonKV `int8` cold retained **47/48 (97.9%)** with oldest cold facts at **36/36**.
2. HorizonKV's `int8` cold tier is best thought of as **an exact-identifier / verbatim-state safety net alongside compaction**, not a replacement for compacting bulky irrelevant tool noise: compact bulky logs/gist, keep (or avoid re-quantizing into summary text) the small set of exact identifiers that future queries may need verbatim.
