# 1M context load test (measured) and Portside-style loop test results

Date: 2027-01-01.

## Part A: 1M context (`-c 1048576`, true 1,048,576 tokens) load-only benchmark

Script: `test_1m_load.py`, raw results `scratch/load1m_results.json`.
Hardware: RTX 5080 (16,303 MiB total, ~868–1,081 MiB desktop/idle usage at start).
Common server flags: `-c 1048576 -b 512 -ub 256 -ctk q4_0 -ctv q4_0 --cache-type-k-swa f16 --cache-type-v-swa f16 --flash-attn on -ngl 99 --fit off --parallel 1 --load-mode none --no-warmup -t 20 -tb 20 --port 8095`. Every server was launched one at a time and cleanly stopped after testing (GPU `memory.used` returned to 868 MiB after all runs).

### Measured results

| Mode at `-c 1048576` | Loaded healthy? | True `n_ctx` allocated (`/props` + log) | Load time | Total GPU `memory.used` after load / after prompt | Approx free VRAM left | Tiny prompt decode speed |
|---|---|---|---|---|---|---|
| **L2 tiered** (`--hkv-l2-tokens 2048 --hkv-stage-dtype f16`) | **yes** | **`1,048,576`** (`n_ctx_slot = 1048576`) | 4.58s | **13,404 / 13,414 MiB** (~13.1 GiB) | **~2.9 GiB free** | **56.7 tok/s** |
| **Stock** (`-ngl 99 --fit off`, q4_0 KV on GPU) | **yes** | **`1,048,576`** | 4.54s | **15,569 / 15,579 MiB** (~15.2 GiB) | **~0.7 GiB free** (tight!) | **3.79 tok/s** on tiny prompt (already near cliff / slow path) |
| **Stock `--no-kv-offload`** (q4_0 KV in host RAM) | **yes** | **`1,048,576`** | 4.54s | **14,837 / 14,855 MiB** (~14.5 GiB) | **~1.4 GiB free** | **43.1 tok/s** on tiny prompt |

All three produced normal coherent English generation on a tiny test prompt (Glimmer spent its 160-token budget inside `reasoning_content` preparing `"The capital of Japan is Tokyo."`, which appeared in the captured reasoning tail on all three).

**What this answers ("would it load?"):**
1. **Yes — all three load at true 1M context (`1,048,576` tokens, no auto-shrink) in ~4.5 seconds.**
2. **L2 tiered mode is the only one of the three that loads 1M with generous VRAM headroom AND full small-prompt speed:** ~13.1 GiB used (~2.9 GiB free) and ~57 tok/s on a short prompt, because its GPU staging is fixed small regardless of `-c` and host cold mirror starts at 0 bytes (only grows as tokens are fed in).
3. Stock `-ngl 99 --fit off` also loads 1M at `q4_0` KV (my earlier estimate of ~17 GiB overestimated its buffer usage — measured total was ~15.2 GiB), **but leaves only ~0.7 GiB free VRAM and already measured 3.8 tok/s on a tiny prompt** — very exposed to WDDM oversubscription if any desktop app (browser/Discord/OpenCode UI) allocates another ~300–700 MiB. This matches Portside's own note that WDDM spill collapses Glimmer decode from 120+ tok/s to 20–37 tok/s.
4. Caveat on DFlash: these load tests did not load the DFlash-2 draft model. Adding the draft model (~1.5+ GB extra VRAM) on top of stock 1M would push total VRAM past 16 GB; on L2 1M (~13.4 GB base) adding draft pushes near ~15 GB, tighter and possibly WDDM-constrained.
5. Caveat on full 1M usage vs loading: loading 1M and running a 1k prompt is proven above. Feeding ~1M tokens through and recalling deep facts is a different question — L2's sparse GPU working set had confabulation misses even at 24k on unfetched blocks, and stock slows dramatically as context fills.

## Part B: Mini Portside-style loop benchmark (two rounds — honest outcome)

Scripts: `test_agent_loop.py` (round 1) and `test_agent_loop_v2.py` (round 2). Raw results in `scratch/agent_loop_results.json` and `scratch/agent_loop_v2_results.json`.

We tried to simulate Portside's loop (tools `read`/`grep`/`write`/`run_tests` on a sandbox repo inside `hkv-engine\scratch`, real unit-test gate, plus independent reviewer pass in a fresh context with partial vs full task brief) comparing `full_stock`, `compaction`, `tiered_full` (HKV full cold int8), and `tiered_l2` (L2 2048 + 128 residuals).

**Both rounds resulted in all arms passing gate and chat-only checks after tools** (`gate=1, chat_only=1` on all 4 arms and after both reviews). Why neither round produced a clean memory-forgetting + review-recovery contrast (recorded honestly for methodology):

- **Round 1 artifacts:** raw recall probe used `max_tokens = 120` which Glimmer spent entirely on reasoning (`content = ""` -> false `0/0`); the agent wrote the owner tags to files on steps 4–5 before context pressure/compaction occurred, so files preserved the tags permanently; compaction helper sliced old messages to 3,000 chars each and kept summaries tiny with specs verbatim.
- **Round 2 fixes that revealed genuine behavior:**
  - We pushed the task spec deep by forcing 4 read-only Phase-1 turns (~60k tokens context before deliverables), did not clip compaction input, and measured raw recall via rendered template + direct `to=user` header.
  - Raw-recall probe output was still contaminated by `SYSTEM_PROMPT` action-JSON instructions (model output a tool call `{"cmd": "read", "path": "test_suite.py"}` instead of answering recall — so model's agent instinct was to read ground truth via tools rather than answer from memory!).
  - Crucially, **Glimmer's compaction summaries reliably preserved the exact owner rules** even with a generic summary prompt — `comp_summary_text` contained `RELEASE_LABEL = "ORBIT-7741-BRAVO"` and `CHANNEL=k9-mistral-442` verbatim. Once preserved in summary text or on disk, tools and both partial/full brief reviews kept them (`gate=1, chat_only=1` on all arms and all reviews).
- **Timing/prefill cost measured in round 2 (deliverable phase):**
  - `full_stock`: deliver wall 20.2s, `prompt_n` total 58,554.
  - `compaction`: deliver wall 25.3s (plus pre-delivery compaction call), `prompt_n` total 77,382.
  - `tiered_full` (HKV full cold non-spec): deliver wall 44.3s, `prompt_n` total 58,572.
  - `tiered_l2`: deliver wall 152.5s (highest wall — L2 host selection + cold fetch work on non-spec turn steps), `prompt_n` total 58,764.

**Interpretation for the user's Portside hypothesis:**
- On Glimmer 1.5 specifically, cleanly stated task-spec rules are well-preserved both by its summarization and by its instinct to call tools (`read`) instead of guessing — so in these tool+gate loops forgetting didn't materialize for us to measure recovery on.
- Where we DID see confident wrong-value confabulation from context loss was in **pure context-only retrieval without tools** (round 2 of compaction vs tiered, where iterative compaction forgot 52% of random strings and hallucinated replacements; and sparse L2 when a needed cold block wasn't resident). Inside a loop where the model re-reads files via tools and runs gates, exact file-resident facts are far more recoverable — supporting the user's intuition for code-on-disk facts — while facts that live only in conversation (never written to disk) remain the sensitive boundary.
