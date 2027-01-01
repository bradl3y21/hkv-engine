# Item 1 (host RAM fix -> full 1,000,000-token filled runs on L2) and Item 2 (L2 retrieval experiments — honest mixed results)

Date: 2027-01-01. Everything ran inside `hkv-engine` on port 8095 with tracked server PIDs, RAM guards, and automatic cleanup. After all runs: **0 `llama-server` processes running**, RAM back to ~22.6–23.1 GB free, GPU back to ~400 MiB used.

**Git discipline:** no commits or pushes made without user confirmation (`hkv-engine/AGENTS.md` rule). After experiments finished, all experimental selector prototypes and debug hooks were reverted from `src/` so the uncommitted working tree contains **only the minimal, proven Item 1 fix**.

---

## 1. Item 1 — Host RAM blow-up root cause and clean fix (SOLVED)

### How root cause was found
Temporary in-process `operator new` / `operator delete` event logging (`>= 8 MB` allocations with `CaptureStackBackTrace` into fixed arrays, replayed offline against a linker `/MAP` symbol map) showed which large blocks were still live at the end of a 40k-token fill. Logger and `/MAP` were removed afterward.

Live blocks at ~40k tokens:
- The actual cold RAM mirror (`cold_ram_`) was just ~211 MiB of live bytes (~32 MiB reserved vector capacity per layer).
- The multi-GB retention was **llama-server context checkpoint vectors** allocated in `common_prompt_checkpoint::update_tgt` (`std::vector<uint8_t>`) via `create_checkpoint` — four live checkpoint blobs measured at **138 MiB, 302 MiB, 352 MiB, and 356 MiB** (growing with context length).

### Exact bug
llama-server creates context checkpoints with `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` (`create_checkpoint` in `server-context.cpp`), keeps up to **`n_ctx_checkpoints` (default 32 per slot)** spaced `checkpoint_min_step` (**default 8,192 tokens**) apart, and after restoring a partial checkpoint always trims KV via `slot.mem.seq_rm(slot.id, p0, -1)`.

Stock non-SWA `llama_kv_cache::state_write` / `state_read` explicitly **return early on `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`** for non-SWA layers (`llama-kv-cache.cpp`: `if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) return;`), serializing only SWA/recurrent ring state. Non-SWA KV is reconstructed by `seq_rm` trimming.

**`llama_memory_tiered::state_write` and `state_read` ignored `flags` and serialized/read all 13 layers' full cold records (`llama_tiered_cache::save_state`) into every partial checkpoint.** That held up to 32 full copies of the growing cold archive in private heap and caused multi-GB transient commit spikes when `create_checkpoint` allocated the new buffer *before* erasing old ones — exactly why probe batches spiked free RAM down to 2.7 GB on a 32 GB machine at only ~200k tokens.

### Fix retained in working tree (only change in `src/`)
In `llama_memory_tiered::state_write` and `state_read` (`src/src/llama-memory-tiered.cpp`), right after `kv_swa->state_write` / `kv_swa->state_read`:
- On `(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)`: `state_write` returns immediately (non-SWA cold/hot not serialized); `state_read` calls `invalidate_staging_tracking()` and returns (existing tiered host state left for `seq_rm` to trim).
- Non-partial `state_write`/`state_read` (`flags == 0`, full slot save/restore) unchanged.

### Correctness verification of the retained fix
- Unit tests: `test-tiered-cache.exe` — **all checks passed** (int8, fp16 cold, truncate bit-identical cold records, save/load state).
- Partial checkpoint reuse on a 20k-token needle prompt: divergent question triggering checkpoint load (`PARTIAL_ONLY`) + `seq_rm` produced **character-identical greedy output** to cold greedy reference (`'The vault access code for project amber is **FALCON-8041**.'`).
- Full slot save -> wipe with other prompt -> restore (`--slot-save-path`): **character-identical output**; full state bytes `393,378,220` written and read identically (save ~192 ms, restore ~222 ms).

---

## 2. Filling 1,000,000 tokens on L2 `int8` at `-c 1048576` (16 GB VRAM / 32 GB RAM)

Two independent full runs (`test_1m_baseline_fill.py` with original selector and `test_1m_item2_select.py` with an experimental selector that has since been reverted from source) both filled **1,000,000 tokens** at `props_n_ctx = 1,048,576`:

| Metric | Run 1 (original selector) | Run 2 (experimental mode-1 selector) |
|---|---|---|
| Filled tokens | **1,000,000 / 1,000,000** | **1,000,000 / 1,000,000** |
| RAM guard stops (floor 5 GB free RAM) | **0** | **0** |
| Total wall (prefill + all milestone probes) | **701.0 s (~11.7 min)** | 712.7 s (~11.9 min) |
| GPU VRAM used during fill (`nvidia-smi`) | **12,845–12,859 MiB (flat!)** | ~12,872 MiB (flat) |
| Cold `.kv` size on SSD at 1M | ~6.54 GB | ~6.54 GB |
| Host RSS at 1M fill | 12,765 MB (~12.5 GiB) | 14,348 MB (extra experimental bound arrays) |
| Free host RAM at full 1M fill | **9.97 GB free** | 8.45 GB free |
| State after server stop | GPU 426 MiB, free RAM 22.54 GB | GPU 439 MiB, free RAM 22.58 GB |

**Comparison to before the fix:** before `PARTIAL_ONLY` was honored, tiered mode ran out of safe RAM at **~200k tokens** (free RAM falling to 2.7–5.8 GB and tripping guards). Now **1M tokens fill cleanly on L2 with >8–10 GB RAM still free and ~3.3 GB GPU VRAM free throughout — zero WDDM spill.**

Non-spec decode on original selector slowed with depth due to host L2 block scoring/refresh over growing cold blocks: **~42.6 tok/s at 64k -> ~40 t/s at 128k -> ~33.5 t/s at 512k -> ~26 t/s at 1M**. Prefill on large chunks averaged **~1,715 tok/s**.

---

## 3. Recall measurements on that 1M corpus (baseline vs experimental mode 1)

Corpus: 1,000,000 token IDs (`scratch/corpus_1m_twin_ids.json`) with 8 exact needles planted at fixed positions: `amber` `FALCON-8041` (~12k), `cobalt` `Captain Marlowe` (~75k), `violet` `KESTREL-3917` (~140k), `harbor` `63.2` MHz (~260k), `delta` `ORCHID-5520` (~420k), `reactor` `BLUEBELL` (~610k), `cinder` `ZENITH-4172` (~800k), `moss` `KX-4821` (~965k). Greedy probes (`temperature 0`, `n_predict 40`, direct `to=user` header).

| Context filled | Baseline (`mode 0`) exact hits | Experimental mode 1 exact hits |
|---|---|---|
| 64,000 | **1/1** (`amber`) | 1/1 |
| 128,000 | **2/2** (`amber`, `cobalt`) | 2/2 |
| 256,000 | **2/3** (`amber` swapped to `KESTREL-3917`) | 2/3 |
| 512,000 | **2/5** (`cobalt`, `harbor` exact; 3 code memos miss) | 2/5 |
| 768,000 | **3/6** (`cobalt`, `harbor`, `reactor` hit) | 3/6 |
| **1,000,000** | **3/8** (same 3 hit; 5 code/passkey needles miss) | **4/8** — mode 1 **rescued deep `moss`** (`KX-4821` at pos ~965k) |

Honest summary: experimental mode 1 (two-stage mean-K prefilter + min/max Quest key-bound multi-probe re-rank) slightly improved 1M exact recall (**3/8 -> 4/8**, rescuing the very deep `moss` passkey), but **did not fix twin vault-code misses**, ran ~15% slower decode (~23.3 vs ~25.9 t/s at 1M), and used ~1.6 GB extra RAM for bounds arrays. At 1M non-spec decode with L2 mean-K CPU scoring is ~26 tok/s (faster with DFlash as measured in earlier 1M load tests on short prompts, untested on full 1M fill with DFlash).

---

## 4. Why L2 misses exact code memos — pin/rank experiments at 256k (real findings, negative prototypes)

We ran controlled diagnostics on the identical first 256k tokens (`diag_amber_256k.py` + temporary instrumented builds; all temporary diagnostic code removed afterward):

1. **Gold ceiling — full cold `int8` attention (non-L2, `q4_0` stage) at 256k:**
   - Max GPU VRAM only **14,170 MiB (~13.8 GiB — fits without spill)**.
   - `amber` -> **exact `'FALCON-8041'`**, `cobalt` -> exact `'Captain Marlowe'`, `violet` -> exact `'KESTREL-3917'` (`harbor` float slipped to `421` even on full cold).
   - **Proof:** model + cold `int8` KV remembers `amber` fine when `amber`'s rows are on GPU.

2. **Quadrupling L2 working set (`--hkv-l2-tokens 8192`):** still missed `amber` (and `harbor` missed on that run too) at max GPU **12,952 MiB** (only +107 MiB over 2,048 L2 slots). So `amber` isn't simply ranked #130 — simple slot-count increases don't fix it.

3. **Rank/residency trace (`HKV_DEBUG_TARGET_POS`):** `amber`'s cold block (`tb = 750`) was **already in `l2_slot_block` at slot 0 and ranked #0 out of 15,969 blocks** (`rank = 0`, `tgt_sc = 13.017`) during decode refreshes — **yet model still answered `KESTREL-3917`**.

4. **Pin test (pinning exact `FALCON` cold block `tb=750` in L2 slot 0 from early prefill through ALL decode steps):**
   - `amber` -> **`'FALCON-8041'` (exact!)**, `violet` -> **`'KESTREL-3917'` (exact!)**.
   - GPU-vs-CPU K readback check matched within fp16 precision (`max_abs_k_err = 0.000977`).
   - **Proof:** L2's GPU row layout, upload, and mask are correct. When the right cold block stays on GPU from before prompt prefill through the end of generation, greedy L2 recall is exact.

5. **Attempts to reproduce pin behavior automatically (all negative or mixed — reported straight):**
   - Three-query warm tests without pinning all answered `KESTREL-3917` for `amber` — prompt prefill refresh uses pre-question/stale hot keys and swaps working-set blocks before question Q vectors attend.
   - Early-decode-refresh + salient-probe re-rank variant still missed `amber` and slowed decode to 12–17 tok/s.
   - A prototype question-position row-index mode ("mode 2") had refresh-storm and position-to-hot-row indexing bugs (scored 0/5) and was discarded.
   - Per-turn warm-then-frozen L2 working set (`preserve L2 on prompt prefill + freeze during decode`) gave **faster decode (45–49 tok/s vs ~33 unfrozen)** because skipping block-scoring CPU work on decode steps removes CPU bottleneck, and recalled `cobalt` and `violet`, but still missed `amber` (`KESTREL-3917`) and `harbor` (also swapped to `KESTREL-3917`) on that run — 2/4 vs control 2/4 on that run's set. One earlier warm-then-ask run with `preserve on prefill` did get `reask_same` `FALCON-8041` exact while paraphrase missed — indicating prefill timing helps in specific trajectories but is not robustly controlled yet.

### Honest conclusion on Item 2
- **Item 2 is not solved by simple bolt-on score tweaks or ad-hoc freeze heuristics — and we deliberately removed those experimental changes from the codebase rather than shipping something unproven.**
- What the experiments *did* establish cleanly:
  - GPU L2 attention/placement is exact when the right blocks are on GPU from before prefill to end of decode.
  - Selection itself can find `amber`'s block (rank 0 on decode refreshes).
  - The failure is **working-set trajectory alignment with prompt prefill**: llama.cpp computes prompt prefill K/V and token-0 logits in one pass using L2 slots chosen before question keys exist; once the prefill trajectory misses `amber` (or swaps in a competing code block during prompt prefill), greedy decoding does not reliably recover. Slot churn during decode adds further instability — while freezing slots removes CPU scoring overhead and boosts decode t/s (45–49 t/s).

### Clean next steps (for next session, properly integrated rather than env-hack prototypes)
1. **Clean two-stage prompt warm-up integrated in `llama-server` pre-decode** for L2 mode: for a new user query suffix (bounded to e.g. last 256 prompt tokens — flat cost regardless of context length):
   - Pass 1: run the query suffix (or tail 256 tokens) + 1–2 decode steps with normal L2 selection to compute question K vectors on GPU and populate host hot K, letting L2 rank cold blocks with question keys.
   - Roll back KV tail via native `seq_rm` (fast, `.kv` never rewritten when `cold_n` unchanged) to pre-query length.
   - Pass 2: run the real prompt prefill with `l2_slot_block` **selected from Pass 1 and held fixed across both Pass 2 prefill AND answer decode** (frozen working set per turn, refreshed only between turns). Freeze makes decode CPU cost drop (as measured: 45–49 t/s) AND avoids mid-answer block eviction.
   - Measure on a larger exact-identifier benchmark (not just 8 hand-picked needles — e.g., 32–64 needles mixed formats and multi-key cases) at 256k and 1M against baseline L2 and full-cold ceiling at 256k.
2. **Cut L2 host RAM from ~6.6 KB/token toward ~2 KB/token:** for L2 mode, read only the selected ~128 cold blocks' records from the `.kv` file (or OS page cache) on selection changes instead of keeping all cold bytes in a C++ `cold_ram_` heap mirror (still keep `cold_ram_` for non-L2 full staging). Keeps OS pageable cache as RAM-backed cache and further lowers 1M host footprint.
3. **Keep non-spec L2 decode fast at 1M:** offload block scoring to GPU tensor ops or reduce full-cold block scoring frequency outside early warm steps (frozen per-turn working set naturally eliminates per-decode-step scoring).
