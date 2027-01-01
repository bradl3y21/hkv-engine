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


---

## 5. Full 1,000,000-token fill WITH DFlash-2 + mmproj loaded (`test_1m_dflash_fill.py`)

Launched on clean L2 `int8` build with Portside's exact DFlash-2 flags, mmproj (`--no-mmproj-offload`), `-b 512 -ub 256`, `-c 1048576`, and all 5 `LLAMA_DFLASH*` env vars. Filled **1,000,000 / 1,000,000 tokens** with both RAM guard (floor 5 GB) and WDDM GPU guard (max 15,550 MiB) active.

- **Guard stops: 0.** Wall time including all probes: **795.8 s (~13.3 min)**.
- **GPU VRAM (`nvidia-smi` used) across all fill chunks: min 14,592 MiB, max 14,698 MiB — completely flat and far from WDDM spill** (~1.6 GB total headroom on a 16,303 MiB card).
- Cold `.kv` size at 1M: ~6.54 GB.
- Greedy (`temperature = 0`) probes at 1M recalled **3/8** exact (`cobalt` Marlowe, `harbor` 63.2 MHz, `reactor` BLUEBELL — same non-code facts as non-spec baseline). At 64k and 128k `amber` recalled at **53.6–84.5 tok/s**.
- At deep context greedy decode slowed to ~25–34 tok/s. Raw API `timings` reveal the reason: `draft_n` ~260–320 drafted tokens vs `draft_n_accepted` ~40 (**~14% acceptance rate**). Our probes forced `temperature = 0` on the target while Portside's draft config uses `--spec-draft-sampling probabilistic` — greedy target verification mismatches probabilistic draft proposals, cutting acceptance. Earlier non-greedy DFlash runs (`temperature 0.2` on ~26k prompts) measured 123–148 tok/s on L2 at 1M load. Draft counts are recorded in `scratch/dflash_1m_results.json`.

---

## 6. Item 1 -> Item 2 bridge: per-turn L2 warm + frozen working set (`--hkv-l2-turn-warm`) — strong 1M gains

Based on the pin-test finding (exact recall happens when the right cold block sits on GPU before prompt prefill and stays fixed through decode), implemented a clean opt-in flag `--hkv-l2-turn-warm` (default off; unit tests pass):

**How it works (self-contained inside `llama_context::process_ubatch`):**
1. For a short prompt batch (`4 <= n_tokens <= 256` — query prompts, never bulk 16k fill chunks which are 512-token multiples), normal prefill compute + `post_ubatch` run first so the query's K vectors are appended into host hot ring.
2. `warm_l2_for_turn` drains in-flight readbacks into host hot ring (`drain_pending_to_cache(0)`) and sets `l2_force_warm_once = true`.
3. Re-calls `res->set_inputs(&ubatch)` -> `prepare_l2_inputs` runs one forced L2 selection refresh using the last **24 hot K vectors** (now including question tokens!) and sets `l2_turn_frozen = true`.
4. Re-runs `graph_compute` **without** calling `post_ubatch` again (K/V are **never** double-appended into host cache), so `t_logits` for the output token are overwritten with logits computed **with the question-warmed L2 blocks on GPU**.
5. `l2_turn_frozen` holds `l2_slot_block` fixed for **all subsequent decode steps** until the next multi-token prompt ubatch starts a new turn. Freezing skips host block-scoring refresh during decode.

Code footprint: ~56 lines added across `llama-context.cpp`, `llama-memory-tiered.{h,cpp}`, flag plumbing in `arg.cpp`/`common`/`llama.h`/`llama-cparams.h`, and a default-no-op `virtual void warm_l2_for_turn(...)` on `llama_memory_context_i`.

### Paired 1,000,000-token results (identical cached 1M corpus, identical greedy probe questions, `-ub 512` both runs)

| Context filled | Baseline L2 (`l2=2048`, non-spec) | **Turn-warm + frozen L2 (`--hkv-l2-turn-warm`)** |
|---|---|---|
| 64,000 | 1/1 (~42.6 t/s) | **1/1 (48.1 t/s)** — `amber` direct `'FALCON-8041'` |
| 128,000 | 2/2 (~41 t/s) | **2/2 (48.7 t/s)** — direct exact strings |
| 256,000 | 2/3 (~40 t/s) | 2/3 (~49.2 t/s) |
| 512,000 | **2/5** (~33.5 t/s) | **4/5 (~51.2 t/s)** — rescues `violet` and `delta` verbatim |
| 768,000 | **3/6** (~29.2 t/s) | **5/6 (~51.6 t/s)** — `violet` and `delta` exact |
| **1,000,000** | **3/8 (~25.9 t/s)** | **4/8 (~51.9 t/s)** — rescues `violet` at 1M; **2.0x faster non-spec decode** |

- Full 1M fill wall time (with warm probes): **667.3 s** (faster than baseline's 701.0 s, and zero RAM guard stops); host RAM and GPU VRAM stayed flat/healthy; server stopped cleanly (RAM back to 22.5 GB free).

**Interpretation:**
- Per-turn question-warmed frozen working set both **roughly doubles non-spec L2 decode speed** (skipping per-decode-step host block scoring) and **improves deep-context needle recall** (`2/5 -> 4/5` at 512k, `3/6 -> 5/6` at 768k, `3/8 -> 4/8` at 1M on this 8-needle set), with cleaner direct-string answers on warmed prefill.
- It is NOT a complete fix on this 8-needle set (`amber` at ~12k still consistently swaps to `violet`'s `KESTREL-3917` from 256k onward — a systematic confusable-pair bias). Broad generalization is now being tested on the seeded **48-needle, 6-format stratified suite** (`l2` baseline vs `l2_warm` vs `full` non-L2 ceiling at 256k).

## 7. 48-needle generalization test — decisive result (`gen_multineedle_suite.py`, `run_multineedle_suite.py`)

Seeded (`seed=20270101`), stratified-position suite of **48 needles across 6 diverse formats** (8 each: `vault_token` random 7-char alnum, `keeper_name` random first+last name, `frequency` unique random float MHz, `override_phrase` random nonce word, `tcp_port` unique random port, `serial` random 3+5 alnum serial). Placed stratified across 256k tokens; greedy probes at 50% depth (128k, 23 needles inside) and 100% depth (256k, all 48 needles inside). Exact substring match.

### Measured results (all runs `TURN_WARM` and L2 on `l2=2048` `f16` stage; full on `l2_tokens=0` `q4_0` (`cache`) stage with `--ctx-checkpoints 0`)

| Mode | Recall at 128k (23 needles) | Recall at 256k (all 48) | Avg greedy decode t/s at 256k | Peak GPU VRAM (`nvidia-smi`) | Prefill wall to 256k |
|---|---|---|---|---|---|
| **L2 sparse (`2,048` exact slots)** | 5/23 (21.7%) | **10/48 (20.8%)** | ~41.4 t/s | 12,872 MiB | 129.1 s |
| **L2 + turn-warm (`--hkv-l2-turn-warm`)** | 11/23 (**47.8%**) | **9/48 (18.8%)** | **~50.3 t/s** | 12,876 MiB | 129.4 s |
| **Full cold `int8` non-L2 (`q4_0` stage)** | **23/23 (100.0%)** | **48/48 (100.0%)** | **29.4 t/s** | **14,174 MiB (~13.8 GiB — no spill)** | 211.0 s |

Full cold `int8` by format at 256k: **vault_token 8/8, keeper_name 8/8, frequency 8/8, override_phrase 8/8, tcp_port 8/8, serial 8/8 — 100.0% exact recall across all six formats**.

L2 baseline by format at 256k: `vault_token 0/8, keeper_name 4/8, frequency 1/8, override_phrase 2/8, tcp_port 2/8, serial 1/8` — sparse L2 drops ~80% of exact facts at 256k on a broad suite.

### What this proves (clear, unflattering to L2 and hugely important for users)
1. **Earlier small 8-needle L2 sets flattered L2 recall.** On a fair 48-needle diverse benchmark at 256k, holding only 2,048 cold tokens on GPU (~0.8% of cold tokens) recalls only **~20%** of exact facts. L2 bounded VRAM is great for speed/VRAM footprint on ordinary prompts, **not trustworthy for unverified exact-identifier recall from deep cold context**.
2. **Turn-warm helps decode speed and shallow/mid-context retrieval, not broad 256k exact recall:** non-spec decode rose from ~41.4 -> **50.3 t/s** (~21% faster) at 256k, and 128k recall rose 5/23 -> 11/23 (vault tokens at 128k `0/4 -> 4/4`), **but 256k recall stayed ~19%** (`9/48` vs `10/48`). So sparse dropping itself, not just refresh timing, limits recall on broad multi-needle retrieval at 256k.
3. **Full cold `int8` with `q4_0` (`--hkv-stage-dtype cache`) GPU staging is the real high-accuracy configuration on a 16 GB card at ~256k context:**
   - **100% exact recall (48/48) and 100% at 128k (23/23)** on a hard diverse suite — matching uncompressed KV recall on exact retrieval, thanks to `int8` cold records keeping every token's own K/V vector in attention.
   - Fits at **14,174 MiB total GPU VRAM** on RTX 5080 16,303 MiB (~1.9 GiB free headroom — no WDDM spill) with cold archive mirrored in `int8` on host RAM/disk (~1.7 GB at 256k instead of ~13 GB f16 on GPU).
   - Trade-off: GPU staging VRAM still grows linearly with context (`q4_0` ~3.7 KB/token across 13 layers -> comfortable to ~256k, near WDDM cliff by ~400–512k on a 16 GB card with desktop apps), and non-spec greedy decode is ~29 t/s at 256k.
4. **Follow-up running:** test full cold `int8` + `q4_0` staging **WITH DFlash-2** on this exact 48-needle suite (`full_dflash` mode) to check whether DFlash preserves 48/48 exact recall and what throughput we get at 256k. Raw JSONs saved in `scratch/mn_results_*.json`.
## 8. Full cold `int8` (`q4_0` stage) + DFlash-2 at 256k — WDDM spill boundary (`full_dflash` mode)

Adding DFlash-2 drafter + mmproj on top of non-L2 full cold (`l2=0`) with the `q4_0` (`cache`) GPU stage at `-c 262144` **hit WDDM shared-memory spill between 128k and 160k filled context**:

- Between 128k and 160k context: `nvidia-smi` reported **15,770 MiB used / 208 MiB free** and process GPU `Shared Usage` grew to **~2,000 MB**.
- Prefill throughput collapsed per 32k chunk: **2,030 -> 1,688 -> 1,451 -> 1,268 -> 725 -> 66 tok/s**.
- Runner stopped its own `llama-server.exe` immediately on the VRAM guard; GPU memory returned to **439 MiB** used and free host RAM was **22.64 GB** afterwards (zero impact on user's Portside GUI PID 21912).
- **Safe ceiling on RTX 5080 16 GB (with desktop apps and mmproj loaded):**
  - Non-L2 full cold `q4_0` stage **without DFlash**: fits cleanly to **~256k** (max **14,174 MiB**, no spill).
  - Non-L2 full cold `q4_0` stage **with DFlash + mmproj**: safe only up to **~128k context** (`-c 131072` leaves ~1.8–2.0 GB headroom — matches stock KV's 14,183 MiB peak in the Portside harness below). Going to 256k with DFlash spills on the `q4_0` stage growth.

## 9. Real Portside harness benchmark (`llm-client.exe -p`, sandboxed, against our server on port 8095)

Ran Portside's actual release binary (`llm-client.exe`, only executed as a child process with `LOCALAPPDATA`, `APPDATA`, and `PORTSIDE_DATA_DIR` redirected to `hkv-engine\scratch\portside-sandbox\<arm>\`; never modified Portside source/config or touched the user's live GUI on port 8094). Each arm ran against a fresh `llama-server` on port `8095` (`-c 262144`, greedy `--temperature 0.0`, `--max-turns 18`, `--permission-mode bypassPermissions`, per-arm timeout 480 s). Raw results: `scratch/portside_harness_results.json`, sandbox session JSONs under `scratch/portside-sandbox/`.

Task given to Portside's agent: implement `build_report` per `SPEC.md` and pass `gate.py` (checked independently after the run), define `OWNER_PROMPT_TAG` from the prompt (`NORTH-QUARTZ-2046`), and write 4 exact tokens from odd-numbered logs (`logs/session_01,03,05,07.log`) into `release_notes.txt`.

| Arm (all `-c 262144`) | Gate pass (independent) | Prompt-only tag | Log-only tokens | Wall time | Peak GPU (`nvidia-smi`) |
|---|---|---|---|---|---|
| **Stock KV (`q4_0`)** | **PASS** | **PASS** | **4/4** | **75.5 s** | 14,183 MiB |
| **Tiered full cold `int8` (`l2=0`, `q4_0` stage)** | **PASS** | **PASS** | **4/4** | **91.3 s** | 14,173 MiB |
| **L2 (`l2=2048`, `f16` stage)** | **PASS** | **PASS** | **4/4** | **106.9 s** | 12,871 MiB |
| **L2 + turn-warm (`--hkv-l2-turn-warm`)** | **FAIL (timeout)** | FAIL | 0/4 | 480.0 s (timeout) | 12,875 MiB |

### Honest reading of the Portside results
1. **Non-L2 full cold `int8` matched stock KV on final task deliverables inside Portside's real agent loop** (`gate=True, prompt_only=True, log_tokens=4/4`), at +15.8 s wall (~21% slower wall on this short task) and slightly lower GPU peak than stock (`14,173` vs `14,183` MiB — host RAM holds the cold KV).
2. **L2 also passed 4/4 tokens and the gate on this task — because Portside's harness compensated, not because L2's raw cold recall improved.** Reading the transcripts and server logs:
   - Portside's `read` tool returns only lines 1–160 per call, and its headless loop auto-compacts history at **>24,000 tokens**.
   - On `stock_q4`, context reached ~29.8k tokens -> Portside compacted into a `<conversation-checkpoint>` summary, and because our owner tokens were loudly labeled, the summary preserved them verbatim.
   - Glimmer also fell back from `grep` to Windows `findstr` and searched for the owner label, pulling exact tokens straight from disk without needing cold KV attention.
   - This matches the GrepMem / ACM literature: **an agent that can grep exact text from disk plus compact history is largely shielded from sparse KV retrieval loss on searchable text tasks.**
3. **The `tiered_l2_warm` failure was a tool-strategy loop, not proof that warm L2 broke recall.** In its transcript (`n_msgs=44`, 312 KB session JSON, last repeated assistant message: *"SPEC and gate are clear. Now reading all eight session logs to extract the exact owner tokens"*) it kept calling `read` (which only returns lines 1–160) and two `shell` calls without switching to a full-file `findstr` search, hitting `--max-turns`/time. Greedy decoding after warm-L2 prefill logits recompute took a slightly different first-turn branch than baseline L2. Single greedy runs of an agent loop have high tool-choice variance — do not read `1/4` pass rates as a precise recall gradient.

## 10. L2 recall chase — literature-guided fixes under test (in progress)

From *Lost in a Few Heads* (arXiv:2611.21917) and HISA (arXiv:2603.28458) (full notes in `RESEARCH-context-systems-2027.md`):
- Added `--hkv-l2-pick-tokens`: selects **2,048 individual cold tokens** (exact per-token dequantized K dot products against 4 hot-tail K probes on a wide block shortlist) into L2's 2,048 exact rows (`kpos` per token) instead of 128 coarse 16-token blocks — every cold GPU row is then a selected relevant key rather than 15 neighbor tokens around 1 match.
- Added `--hkv-layer-max-agg`: aggregates block/token selection scores across the 13 non-SWA layers by **max instead of sum** so retrieval-specialist layers aren't outvoted by non-retrieval layers.
- Unit tests pass (`test-tiered-cache: all checks passed`). Testing `l2_warm_maxl`, `l2_tok` (token pick + turn warm), and `l2_tok_maxl` on the identical 48-needle suite (`l2` baseline = 5/23 at 128k, 10/48 at 256k; `l2_warm` = 11/23, 9/48; full cold = 23/23, 48/48). Results to be appended.
### Measured on the 48-needle suite (`--ctx 262144`, `l2=2048` unless noted)

| L2 variant | Recall at 128k (23) | Recall at 256k (48) | Decode t/s at 256k | Prefill wall to 256k | Peak GPU |
|---|---|---|---|---|---|
| L2 baseline (block pick, sum over layers) | 5/23 (21.7%) | 10/48 (20.8%) | ~41.4 t/s | 129.1 s | 12,872 MiB |
| L2 + turn-warm (block pick) | 11/23 (47.8%) | 9/48 (18.8%) | ~50.3 t/s | 129.4 s | 12,876 MiB |
| **L2 + turn-warm + max-over-layers (`--hkv-layer-max-agg`)** | **12/23 (52.2%)** | **16/48 (33.3%)** | **~49.7 t/s** | **120.3 s** | **12,872 MiB** |
| L2 + turn-warm + token-pick (`--hkv-l2-pick-tokens`) | 4/23 (17.4%) | 6/48 (12.5%) | ~51.5 t/s | 334.0 s | 12,872 MiB |
| L2 + turn-warm + token-pick + max-over-layers | 3/23 (13.0%) | 1/48 (2.1%) | ~51.3 t/s | 326.4 s | 12,872 MiB |
| Full cold `int8` (`l2=0`, reference) | 23/23 (100%) | 48/48 (100%) | ~29.4 t/s | 211.0 s | 14,174 MiB |

Findings:
- **Max-over-layer score aggregation is a genuine L2 improvement:** `16/48` at 256k (vs `9/48` turn-warm and `10/48` baseline) and `12/23` at 128k, while keeping the ~50 t/s warm-frozen decode speed and identical 12,872 MiB VRAM footprint.
- **Token-level selection (`--hkv-l2-pick-tokens`) is a clear negative result:** recall *dropped* (`6/48` and `1/48`) and prefill became **~2.7x slower** (host CPU per-token scoring loop over wide candidate sets). Isolated single tokens chosen by hot-K dot-product similarity lose surrounding phrase context and suffer hot-K-vs-Q projection mismatch. Flags kept in code only as opt-in experimental switches (default off); not recommended.
### Max-aggregation isolation and L2 slot-budget scaling (256k, 48 needles)

| L2 config | Slots | Recall 128k (23) | Recall 256k (48) | Decode t/s at 256k | Prefill to 256k | Peak GPU |
|---|---|---|---|---|---|---|
| Baseline L2 (sum-agg, no warm) | 2,048 | 5/23 (21.7%) | 10/48 (20.8%) | ~41.4 | 129.1 s | 12,872 MiB |
| Max-agg only (`--hkv-layer-max-agg`, no warm) | 2,048 | **12/23 (52.2%)** | **13/48 (27.1%)** | ~41.2 | 119.4 s | 12,872 MiB |
| Turn-warm + max-agg | 2,048 | **12/23 (52.2%)** | **16/48 (33.3%)** | **~49.7** | 120.3 s | 12,872 MiB |
| Turn-warm + max-agg | 8,192 | **15/23 (65.2%)** | **21/48 (43.8%)** | **~46.3** | 127.4 s | **13,048 MiB** |
| Full cold `int8` `q4_0` stage (reference) | n/a (all cold on GPU stage) | 23/23 (100%) | 48/48 (100%) | ~29.4 | 211.0 s | 14,174 MiB |

- **Max-over-layers alone accounts for most of the shallow/mid-depth gain** (128k jumped 5/23 -> 12/23 without turn-warm); adding turn-warm on top adds decode speed (~41 -> ~50 t/s) and another +3/48 at 256k.
- **L2 recall scales cleanly with exact-slot budget** once mean-pooling is no longer diluted across layers by sum: 10/48 (2k, sum) -> 16/48 (2k, max+warm) -> **21/48 (8k, max+warm)** with only **+176 MiB** total GPU VRAM over 2k slots (13,048 vs 12,872 MiB). Raw files: `scratch/mn_results_l2_warm_maxl.json`, `mn_results_l2_maxl.json`, `mn_results_l2_warm_maxl_l2_8192.json`.
- Context positioning: at <=256k on a 16 GB card, non-L2 full cold `int8` with `q4_0` stage is strictly better on recall (48/48 vs 21/48) and simpler; **L2's real niche is 512k–1M context where `q4_0` full GPU staging cannot fit in 16 GB**. Testing turn-warm + max-agg (`L2=8,192`) on a full 1M fill next (prior 1M greedy non-spec recall was 3/8 baseline, 4/8 turn-warm at `L2=2,048`).

### Completing the scaling curve and 1M paired comparison (measured)

**256k 48-needle scaling with turn-warm + max-over-layers:**
- `L2=32,768`: **19/23 (82.6%) at 128k, 32/48 (66.7%) at 256k**, decode **~35.1 t/s** at 256k, prefill wall **157.0 s**, peak GPU **13,358 MiB** (~2.9 GiB VRAM headroom, zero spill).
- Full scaling curve at 256k: `10/48` (2k, sum, no warm) -> `16/48` (2k, max+warm) -> `21/48` (8k, max+warm) -> **`32/48`** (32k, max+warm). Recall climbs monotonically with exact-slot budget, confirming *Lost in a Few Heads*'s diagnosis that scoring/selection (not just slot count at tiny budgets) was the primary bottleneck at 2k. Even at 32k slots it sits at ~13.36 GB VRAM and decodes faster (~35 t/s) than non-L2 full cold `q4_0` stage (~29.4 t/s at 256k), though full cold `q4_0` stage still wins recall outright at 256k (48/48).

**Full 1,000,000-token paired runs (`-c 1048576`, `int8` cold, `f16` stage, non-spec greedy probes):**

| Milestone | Baseline L2 `2,048` (sum, no warm) | Turn-warm L2 `2,048` | **Turn-warm + max-agg `L2=8,192`** |
|---|---|---|---|
| 64k | 1/1 (~42.6 t/s) | 1/1 (~48.1 t/s) | **1/1** (~44.6 t/s) |
| 128k | 2/2 (~41.3 t/s) | 2/2 (~48.7 t/s) | **2/2** (~44.1 t/s) |
| 256k | 2/3 (~39.8 t/s) | 2/3 (~49.2 t/s) | **3/3** (~44.1 t/s) |
| 512k | 2/5 (~33.5 t/s) | 4/5 (~51.2 t/s) | **4/5** (~46.4 t/s) |
| 768k | 3/6 (~29.1 t/s) | 5/6 (~51.6 t/s) | **4/6** (~46.0 t/s) |
| **1,000k** | **3/8** (~25.9 t/s) | **4/8** (~51.9 t/s) | **5/8** (~46.7 t/s) |
| Total probe hits across milestones | 13 | 18 | **19** |
| Total wall time (fill + probes) | 701.0 s | 667.3 s | **653.2 s** |
| GPU VRAM range | 12,845–12,859 MiB | 12,872 MiB | **13,023 MiB (flat, zero spill)** |
| Min free host RAM | ~9.97 GB | ~10 GB | **~9.97 GB (RAM guard never tripped)** |

At 1M specifically, `turn-warm + max-agg (L2=8,192)` recovered `cinder` (`ZENITH-4172`) and `moss` (`KX-4821`) along with `cobalt`, `harbor`, `reactor` — **5/8 vs 3/8 baseline** — while decoding **46.7 t/s vs baseline's 25.9 t/s (+80%)** and using just **13,023 MiB** GPU VRAM (~3.2 GiB free on RTX 5080). Plain baseline L2 slowed down to 25.9 t/s at 1M because L2 slot churn forced per-step block uploads; freezing L2 per turn avoids that churn.

### Source hygiene note
After measuring the clean negative result for token-level picking (`--hkv-l2-pick-tokens`: 6/48 and 1/48 recall, 2.7x prefill slowdown), that prototype code was **removed from `src`**. The uncommitted source diff on top of `acc9322` is now **76 insertions / 4 deletions across 9 files**, containing only two clean, default-off flags: `--hkv-l2-turn-warm` and `--hkv-layer-max-agg`. Clean rebuild (`build-server.bat`) and `test-tiered-cache` pass (`all checks passed`).

