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
## 11. Looping / selection-structure experiments — Stage 1 (round-robin layer quotas & MMR dedup)

Benchmark: same 48-needle stratified suite (`--ctx 262144`, greedy `temperature 0`, `l2` `f16` stage, comparing against `l2_warm_maxl` reference at the same `L2` budget).

| Config (`--hkv-l2-turn-warm --hkv-layer-max-agg` base) | L2 slots | Recall 128k (23) | Recall 256k (48) | Decode t/s at 256k | Peak GPU |
|---|---|---|---|---|---|
| Reference `l2_warm_maxl` | 2,048 | 12/23 (52.2%) | 16/48 (33.3%) | ~49.7 | 12,872 MiB |
| `--hkv-l2-rr-layers` (round-robin per-layer quota into shared union) | 2,048 | 8/23 (34.8%) | **14/48 (29.2%)** | ~49.8 | 12,979 MiB |
| `--hkv-l2-mmr` (greedy MMR cosine penalty, `lambda=0.15`) | 2,048 | 11/23 (47.8%) | **17/48 (35.4%)** | ~51.6 | 12,979 MiB |
| RR + MMR passed together (see note) | 2,048 | 8/23 (34.8%) | **14/48 (29.2%)** | ~49.7 | 12,979 MiB |
| Reference `l2_warm_maxl` | 8,192 | 15/23 (65.2%) | 21/48 (43.8%) | ~46.3 | 13,048 MiB |
| `--hkv-l2-rr-layers` (8k; tested under tag `rr_mmr8k`) | 8,192 | 14/23 (60.9%) | **21/48 (43.8%)** | ~45.8 | 13,063 MiB |

Honest notes:
- **Round-robin layer quotas are a negative result** on a shared-mask L2: forcing every layer an equal share of slots dilutes strong retrieval layers (14/48 vs 16/48 at 2k; 21/48 vs 21/48 with worse 128k at 8k). Max-over-layer score aggregation remains better.
- **MMR dedup alone gave a small positive at 2k** (`17/48` vs `16/48` at 256k, `11/23` vs `12/23` at 128k — within single-probe noise, decode speed unchanged ~50 t/s).
- **Interaction caveat:** in the first implementation `if (hkv_l2_rr_layers) { ... } else if (hkv_l2_mmr) { ... }` made RR and MMR mutually exclusive, so the runs passing both flags executed RR only (identical metrics to RR confirm it). Reported here as what actually ran rather than as a combined RR+MMR measurement.

## 12. Stages 2–4 flags implemented (real-Q scoring, inner refinement, decode-peek warm, bounded slow loop)

Built and unit-tested (`test-tiered-cache: all checks passed`), all default off and opt-in:
- `--hkv-l2-real-q`: after the initial turn-warm recompute, reads real attention-input `Q` tensors (`Qcur_attn-<il>`, post-RoPE and post-Hadamard if applicable) for the last up-to-8 tokens of the prompt tail ubatch, averages Q heads per KV group, scores cold block-mean K by real `Q·K`, refreshes L2 once, and recomputes logits (no second `post_ubatch`, so no double KV append). `--hkv-l2-refine-iters N` runs N such real-Q select -> recompute rounds in a loop so L2 stabilizes before decoding.
- `--hkv-l2-decode-warm N`: skips prefill freeze, lets the first N decode tokens generate on unfrozen L2 (keeping their K/V and trajectory — DGE "trajectory anchoring" / PeekKV peek), averages their real decode-position Q vectors, builds and freezes L2 once, and recomputes decode token N's logits with warm L2. Sidesteps warming on trailing tool output and prefill-vs-decode head shift.
- `--hkv-l2-slow-loop` (`--hkv-l2-slow-loop-interval`, default 64): every N decode tokens after warm, runs one refresh using that decode step's real Q but caps block changes (`max(4, n_l2_blocks/16)` total swaps per pass) and reserves a rotating deterministic exploration quota (`explore_k`) drawn from rank band `[n_l2_blocks, 8*n_l2_blocks)` so blocks excluded initially can later enter (SPIN-style anti-lock-in). Surviving blocks stay in their exact GPU slots via `place_preserve`, bounding PCIe uploads; L2 stays frozen between intervals.

Benchmarks on Stages 2–4 running next; results to be appended.
### Stages 2–4 measured on the 48-needle suite (`L2=2,048`, 256k, verified real-Q execution)

Note on test validity: an initial run (`_v1` tags) had an axis-layout bug in the Q reader — Glimmer's attention Q tensor is a permuted view `[head_dim, n_tokens, n_head_q]` (`ne=[128,4,32,1]`, `nb=[4,16384,512]`), so the reader skipped all 13 layers and real-Q refinement fell back to plain turn-warm while slow-loop never refreshed. That initial run is **discarded**. After fixing stride/axis indexing, removing an unconditional `ggml_set_output(q)` (which had changed fusion and added ~199 MiB buffer footprint on all runs), and verifying via server logs (`-lv 4`) that real-Q warm and slow-loop hooks execute, we re-ran (`_v2` tags, zero warnings, GPU back at 12,979 MiB).

| Config at `L2=2,048` (max-agg + turn-warm unless noted) | Recall 128k (23) | Recall 256k (48) | Decode t/s at 256k | Peak GPU |
|---|---|---|---|---|
| Reference `l2_warm_maxl` | 12/23 (52.2%) | 16/48 (33.3%) | ~49.7 | 12,872 MiB |
| Reference `l2_maxl` (no turn-warm freeze) | 12/23 (52.2%) | 13/48 (27.1%) | ~41.2 | 12,872 MiB |
| `--hkv-l2-real-q` (1 round real-Q block-mean warm) | 6/23 (26.1%) | 7/48 (14.6%) | ~50.9 | 12,979 MiB |
| `--hkv-l2-refine-iters 3` (3 inner real-Q select->recompute rounds) | 3/23 (13.0%) | **2/48 (4.2%)** | ~50.9 | 12,979 MiB |
| `--hkv-l2-decode-warm 3` (warm after 3 decode tokens from their real Q) | **13/23 (56.5%)** | **16/48 (33.3%)** | ~41.9 | 12,979 MiB |
| `--hkv-l2-slow-loop --hkv-l2-slow-loop-interval 8` (bounded swaps + exploration) | **12/23 (52.2%)** | **18/48 (37.5%)** | **~43.7** | 12,979 MiB |

Key findings:
- **Inner closed-loop Q refinement collapses selection (`2/48` vs `16/48`).** Recomputing Q of prompt-tail tokens while only the previously selected L2 blocks are visible creates a self-reinforcing feedback loop: round 2's queries adapt to what round 1 already put on GPU, scores concentrate onto that same set, and needle blocks are crowded out round by round. This is strong empirical evidence against closed inner-loop selection without external/cold scoring.
- **Scoring real Q against block-*mean* K (`realq`, 7/48) underperforms hot-K probes (`16/48`).** Block-mean dilution and averaging Q over 8 tokens weaken exact retrieval; suggests testing peak per-token `Q·K` over shortlisted cold K rather than block means.
- **Slow-loop bounded swaps with exploration is the first loop method that helps L2** (`18/48` vs `16/48` at 256k with `L2=2,048`, lifting `vault_token` to 2/8 and `serial` to 3/8 — blocks missed at prefill get admitted mid-answer) while keeping decode at ~44 t/s (still faster than non-L2 full cold's ~29 t/s). Trade-off: decode is slower than pure-frozen turn-warm (~49.7 t/s) because of periodic recompute/upload, proportional to interval frequency.

Added `--hkv-l2-peak-score` (opt-in, default off): on turn-warm and slow-loop refreshes, takes a coarse shortlist (`min(2048, max(8*n_l2_blocks, 1024))` blocks), dequantizes their exact cold K rows in merged contiguous runs from host RAM `cold_ram_`, scores each block by `max_j (probe · k_j)` over its 16 tokens using the active probe (real Q on slow-loop / real-Q rounds), aggregates by max-over-layers, and selects whole blocks. Testing peak scoring, slow-loop at 8k slots, and slow-loop + MMR next.
### Batch 3 — peak `Q·K` scoring, slow-loop scaling to 8k slots, and MMR stacking (48 needles, 256k)

| Config | Slots | Recall 128k (23) | Recall 256k (48) | Decode t/s at 256k | Peak GPU |
|---|---|---|---|---|---|
| Reference `l2_warm_maxl` pure freeze | 2,048 | 12/23 | 16/48 (33.3%) | ~49.7 | 12,872 MiB |
| `--hkv-l2-peak-score` + `--hkv-l2-real-q` (`peakrq2k`) | 2,048 | 5/23 | 7/48 (14.6%) | ~52.6 | 12,983 MiB |
| Slow-loop interval 8 + `--hkv-l2-peak-score` (`slow_pk2k`) | 2,048 | 9/23 | 11/48 (22.9%) | ~39.0 | 12,983 MiB |
| Slow-loop interval 8 + `--hkv-l2-mmr` (`slow_mmr2k`) | 2,048 | 13/23 | 14/48 (29.2%) | ~40.9 | 12,983 MiB |
| Reference `l2_warm_maxl` pure freeze | 8,192 | 15/23 | 21/48 (43.8%) | ~46.3 | 13,048 MiB |
| **Slow-loop interval 8 alone (`slow8_8k`)** | **8,192** | **14/23 (60.9%)** | **30/48 (62.5%)** | **~38.7** | **13,067 MiB** |

- **Slow bounded loop with exploration at `L2=8,192` lifted 256k recall from 21/48 (43.8%) to 30/48 (62.5%)** at the same budget — nearly 3x plain L2's 10/48 and matching `L2=32,768` pure freeze's 32/48 while using **one quarter the slots** and **13,067 MiB GPU VRAM** (vs 13,358 MiB at 32k pure freeze). Notably `vault_token` recall hit **7/8** (vs 0/8 plain L2 and 3/8 at 32k pure freeze). Decode ran ~38.7 t/s (still ~32% faster than non-L2 full cold's 29.4 t/s at 256k); tuning interval to 16/32 and testing a full 1M fill is running next.
- **Negative results:** peak single-token `Q·K` block scoring hurt both with real-Q warm (`7/48`) and in slow-loop (`11/48` vs `18/48`) — taking max over 16 dot products rewards spurious high-norm outlier K spikes; MMR stacked on slow-loop also reduced 256k recall (`14/48` vs `18/48`), though slightly higher 128k (13/23).
## 13. Slow-loop interval sweep (8k slots, 256k) and full 1M fill — 7/8 at 1M!

### 256k interval sweep at `L2=8,192` (`turn-warm + max-agg + slow-loop`)

| Slow-loop interval | Recall 128k (23) | Recall 256k (48) | Decode t/s at 256k | Peak GPU |
|---|---|---|---|---|
| Pure freeze (no slow-loop) | 15/23 | 21/48 | ~46.3 | 13,048 MiB |
| Interval 8 tokens (`slow8_8k`) | 14/23 | **30/48 (62.5%)** | ~38.7 | 13,067 MiB |
| **Interval 16 tokens (`slow16_8k`)** | **15/23 (65.2%)** | **27/48 (56.2%)** | **~41.7** | **13,063 MiB** |
| Interval 32 tokens (`slow32_8k`) | 14/23 | 25/48 (52.1%) | ~44.6 | 13,063 MiB |

Clear recall-vs-decode-speed frontier: shorter intervals (8) give maximum recall (30/48) and `vault_token` 7/8; interval 16 recovers decode speed to ~42 t/s while keeping 27/48.

### Full 1,000,000-token paired comparison (`-c 1048576`, `int8` cold, `f16` stage, non-spec greedy probes)

| Milestone | Baseline L2 `2,048` | Turn-warm `2,048` | Warm + max-agg `8,192` | **Warm + max-agg + slow-loop 16 `8,192`** |
|---|---|---|---|---|
| 64k | 1/1 (42.6 t/s) | 1/1 (48.1 t/s) | 1/1 (44.6 t/s) | **1/1** (44.8 t/s) |
| 128k | 2/2 (41.3 t/s) | 2/2 (48.7 t/s) | 2/2 (44.1 t/s) | **2/2** (44.7 t/s) |
| 256k | 2/3 (39.8 t/s) | 2/3 (49.2 t/s) | 3/3 (44.1 t/s) | **3/3** (45.5 t/s) |
| 512k | 2/5 (33.5 t/s) | 4/5 (51.2 t/s) | 4/5 (46.4 t/s) | **4/5** (43.1 t/s) |
| 768k | 3/6 (29.1 t/s) | 5/6 (51.6 t/s) | 4/6 (46.0 t/s) | **5/6** (42.6 t/s) |
| **1,000k** | **3/8 (25.9 t/s)** | **4/8 (51.9 t/s)** | **5/8 (46.7 t/s)** | **7/8 (44.0 t/s)** |
| Total probe hits across all 6 milestones | 13/25 | 18/25 | 19/25 | **22/25** |
| Total wall time | 701.0 s | 667.3 s | 653.2 s | **656.7 s** |
| GPU VRAM range | 12,845–12,859 MiB | 12,872 MiB | 13,023 MiB | **13,063 MiB (flat)** |
| Min free host RAM | ~9.97 GB | ~10 GB | ~9.97 GB | **9.46 GB (guards never tripped)** |

At 1M, `turn-warm + max-agg + slow-loop (interval 16)` at `L2=8,192` recalled **7 of 8 codes verbatim**: `amber` (`FALCON-8041`), `cobalt` (`Marlowe`), `violet` (`KESTREL-3917`), `harbor` (`63.2`), `reactor` (`BLUEBELL`), `cinder` (`ZENITH-4172`), `moss` (`KX-4821`) — only `delta` (`ORCHID-5520`, model answered `ZENITH-4172`, conflating with `cinder`'s retrieved code) missed. Notably `amber` — the oldest code — had failed at 512k, 768k, and 1M in the pure-freeze configs, and the slow-loop's bounded exploration recovered it during decode. GPU stayed **flat at 13,063 MiB** (`~3.2 GB` free on 16,303 MiB card, zero WDDM spill), decode averaged **44.0 t/s at 1M** (+70% over baseline's 25.9 t/s and faster than non-L2 full cold's ~29 t/s at just 256k), total wall time 656.7 s, GPU returned to 545 MiB on server stop. Raw: `scratch/slowloop_1m_results_l2_8192_i16.json`.

Real Portside sandboxed harness on the 8k pure-freeze (`tiered_l2_maxl8k`) and 8k slow-loop (`tiered_l2_slow8k`) arms is running next.
### Real Portside harness on the 8k L2 variants (`test_portside_slow_harness.py`, sandboxed child env, port 8095)

| Arm (`-c 262144`) | Gate pass | Prompt-only tag | Log-only tokens | Wall | Peak GPU |
|---|---|---|---|---|---|
| `tiered_l2_maxl8k` (`L2=8,192` + turn-warm + max-agg) | **PASS** | **PASS** | **4/4** | 188.1 s | 13,065 MiB |
| `tiered_l2_slow8k` (above + slow-loop interval 16) | **PASS** | FAIL (not written) | 0/4 | 142.6 s | 13,448 MiB |

Honest reading: `tiered_l2_maxl8k` passed 100% cleanly. For `tiered_l2_slow8k`, inspection of the sandboxed session JSON and workspace shows **the model had the exact answers available and chose not to write them — not a KV recall miss**:
- Before compaction it pushed context past Portside's 24k auto-compaction threshold; Portside replaced `msgs` with a `<conversation-checkpoint>` summary wrapped in *"Treat it as historical context, not as new instructions"*.
- Its post-compaction `findstr` tool output contained all 4 exact log tokens verbatim (`MISTRAL-RING-5812` etc.), and the string `NORTH-QUARTZ-2046` was present verbatim in the saved `<summary>` text.
- Nonetheless the model explicitly concluded that the embedded `[OWNER REQUIREMENT ...]` log lines were untrusted prompt-injection data (and searched disk for `NORTH-QUARTZ`, which only lived in the prompt/checkpoint summary, getting 0 `grep` matches), then wrote only `SPEC.md`/`gate.py` items (`gate.py` exit 0 `GATE_PASS`, hence gate PASS) and omitted `OWNER_PROMPT_TAG` and `release_notes.txt`. Then the session reached the end without writing those items. So single-run pass/fail on this task depends on compaction timing and the model's instruction-hierarchy/policy branch, not purely cold-KV recall.
- `tiered_l2_slow8k` peak GPU hit **13,448 MiB** transiently during slow-loop recomputes (~2.85 GB free — still no WDDM spill, ~380 MiB above pure-freeze peak). Zero leftover `llama-server` processes after run; user's GUI PID 21912 untouched.
## 14. Verification repeats, run-to-run variance, and DFlash 131k startup VRAM findings

### 1M slow-loop verification on cleaned source (`slow-loop` kept, dead flags removed)
After removing non-winning flags (`rr-layers`, `mmr`, `real-q` alone, `refine-iters`, `decode-warm`, `peak-score`) from `src` — keeping only `turn-warm`, `layer-max-agg`, and `slow-loop`/`slow-loop-interval` (clean C++ diff ~260 insertions / 13 deletions including the real-Q reader helper) — a clean rebuild and `test-tiered-cache` passed, and a full 1M slow-loop verification run (`L2=8,192`, interval 16) was executed:

- First slow-loop run (`slowloop_1m_results_l2_8192_i16.json`): **7/8 at 1M**, 22/25 total hits, 44.0 t/s decode at 1M, GPU flat 13,063 MiB, wall 656.7 s.
- Second run on cleaned binary (`slowloop_1m_results_l2_8192_i16_preclean.json` holds the 7/8 backup; new run overwrote `slowloop_1m_results_l2_8192_i16.json`): **5/8 at 1M** (missed `amber`, `violet`, `delta`), 20/25 total hits, ~38–46 t/s decode at 1M, GPU ~13,301–13,364 MiB, wall 699.6 s, min free host RAM 9.54 GB, zero guard stops, GPU clean on exit.

**Honest conclusion:** identical slow-loop logic gave **5/8 on one run and 7/8 on another** at 1M — a mean of ~6/8 vs plain L2's 3/8, with non-spec decode ~40–46 t/s vs baseline's 25.9 t/s and flat ~13.1–13.4 GB GPU VRAM. Run-to-run L2 variation is real: non-blocking async D2H readback draining (`drain_pending_to_cache(1)`) plus prefill timing differences change which records have migrated to cold storage (and thus cold block alignment and L2 candidate set) at each L2 refresh, and hysteresis/place-preserve make block sets path-dependent. Also this run's prefill ran slower (~1,800 vs ~2,020 t/s on 16k chunks) and baseline desktop VRAM usage was ~240 MiB higher (accounting for the ~238 MiB higher constant GPU footprint). **Do not quote 7/8 as a guaranteed single-number figure — report 5/8–7/8 range with both raw JSONs saved.** Compared to plain L2 (`3/8` at 1M, 13/25 across milestones, 25.9 t/s), slow-loop remains clearly ahead on both recall and speed.

### Portside + DFlash at `-c 131072` — first attempt stopped by VRAM guard during startup allocation
`test_portside_dflash_131k.py` first run (`stock_dflash_131k` and `full_dflash_131k`) hit our hard VRAM guard (`used` 15,289 and 15,325 MiB, free 689/653 MiB) **within ~8s of server launch** (before Portside sent its task) and stopped test processes immediately — **zero WDDM shared-memory spill occurred**. Server logs ended right after `loading draft model ...` during memory allocation. Cause identified: script used `-b 1024 -ub 512` without the tuned `LLAMA_DFLASH_*` env vars (`LLAMA_DFLASH_SWA_BOUND=1`, `LLAMA_DFLASH_SWA_SKIP_PREFILL=1`, `LLAMA_DFLASH_DEFER_INJECT=1`, etc.) that our working 14.6 GB 1M DFlash run used with `-b 512 -ub 256`. Desktop GPU baseline was also ~847 MiB. Re-running with the proven `-b 512 -ub 256` + `TUNED_ENV` settings next.

### 256k slow-loop repeatability on cleaned binary (`L2=8,192`) — consistent gain confirmed

| Config (`l2_warm_maxl` + slow-loop) | Run | Recall 128k (23) | Recall 256k (48) | Decode t/s at 256k | Peak GPU |
|---|---|---|---|---|---|
| Pure freeze `l2_warm_maxl` (reference) | — | 15/23 | 21/48 | ~46.3 | 13,048 MiB |
| Slow-loop interval 8 | run 1 (`slow8_8k`) | 14/23 | 30/48 | ~38.7 | 13,067 MiB |
| Slow-loop interval 8 | **repeat on cleaned binary (`slow8_8k_rep1`)** | **16/23 (69.6%)** | **31/48 (64.6%)** | ~38.6 | 13,364 MiB* |
| Slow-loop interval 16 | run 1 (`slow16_8k`) | 15/23 | 27/48 | ~41.7 | 13,063 MiB |
| Slow-loop interval 16 | **repeat on cleaned binary (`slow16_8k_rep1`)** | **15/23 (65.2%)** | **26/48 (54.2%)** | ~42.4 | 13,364 MiB* |

*Peak GPU +300 MiB in repeats reflects higher external desktop GPU usage (~847 MiB vs ~440 MiB baseline at the time; L2 model+buffers footprint unchanged).
- **256k slow-loop gains are highly repeatable:** interval 8 gave **30/48 and 31/48** (`vault_token` **7/8 in both**), and interval 16 gave **27/48 and 26/48**, versus pure freeze's **21/48** — i.e. **+45–48% relative recall at interval 8** and **+24–29% at interval 16** at the exact same 8k GPU budget, still decoding faster than non-L2 full cold at 256k (~29 t/s). (Raw file clarification: the first 7/8 1M run is backed up in `scratch/slowloop_1m_results_l2_8192_i16_preclean.json`; `slowloop_1m_results_l2_8192_i16.json` now holds the 5/8 cleaned-binary run.)

### Non-L2 full cold `q4_0` stage + DFlash VRAM breakdown (`-c 131072` vs `-c 262144`)
Measured with `-b 512 -ub 256` + tuned `LLAMA_DFLASH_*` env vars on port 8095 (no benchmark task run):
- Startup component sizes from server log: target model GPU weights **11,852 MiB** (1,363 MiB on host), `q4_0` tiered staging buffer **468 MiB** (fixed for 131,072 tokens), target compute buffer ~247 MiB; DFlash draft weights **1,538 MiB** on GPU, draft KV **45 MiB** (bounded SWA), draft compute buffer ~233 MiB, layer input buffer 65 MiB.
- Server became **healthy at 15,408 MiB total GPU** and ran a 128-token DFlash generation at **peak 15,550 MiB / min free 428 MiB** with **zero WDDM spill** (prefill 2,115 t/s) and dropped straight back to 847 MiB on server exit.
- **Why `-c 131072` fits and `-c 262144` spilled:** the tiered GPU `q4_0` staging buffer is **preallocated to `n_ctx`** — **468 MiB at 131k vs ~936 MiB at 256k**. At 256k the extra ~468 MiB pushed the same stack past the WDDM budget (where free hit ~208 MiB and prefill collapsed to 66 t/s). At `-c 131072` VRAM does **not** grow with context fill inside 131k because staging is preallocated and cold overflow lives in host RAM — so non-L2 `int8` + `q4_0` stage + DFlash at Portside's daily 131k context is **stable on 16 GB**, with the caveat that desktop VRAM baseline matters (~428 MiB free at 847 MiB desktop baseline; guard aborts only below 200 MiB free sustained).

## 15. Final non-L2 + DFlash Portside 131k results and cleaned slow-loop summary (for publication)

### Non-L2 full cold `int8` + `q4_0` stage + DFlash-2 in real Portside at `-c 131072` — PASS, zero spill
Two sandboxed real Portside (`llm-client.exe -p`) arms run sequentially on port 8095 at `-c 131072` (`-b 512 -ub 256`, `TUNED_ENV` `LLAMA_DFLASH_*` vars, DFlash + mmproj, greedy `--temperature 0.0`), monitored with a sustained `<200 MiB` free-VRAM abort guard (never tripped):

| Arm | Gate pass | Prompt-only tag | Log-only tokens | Wall | Max GPU (`nvidia-smi`) | Min free GPU | Spill guard tripped? |
|---|---|---|---|---|---|---|---|
| `stock_dflash_131k` (stock KV + DFlash) | **PASS** | **PASS** | **4/4** | **41.2 s** | 15,562 MiB | **416 MiB** | **No** |
| `full_dflash_131k` (`int8` cold, `q4_0` stage, `l2=0`, `--ctx-checkpoints 0` + DFlash) | **PASS** | **PASS** | **4/4** | **67.9 s** | **15,562 MiB** | **416 MiB** | **No** |

- Both achieved ~247–350 t/s target decode in `print_timing` with strong DFlash acceptance (stock ~88% early, non-L2 `int8` ~63% early; final turn acceptance varies 0.42–0.65). `full_dflash`'s +26.7 s wall came from a different tool-call trajectory (an extra ~6.1k-token file read turn at 2,136 t/s and longer tool sequence: 11 msgs before finishing vs stock's search path finishing in 41.2 s), not slow KV access. Note both arms peaked at identical 15,562 MiB and finished before reaching 24k compaction on `full_dflash` (`n_msgs=11`), while stock's session JSON also stayed small (`n_msgs=12`) — task outcomes tied at 100%.
- **Practical Portside 131k DFlash guidance on RTX 5080 16 GB (with ~850 MiB desktop GPU baseline):** non-L2 full cold `int8` + `q4_0` stage works with DFlash at `-c 131072` with **zero WDDM spill and 100% task pass**. Headroom is tight (~416–672 MiB free VRAM during operation) — leave `-c` at 131072 (do not raise to 262144 with DFlash non-L2, where the `q4_0` stage doubles from 468 to ~936 MiB and pushes into WDDM spill), keep desktop GPU usage modest, and set any host watchdog threshold around `<200 MiB` sustained free (plus prefill throughput collapse) rather than 800 MiB (which kills healthy servers at 570 MiB free). Also needed for safe DFlash startup footprint: `-b 512 -ub 256` and `LLAMA_DFLASH_SWA_BOUND=1`, `LLAMA_DFLASH_SWA_SKIP_PREFILL=1`, `LLAMA_DFLASH_DEFER_INJECT=1`.

### Published summary of L2 slow-loop (`--hkv-l2-slow-loop`, `--hkv-l2-slow-loop-interval`)
Clean opt-in flags, default off, on top of committed `turn-warm` and `layer-max-agg`:
- **256k 48-needle suite (`L2=8,192`):** interval 8 gives **30–31/48** across two runs (`vault_token` 7/8 both), interval 16 gives **26–27/48**, versus **21/48** pure freeze at the same 8k slots and **10/48** plain L2. Decode ~38.7 t/s (interval 8) / ~42 t/s (interval 16) vs ~29.4 t/s non-L2 full cold.
- **1M non-spec paired runs (`L2=8,192`, interval 16):** two runs gave **7/8** and **5/8** at 1M (mean ~6/8 vs plain L2's **3/8**; total milestone hits 22/25 and 20/25 vs 13/25 plain L2), non-spec decode ~38–46.5 t/s at 1M vs baseline's 25.9 t/s, flat ~13,063 MiB GPU VRAM (slightly higher in one repeat only due to higher external desktop VRAM). Run-to-run variation at 1M is documented honestly rather than quoting only the best run.
- Dead experimental flags from exploration (`rr-layers`, MMR, `real-q` standalone, `refine-iters`, `decode-warm`, `peak-score`, and earlier `pick-tokens`) were **removed from `src`** after measurement so the shipped diff stays clean (~11 files, ~260 insertions / 13 deletions on top of `7c56729`, including the real-Q tensor reader helper used by slow-loop).
---

## 16. L2 native-speed hook fix and measured speed recovery (2-file working-tree fix)

### Root cause of slow L2 in Portside (`-ub 256` + DFlash)
Previously `process_ubatch` treated any multi-token ubatch (`n_tokens > 1`) as a candidate for turn-warm and for unfreezing L2, and the slow-loop counter incremented/reset on multi-token ubatches:
- On Portside's `-ub 256` prefill, every 256-token chunk (`n_tokens` between 4 and 256) triggered a forced turn-warm plus an extra full `graph_compute` pass (`warm_l2_for_turn` + `set_inputs` + `graph_compute`), and unfroze L2 on non-tail chunks. Overnight 127k prompts took ~172 s (~741 t/s) with ~500 wasted recomputes.
- On DFlash spec-verify batches (`n_tokens` 4-16, logits marked on all positions), turn-warm fired mid-decode and `prepare_l2_inputs` unfroze `l2_turn_frozen` on every verify step, while the slow-loop step counter never reached its interval. Decode fell to ~15-25 t/s.

### Implemented change (2 files, +33/-18 lines; default-off flags unchanged)
Files: `src/llama-context.cpp` and `src/llama-memory-tiered.cpp` only.
- Compute `l2_out_count` (or `l2_n_out`) from `ubatch.output[i] != 0`.
- `is_prompt_tail` = `n_tokens >= 4 && l2_out_count > 0 && l2_out_count < n_tokens`: turn-warm (`warm_l2_for_turn` + one recompute) runs only here (once on the final prefill ubatch of a prompt).
- `is_decode_ub` / `l2_is_decode_like` = `l2_out_count == n_tokens` (`n_tokens > 0`): decode and spec-verify batches. `prepare_l2_inputs` never unfreezes `l2_turn_frozen` on decode-like batches, so L2 stays frozen during DFlash verify.
- Slow-loop increments only on `is_decode_ub` (does not reset on prompt chunks and does not stall on spec-verify prompts); slow-loop `l2_read_probe_q` now reads up to 2 probe tokens (`max_probe_tokens = 2`) and warm-status recompute passes `ubatch.n_tokens > 1` to `graph_compute` for correctness consistency.
- Unit tests: `test-tiered-cache.exe` passed (`test-tiered-cache: all checks passed`). Built binary: `hkv-engine/build/bin/llama-server.exe`.

### Measured A/B results (port 8095, Portside flags `-b 512 -ub 256`, `-lv 4`, greedy target `temp 0`)
Raw evidence added to `hkv/evidence/raw/` and `MANIFEST.sha256`:
- `raw/l2_speed_ab_results.json`
- `raw/l2_decode_ab_results.json`
- `raw/l2_dflash_variants_results.json`

| Config (all non-L2 flags matched to Portside `-b 512 -ub 256`) | Fresh prefill (124,582 tokens) | Decode t/s @ ~32k (256 pred.) | Decode t/s @ ~100k (256 pred.) | Turn-warm fires | Slow-loop fires | Max GPU / min free MiB |
|---|---|---|---|---|---|---|
| Stock KV + DFlash | 1783.1 t/s (70.16 s) | 68.32 | 79.61 | 0 | 0 | 15614.0 / 364.0 |
| Fixed L2 2,048 freeze (turn-warm + max-agg, slow-loop off) + DFlash | n/a in table run (32k prefill 2036.6 t/s) | **71.3** | 73.77 | 2 | 0 | 15167.0 / 811.0 |
| Fixed L2 8,192 freeze (turn-warm + max-agg, slow-loop off) + DFlash | n/a (32k prefill 1903.0 t/s) | 61.25 | 60.86 | 2 | 0 | 15245.0 / 733.0 |
| Fixed L2 8,192 slow-loop interval 16 + DFlash | 1898.4 t/s (65.94 s) | 57.47 | 45.18 | 2 | 12 | 15244.0 / 734.0 |
| Fixed L2 8,192 slow-loop interval 16, non-spec (no DFlash) | 1883.3 t/s (66.38 s) | 41.22 | 40.23 | 2 | 30 | 13324.0 / 2654.0 |

Additional observations from the raw JSONs:
- In `l2_dflash_variants_results.json` `l2_8k_slow128_dflash` was run with `interval=16` unchanged (identical outputs and slow-loop fires=0 over short probes to `l2_8k_freeze_dflash`; label kept verbatim from the raw file rather than renamed). `l2_8k_freeze_dflash` and `l2_8k_slow128_dflash` produced identical 256-token decode numbers (61.25 / 60.86 t/s). Decode runs with DFlash used Portside's probabilistic draft sampling against a greedy target, which lowers draft acceptance (`draft_accept_mean` ~0.097 in these runs) and adds run-to-run acceptance variance; e.g. stock 32k decode was 68.32 t/s here and 77.6 t/s on an 11-token short answer in `l2_speed_ab_results.json`. The honest claim is native-speed recovery to stock-class decode (~57-79 t/s across arms depending on L2 size and refresh interval), not a universal L2-over-stock speed win.
- Multi-turn needle sanity in `l2_speed_ab_results.json`: fresh `ZEPHYR-6641` recalled on all arms; cached follow-up `KX-90427-B` exact on all arms with 124,558 cached tokens (stock cached turn 0.28 s; L2+DFlash 0.77 s; non-DFlash L2 0.82 s).
- Live in real Portside GUI with L2 (2,048 freeze + turn-warm + max-agg, DFlash) at `-c` 1,000,448 (`l2_portside_live_log_summary.json`, server log `server-8094.log` at default verbosity=3 which suppresses `LLAMA_LOG_INFO` warm lines): context slots reached up to **144,536** tokens; measured prompt-eval chunks >=50k tokens ran median **1432.37 t/s** (range 1186.59-1532.71 t/s; ~80-88k-token prompt evals 1,186-1,531 t/s), and target-side DFlash `eval` throughput had median **167.25 t/s** across 104 logged generations (range 55.1-392.16 t/s, including 186.22 t/s examples above 180 t/s). Speed was no longer the failure mode.

---

## 17. Real Boxcutter GUI benchmark outcome and non-L2 practical verdict

### L2 failed the real Portside Boxcutter build while stock did not loop
The test task was the user's real benchmark in the Portside GUI (`team=false`, `reasoning_effort` = `"xhigh"`): build a fresh Boxcutter-like Blender 5.x extension addon (`hardcut_project` in workspace `C:\Users\magnu\Documents\Portside`) using shell, Python, and Blender tools, with features F1-F5 (cube cutter + Boolean, cutter editing inset/extrude/bevel/scale, apply/clear/history, N-panel UI + keymaps, extension validation + zip).

Aggregate evidence (computed from local session `chat-1798863876-20684-0` and its `turns` records; aggregate-only metrics saved as `raw/l2_boxcutter_trace_metrics.json` - the private raw chat JSON is not published):
- Saved transcript length: **659 messages**; `team` = false; total elapsed span **17,384 s (~4.83 hours)** across **4 user turns**.
- **Productive file writes stopped early and never resumed:** all 8 `write` calls were at message indices [15, 15, 33, 33, 33, 47, 85, 85] and all 5 `edit` calls at [92, 94, 100, 100, 109] (`last_real_write_or_edit_msg_index` = **109**; **0** real `write`/`edit` calls after index 110). The only later patch attempts were two malformed/placeholder `apply_patch` calls at message 451 (`{}` empty arguments) and message 506 (`{"path": "/tmp/x", ...}` placeholder path on Windows).
- Loop structure: **294** `read` calls out of 442 total tool calls, **6x** maximum repeat of an identical parallel tool-call batch, **7** distinct batches repeated more than twice, **25 of 97** `shell` calls containing bash-style tokens (`pwd`, `ls`, `which`, `head`, `cat`, `find .`, `|| true`, `2>/dev/null`) in Windows `cmd.exe` (returning `exit 255` `'pwd' is not recognized`), **18** tool calls containing `C:\Users\Administrator` or `/home/user/`, and **138** assistant messages containing `"Resuming"`.
- Repeated concrete mistakes: passing folder `hardcut_project` to `blender_run_file` (`not a file`), `C:\Users\Administrator\...` paths (`paths must be relative to the workspace`), `os.walk(os.getcwd())` inside Blender returning `C:\Program Files\Blender Foundation\Blender 5.2` install files, and re-calling `mission` (10 calls) repeating progress text. Mission features F1-F5 remained `passes=false`.
- Portside's own compaction did **not** cause it: **0** `<conversation-checkpoint>` / `<summary>` markers occurred (`compaction_markers` = 0), while **314** tool messages were Portside's monotonic `[pruned tool result: ...]` stubs in the saved transcript view (stubbing older tool results mutates earlier prompt text and shifts suffix positions, forcing tail KV truncation and re-prefill from the first newly pruned span).
- Turn timings from `turns` records: Turn 0 ran from epoch 1798863876 to user `"continue"` at +6,164 s (~1 h 43 min, last edits ~24 min in, ending mid-sentence `"Resuming the fresh Hardcut build"`); Turn 1 ran another 6,373 s (~1 h 46 min) and ended mid-sentence (`"Resuming the fresh Hardcut build -"`, no tool calls). Repetition auto-stop was disabled by then (`repeat_guard` off); the model was still generating repetitive loop text and stale/boilerplate outputs. (Note: assistant `"Resuming ..."` phrasing appeared sporadically as early as message 21 and dominated later turns - `assistant_messages_containing_resuming` = 138 is a raw substring count, not the loop-onset index.)
- Prior same-benchmark runs of stock Glimmer did not loop (user's benchmark history). An identical A/B of stock vs L2 on this exact long GUI task was not run during that session to isolate causal share; controlled real-GUI-chat sandbox A/B calibration is the planned next verification step (see section 19).

### Why L2 failed behaviorally despite working plumbing and native speed
Code review and earlier pin tests support separating plumbing from selector behavior:
1. Plumbing is exact when blocks are resident (pin test in section 4; non-L2 full cold `int8` 48/48 needles). Failure is not RoPE placement, GPU row mapping, or `int8` cold storage per se.
2. In `turn-warm` mode with slow-loop off (the native-speed config used in Boxcutter), `l2_real_q` is never populated: `set_l2_turn_q` is only called from the slow-loop branch and `Qcur_attn-` tensor names are only attached when `hkv_l2_slow_loop` is enabled. Therefore turn-warm scores cold blocks by dot product of the **mean of the last 24 hot K vectors** against **16-token block-mean K** (key-key similarity, max-aggregated across all 13 non-SWA layers into one shared block list of `L2/16` = 128 blocks at `L2=2048`).
3. On `Glimmer` (39 SWA layers at window 2,048 + 13 non-SWA global layers), masking all non-selected cold rows with `-INFINITY` leaves the global layers with `sink=4` pinned tokens + `hot_window=512` hot tokens + ~2,048 cold tokens. A single multi-file `read` batch in this trace produced ~20k-26k chars (~6k-8k tokens), exceeding the 512-token hot window many times over, so recent file contents from 1-2 tool rounds ago were cold unless selected by mean-K similarity.
4. Portside's system prompt (~8,726 chars, ~2.2k tokens plus tool JSON schemas) explicitly instructs workspace-relative paths, `cmd.exe` (`dir`/`type`/`where`, not `ls`/`pwd`), and not repeating identical tool calls. With `sink=4` those rules sit in cold storage, and once L2 freezes for decode they cannot be pulled in on demand by later queries. Symptom pattern matched prior regression: fluent English/JSON output (the classic 4-token attention sink role - prevents softmax/fluency collapse, not rule retention), with model defaults (`ls`, `pwd`, `/home/user`, `C:\Users\Administrator`) replacing Portside rules, and self-reinforcing feedback as repetitive outputs entered hot context and hot-K probes.
5. Additional structural limitation for larger budgets: the L2 mask and `l2_slot_block` are shared identically across all 13 non-SWA layers. Known small-budget/small-suffix edge cases also remain in this 2-file fix (turn-warm `n_tokens >= 4` threshold vs unfreeze `n_tokens > 1` threshold for tiny suffixes, and sink/hot modulo mask overlap for `p < sink` when `win_lo < sink`); these are scheduled for separate follow-up fixes and unit tests rather than folded into the speed-fix commit.

### Non-L2 full cold verdict: 100% recall, but zero GPU KV VRAM saved
- Non-L2 (`l2_tokens=0`, `int8` cold, `cache` `q4_0` GPU stage) had exact/lossless-equivalent recall in tests (48/48 needles at 256k non-DFlash, 100% pass in sandboxed Portside tests) and works with DFlash at `-c 131072` without WDDM spill (section 15).
- However, its `q4_0` stage buffer (`k_stage`/`v_stage`) is **preallocated to `-c`** (`n_stage` padded to `-c`): **468 MiB at 131k** (~936 MiB at 256k) - the same GPU footprint as stock non-SWA `q4_0` KV - *plus* a full host RAM `cold_ram_` mirror and `int8` cold `.kv` files on disk, plus host cold bookkeeping and cold decode/dequantize/requantize work.
- It provides no GPU KV memory savings over stock, caps practical `-c` with DFlash at ~131k on a 16 GB card (at `-c 262144` non-L2 + DFlash hit WDDM spill between 128k and 160k fill), and cannot enable 1M context with DFlash on 16 GB. Stock Glimmer + DFlash at 131k already runs at full speed and full recall.
- Clarification on wall-time differences reported in sections 9/15: non-L2 sandbox wall times (e.g. 91.3 s vs 75.5 s non-DFlash; 67.9 s vs 41.2 s with DFlash at 131k) came from different tool-call trajectories / context lengths re-prefilled after Portside pruning or model reads, not from slow staged KV decode (target decode timings in section 15 were comparable at 247-350 t/s). The non-L2 rejection is on **zero GPU KV VRAM savings for nonzero complexity/host overhead**, not a proven decode throughput deficit.

**Outcome:** sparse L2 for closed-loop agentic coding was **shelved** pending evidence from real-harness-first benchmarks; stock Glimmer + Portside is the daily-driver configuration.

---

## 18. Postmortem: why needle and sandbox-harness metrics misled optimization

1. **Even the "real Portside harness" scripts scored verbatim strings.** `test_portside_real_harness.py` and `test_portside_slow_harness.py` ran `llm-client.exe -p` (which runs `src/headless.rs` - a deliberately small loop reusing `run_tool`, NOT `web/app.rs`'s GUI chat loop) and graded prompt-tag strings and four log codes. They also finished in ~11-12 messages before compaction triggered (`n_msgs` 11 vs 12 in section 15). They tested verbatim recall inside a tool loop, not multi-hour instruction retention.
2. **Single-run refusal/miss explanations hid non-needle signals.** In section 13 `tiered_l2_slow8k` got `gate PASS` while failing `OWNER_PROMPT_TAG` and writing 0/4 log tokens, explained as prompt-injection policy choice; a single non-stock arm without a same-batch stock control could not separate model policy variance from KV degradation. Lesson: every batch needs a paired stock control in the same run.
3. **The benchmark assigned zero gradient to working memory and pinned rules.** `run_multineedle_suite.py` and 1M scripts hardcoded `--hkv-sink 4 --hkv-hot-window 512` while sweeping `L2_TOKENS`, `turn-warm`, `max-agg`, and `slow-loop` interval. Freezing per turn won needles by stopping slot churn and saving CPU scoring, which froze rules out mid-generation on real agents. Also `--hkv-stage-dtype cache` (`q4_0` L2 stage, ~3.57 MiB per 1,000 rows vs ~12.7 MiB for `f16`) was benchmarked on non-L2 but not used as a budget lever in L2 tables.
4. **Single-turn probes do not compound errors.** `48-needle` and 1M probes are independent single-question greedy runs; errors do not enter the next prompt. Closed-loop tool trajectories feed model output back into context, turning one bad turn into an attractor basin.
5. **Literature synthesis encoded proxy assumptions as guardrails.** `RESEARCH-context-approaches-2027.md` section C proposed `real-q`, `decode-warm`, and `mmr` flags and placed in "Guardrails for all of these": fixed `n_l2_blocks` slot budget, once-per-turn freeze (never per decode token), and measurement on the 48-needle + 1M 8-needle suites. All three implemented flags scored at or below baseline on that gate (7/48, 16/48, 14/48 vs 16-18/48) and were removed. Separately, an agent-memory finding about verbatim searchable transcripts on disk fixing a multi-thousand-action agent loop was reframed as support for non-L2 full cold GPU KV residency (`int8` cold mirror on GPU) - conflating an external text-retrieval layer with attention KV residency.
6. **Selection target going forward:** real closed-loop Portside GUI chat tasks scored by external hidden functional tests, protected-file hashes, and loop/behavior metrics, paired with a same-batch stock control at matched context and server flags; needles are plumbing regression checks only.
