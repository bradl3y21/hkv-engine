# HorizonKV on llama.cpp — SWA-aware tiered KV cache, bounded-VRAM L2, and DFlash-2 compatibility

An experimental, opt-in integration of **HorizonKV** (tiered KV cache: pinned attention sinks + RAM hot ring + quantized cold archive on host RAM / SSD) into a llama.cpp fork, extended with:

- **Hybrid SWA + full-attention model support** (tested on Muse Glimmer 1.5: 39 sliding-window layers on stock KV + 13 full-attention layers on HorizonKV).
- **DFlash-2 speculative decoding compatibility** via pipelined async K/V readback, zero-rewrite tail `truncate`, and position-filtered rollback drains.
- **Bounded-VRAM sparse working set (`--hkv-l2-tokens`)** with fixed GPU hot slots, cross-layer shared block selection, hysteresis placement, and optional **moment residuals** (`--hkv-residual-tokens`) via mean-K/mean-V virtual rows with `log(n_b)` attention bias.

Tested on **Windows 11, RTX 5080 (16,303 MiB VRAM), CUDA 13.5, `sm_120a`**, using Muse Glimmer 1.5 30B CoffeyRoast NVFP4 Espresso and its DFlash-2 Lean drafter.

---

## Start here: deep design and proof of work

- **[`DESIGN.md`](DESIGN.md)** — deep technical walkthrough: KV byte math for SWA vs global layers, three-tier host cache layout, position-sorted GPU staging and causal masks with stock FlashAttention, incremental 2A sync, the 4-slot async readback pipeline, L2 block scoring/hysteresis/`place_preserve` slot reuse, exact softmax math and Jensen's inequality for moment residuals (with a worked 16-token needle example), draft acceptance effects on DFlash throughput, WDDM paging cliffs, and failure analysis.
- **[`PROOF.md`](PROOF.md)** — complete proof-of-work index: exact GPU/CUDA/commit info, SHA-256 hashes of the 13.87 GB target model GGUF, 1.63 GB DFlash drafter GGUF and tested `.exe` binaries, verbatim log lines, raw model outputs (correct recalls *and* hallucinations side by side), offline and live reproduction steps, and transparent disclosure of overwritten intermediate baselines and script artifacts.
- **[`evidence/`](evidence/)** — raw unmodified benchmark JSONs (probabilities, token timings, outputs, memory samples) and server logs, fresh unit test log, SHA-256 manifest, and a standalone verifier.

Verify every headline number from the saved raw JSONs on any machine (no GPU or packages needed):

```bash
python hkv/evidence/verify_results.py
# Prints recomputed tables from hkv/evidence/raw/*.json and ends with:
# RESULT: ALL CHECKS PASSED. Every published summary figure above matches the saved raw JSON values.
```

Full reports for each experiment are in [`results/`](results/). Source changes are in the llama.cpp tree (`src/llama-memory-tiered.*`, `src/llama-tiered-cache.*`, `src/llama-graph.cpp`, `src/llama-context.cpp`, `common/arg.cpp`, `common/speculative.cpp`).

---

## 1. How it works (deep overview)

### 1.1 Only unbounded layers spill

Glimmer 1.5 uses a 4:1 SWA-to-global pattern:
- The **39 SWA layers** (2,048-token window) never grow past ~80 MiB total KV even in `f16`. They stay on a stock `llama_kv_cache` (`kv_swa`), preserving exact sliding-window semantics, Hadamard rotations if enabled, and speed.
- Only the **13 global layers** (`il % 4 == 3`: layers 3, 7, ..., 51) use `llama_memory_tiered`. Each token adds 6,656 KV values across those 13 layers: 13.0 GiB in `f16` at 1M tokens, ~3.65 GiB in `q4_0`, or **~7 GB in the host `int8` cold mirror** (with SSD `.kv` archive alongside).

### 1.2 Three host tiers and exact attention compute

Per non-SWA layer, `llama_tiered_cache` holds:
1. **Sinks** (default 4 tokens): pinned forever so softmax has stable sink positions and attention entropy never collapses.
2. **Hot ring** (default 512 tokens): most recent tokens; overflow evicts the oldest hot token sequentially into cold.
3. **Cold archive**: per-token records quantized to `int8` by default (per-vector scale) or stored unquantized in **`fp16` control mode** (`--hkv-cold-dtype fp16`), appended to `.kv` on SSD and mirrored in host RAM in exact on-disk format so block scoring and spill restoration never re-read SSD per token.

Cold records are **immutable once written**: `truncate` only cuts tail records and leaves surviving records bit-identical. That property is what lets us safely cache block means and resident GPU slots across DFlash rollbacks.

Instead of a custom attention kernel, we reuse **stock FlashAttention (`ggml_flash_attn_ext`)** over GPU staging tensors `k_stage`/`v_stage`:
- Logical rows are ordered `[sinks][cold in order][hot sorted by logical position]`. Sorting hot by position (not physical ring index) keeps positions monotonic so causal `0` / `-inf` masks never leak future tokens through ring wraparound.
- Current ubatch `k_cur`/`v_cur` are scattered into their destination staging rows **inside the graph** via `ggml_set_rows`, so FlashAttention sees all current K/V without a host round-trip.
- After `graph_compute`, newly computed K/V rows are copied back to host (`post_ubatch`) and appended into hot ring / spilled to cold. Every token's K/V is computed once by the model on GPU and then archived.

Why this matters: with `fp16` cold records (`--hkv-cold-dtype fp16`), staging contents are mathematically identical to stock F16 KV. Our test confirmed **4/4 byte-identical greedy strings and `0.00000` max token probability difference** vs stock F16 at 8k and 28k — isolating all later differences to cold quantization (`int8`) or block dropping (L2), not a broken graph or mask.

### 1.3 From Phase-1 slowness to 2A fixed-row incremental sync

Phase 1 rebuilt staging from host every step — uploading ~2 GB over PCIe and dequantizing all cold records on CPU per token at 150k context (**0.22 tok/s decode**).

2A treats staging rows as position-indexed and persistent: a cold record is uploaded **once** when it spills, and hot slots update only when their occupant changes (`synced_cold_n`, `row_hot_valid`). This eliminated thousands of per-row micro `tensor_set` calls and restored non-spec decode to **~98% of stock non-spec speed** (`~44.5 tok/s` at 64k, `~36 tok/s` at 150k).

### 1.4 Non-blocking D2H readback and rollback filtering (DFlash #3)

DFlash verification rejects draft suffixes and calls `seq_rm(..., keep_pos, -1)` several times per turn. Three stalls hurt us before #3:
1. Synchronous GPU readback after each ubatch serialized CPU graph submission behind GPU execution.
2. `truncate` rewrote the entire `.kv` SSD file on every rollback, even when only hot tokens (not cold records) were cut.
3. Rollback drained in-flight tokens with positions `>= keep_pos` into host cache before cutting them.

Fixes:
- **4-slot pipelined readback ring** (`ReadSlot` with per-slot host buffers and backend event handles): `post_ubatch` enqueues async readbacks and only waits on the oldest slot when 4 are in flight; older completed slots drain incrementally without blocking on the newest compute.
- **Skip `.kv` rewrite when `cold_n` is unchanged** by `truncate` (hot-only rollbacks become pure memory ops, zero SSD writes).
- **Filter drain to positions `< keep_pos`** so rejected draft tokens never enter the host cache.

Result: tiered DFlash long decode jumped from ~74 tok/s (initial integration) to **167–186 tok/s** (`186.27 tok/s` in our committed paired run vs `235.29` stock, and `276.57` vs `285.83` tok/s = **96.8%** on follow-up). Interestingly, part of the long-Q1 gap came not from memory speed but from **draft acceptance rate**: tiered `int8` cold shifted logprobs just enough that mean accepted draft length dropped from `7.65` (stock) to `6.03` in that run (`draft acceptance` lines in `raw/dflash_tiered.server.log`). Higher acceptance on follow-up (`0.522` vs `0.505` stock) brought tiered to near-parity.

### 1.5 Bounded-VRAM L2 working set and moment residuals

L2 keeps GPU staging size fixed at `n_stage = GGML_PAD(res_base + hkv_residual_tokens, 64)` regardless of `-c`. It contains sinks, a fixed modulo-mapped hot slot span, `N` exact cold-token slots (`N/16` blocks of 16 tokens), and `R` residual summary rows shared across all 13 tiered layers:
- **Block selection:** cold tokens are grouped into blocks of `L2_BLOCK = 16`. Block mean K/V vectors are cached once per immutable cold block. Every 4 steps (or after reset), blocks are ranked by similarity to a host query proxy (mean of recent hot keys) with hysteresis bonuses (`+0.06` for resident L2 blocks, `+0.03` for resident residual blocks) to avoid thrashing.
- **Disjoint exact vs residual selection:** top blocks fill exact L2 slots (`pick_l2`); next untaken blocks fill residual rows (`pick_res`) so a block is never counted both exactly and in a summary row.
- **Slot stability & upload avoidance:** `place_preserve` keeps surviving blocks in their previous GPU slot indices, and per-layer `l2_gpu_slot_block` / `res_gpu_block` markers skip GPU uploads for blocks already resident in that slot.
- **L2 rollback fix (#1):** originally `seq_rm` wiped all L2 tracking and all cached block means, forcing CPU to re-average ~24k cold tokens/layer and re-upload 2,048 rows/layer on *every* draft rejection. Preserving immutable block means and surviving `l2_gpu_slot_block` mappings cut L2+DFlash long decode times from **19.1 -> 120.5 tok/s** and follow-up from **11.3 -> 102.9 tok/s**.

**Moment residuals math (and its Jensen limit):** a residual row for block $b$ uses mean key $\mu_b$, mean value $\nu_b$, and additive mask bias $\ln(n_b)$, giving softmax weight $n_b e^{q^\top \mu_b}$ and output contribution $n_b e^{q^\top \mu_b} \nu_b$. Because $e^x$ is convex, Jensen's inequality gives $\sum_i e^{q^\top k_i} \ge n_b e^{q^\top \mu_b}$: **a mean residual is a lower bound on block attention mass**, exact only when all 16 keys have equal query logits. A sharp needle key diluted 1:16 inside a block mean loses its attention pull (worked numeric example in `DESIGN.md` §6.2). That's why residuals improved background logit alignment (`violet` JS divergence 0.365 -> 0.109 nats) but could not recover an unfetched needle whose block was never selected.

### 1.6 Quantization error vs missing blocks

- Full-cold **`int8` attention keeps every token's individual K/V row on GPU**: quantization slightly perturbs logits, but the needle's sharp key still competes and wins (`amber` `p_expected` 0.8396 vs 0.8427 F16 at 28k — **0.31%** shift, vs **9.88%** for stock `q4_0` KV).
- Sparse **L2 drops unselected blocks from attention entirely** (equivalent to `-inf` logit on those blocks). When a needed block isn't fetched, a frozen model trained on dense attention doesn't know it should say "missing" — it often confabulates a plausible code in the right format (`AMBER-7741`). Unlike MoE routers (trained jointly with experts to tolerate approximate routing), bolt-on sparse KV retrieval uses untrained heuristics on a dense-trained model.

---

## 2. CLI flags (opt-in; default off = stock KV)

| Flag | Values | Default | Meaning |
|---|---|---|---|
| `--hkv-tiered` | flag | off | Enable tiered memory on non-SWA layers |
| `--hkv-cold-dtype` | `int8` \| `fp16` | `int8` | Cold record format; `fp16` is exact control for pipeline debugging |
| `--hkv-stage-dtype` | `f16` \| `cache` | `f16` | GPU staging dtype (`cache` matches `-ctk/-ctv`, e.g. `q4_0`) |
| `--hkv-l2-tokens` | N | `0` | `>0` enables bounded GPU L2 working set with N exact cold-token slots per non-SWA layer |
| `--hkv-residual-tokens` | R | `0` | Number of moment-residual summary rows (top next blocks after L2 exact slots) |
| `--hkv-sink` | N | `4` | Pinned attention sink tokens |
| `--hkv-hot-window` | N | `512` | Hot ring capacity in tokens |
| `--hkv-dir` | PATH | `./hkv-tiered-cache` | Folder for cold `.kv` files (use an SSD scratch dir) |

Draft contexts always keep stock KV (`hkv_tiered = false` in `common/speculative.cpp`).

---

## 3. Summary of measured results (all verified in `PROOF.md`)

All numbers are from real runs on our RTX 5080 with Espresso weights. Raw data: [`evidence/raw/`](evidence/raw/). Recompute tables offline with `python hkv/evidence/verify_results.py`.

### 3.1 Quality and recall (non-speculative, greedy)

| Test | Stock KV | HorizonKV | Raw proof |
|---|---|---|---|
| `fp16` cold vs stock F16 KV | F16 reference | **4/4 byte-identical greedy strings; 0.00000 max top-token prob diff** (JS = 0) at 8k & 28k | [`degradation_results.json`](evidence/raw/degradation_results.json) |
| `int8` cold vs stock F16 / stock `q4_0` at 28k | F16 ref / `q4_0` | `int8` cold `amber` `p_expected` **0.8396** vs F16 **0.8427** (0.31% abs diff); stock `q4_0` **0.7440** (9.88% abs diff); 4/4 needles hit | same |
| Long-context sparse needles (64k / 124k / 150k) | 4/4 on `q4_0` | **4/4 exact needles on both `fp16` and `int8` cold** at all three lengths (`FALCON-8041` etc.) | [`longctx_results.json`](evidence/raw/longctx_results.json) |
| State save -> wipe -> restore | n/a | Exact greedy `FALCON-8041` restored; **438,105,012 bytes** written and read identically | [`stress_and_state_results.json`](evidence/raw/stress_and_state_results.json) |
| 8-code confusable probe at 28k | 8/8 on F16 & `q4_0` | 8/8 on both `fp16` and `int8` cold | same |
| Iterative compaction vs tiered — hard round (48 random codes, 4 summary-of-summary passes) | Full stock: **48/48** verbatim | **Tiered full cold: 47/48 verbatim** (single mixup `CHK-PRIS-2443` -> `CHK-NITR-2249`) vs **iterative compaction: 23/48 (47.9%) verbatim** and **0/12 on segment 1** with confabulated codes; live context compressed 71,423 -> 1,206 tokens | [`compaction_hard_results.json`](evidence/raw/compaction_hard_results.json) |
| Compaction vs tiered — round 1 (16 codes listed by category) | 16/16 verbatim, 4/4 gist | 16/16 verbatim on all arms (708-token final summary kept all 16 codes) — category-enumerated summaries are easy | [`compaction_results.json`](evidence/raw/compaction_results.json) |
| Sparse L2 (`2048` slots + `128` residuals) at 24k | Full cold ref: **4/4** | **3/4**: missed unfetched `amber` needle -> confabulated `AMBER-7741` (`res=0`) / `AMBER-4821` (`res=128`). Residuals cut `violet` JS divergence **0.3648 -> 0.1093** and `reactor` **0.1077 -> 0.0498**, but `amber` stayed **0.3422 -> 0.3561** | [`l2v2_results.json`](evidence/raw/l2v2_results.json) |
| Mini Portside-style agent loop with tools, unit-test gate, and review (2 rounds) | All arms pass | All 4 context arms passed unit and owner-spec checks on both rounds (**null result**: Glimmer's summaries kept exact strings and model preferred `read` tool calls over guessing — not proof that forgetting never occurs) | [`agent_loop_v2_results.json`](evidence/raw/agent_loop_v2_results.json) |

*Gist scoring footnote:* in Round 2 raw JSON, `hit` for the 4th gist question checks substring `"three"`; full stock answered `"3"` (`hit=false`, semantically right) so raw gist counts show 3/4 on all arms. Both raw and semantic interpretations are disclosed in `PROOF.md`.

### 3.2 Speed and VRAM

Reference baseline from the daily-driver client (`results/BASELINE-portside-espresso.md`): ~116 tok/s median decode across 54 real turns and ~1,850 tok/s long prefill with DFlash-2 Lean + `q4_0` global KV + `f16` SWA KV. Matched non-spec stock KV in our harness ran ~45.6 tok/s at 64k, ~39.1 tok/s at 124k, ~36.8 tok/s at 150k (`speed_bench_v2.json`), and 235.29 tok/s long-prompt DFlash decode in the paired `dflash_compat` session.

| Mode | Decode speed | Prefill | VRAM / notes |
|---|---|---|---|
| Phase 1 full restage (superseded) | 0.22–0.54 tok/s at 64k–150k | 171–750 s wall at 64k–150k | Re-uploaded all cold rows every step |
| **2A incremental staging (non-spec)** | `speed_bench_v2`: ~44.5 @64k, ~38.2 @124k, ~36.0 @150k (**~98% of non-spec stock**); fresh-prefill runs: 52.8 @28k, 32.7–35.9 @150k | 1,420–1,731 t/s (~73% of stock) | Full staging grows linearly with `-c` |
| **Full cold + async readback + DFlash (#3)** | **186.27 tok/s** long Q1 (79.2% of same-run stock DFlash 235.29; 167–186 range across runs), **276.57 tok/s** follow-up (**96.8%** of stock 285.83) | 1,774.9 t/s long Q1 | Raw server `print_timing` lines committed |
| L2 v2 (`2048` exact slots) non-spec @24k | ~45.3 tok/s (`res=0`), ~42.2–43.5 tok/s (`res=128`) vs 53.2–53.6 `ref_full` | 1,491–1,558 t/s vs 1,868 t/s `ref_full` | **Flat O(1) GPU VRAM:** 13,496 MiB total GPU used at `-c 262144` vs 14,796 MiB full staging (**-1,300 MiB**) |
| **L2 + DFlash (after rollback fix #1)** | **120.49 tok/s** long Q1, **102.86 tok/s** follow-up (`res=0`); **109.62 / 92.59** (`res=128`); short up to **158.39** | 1,419 t/s long Q1 | Up from **19.1 / 11.3** tok/s before rollback fix; still below full-staging #3 due to L2 host refresh work |

### 3.3 True 1M context load (`-c 1048576`, verified `n_ctx = 1,048,576` via `/props` and startup logs)

All three loaded healthy in ~4.5 s with `--fit off -ngl 99` (DFlash drafter not loaded):

| 1M config | Total GPU memory after load | Free VRAM left | Tiny prompt decode |
|---|---|---|---|
| **L2 tiered (`--hkv-l2-tokens 2048`, `f16` stage)** | **13,404 MiB** | **~2.9 GiB free** | **56.68 tok/s** |
| Stock `q4_0` KV on GPU | 15,569 MiB | ~0.7 GiB free (WDDM cliff risk) | 3.79 tok/s |
| Stock `--no-kv-offload` (`q4_0` KV in RAM) | 14,837 MiB | ~1.4 GiB free | 43.07 tok/s |

Loading 1M and answering short prompts is proven here. **Filling 1M tokens and recalling exact facts with sparse L2 is not solved** — L2 selection misses exact needles even at 24k, and 1M has ~65,536 cold blocks competing for `N/16 = 128` L2 blocks. Full cold `int8` attention (`l2_tokens=0`) needs full `O(n_ctx)` GPU staging (or `--no-kv-offload` / CPU attention), so L2 is currently the mode that keeps 1M allocation comfortably inside 16 GB VRAM.

### 3.4 True 1M load WITH full DFlash-2 + mmproj stack and 25,950-token needle test (`load1m_v2`)

Tested with all Portside DFlash-2 + mmproj flags and env vars at `-c 1048576 --fit off -ngl 99` (all verified `props_n_ctx = 1,048,576`). Prompts per config: short (166 tokens), fresh needle prompt (`prompt_n = 25,950` tokens, code `FALCON-8041` buried at line 1), cached follow-up. Code recall was verified in Glimmer's `reasoning_content` text (it used its 200/256-token generation budgets in the thinking channel, leaving final `content` empty).

| Config at true 1M | GPU used on load / peak (free left) | Short decode (wall) | 25,950-tok needle prefill / decode | Follow-up decode (wall) | `FALCON-8041` in generated text |
|---|---|---|---|---|---|
| **L2 tiered (no drafter)** | 13,183 / 13,201 MiB (**~3.0 GiB free**) | 56.42 tok/s (4.73s) | 1,422 / **50.45 tok/s** | 48.32 tok/s (3.25s) | Yes |
| **L2 tiered + DFlash-2 + mmproj** | 14,989 / 15,125 MiB (**~1.15 GiB free**) | **148.39 tok/s** (1.96s) | 1,407 / **123.87 tok/s** | **130.30 tok/s** (1.75s) | Yes |
| Stock `q4_0` KV on GPU + DFlash + mmproj | 15,592 / 15,614 MiB (**~364 MiB free — WDDM spill**) | **4.28 tok/s (64.58s wall)** | **Timed out (>90s)** | **Timed out (>90s)** | Failed to complete |
| Stock `--no-kv-offload` (RAM KV) + DFlash + mmproj | 15,822 / 15,860 MiB (**~440 MiB free — tight**) | 95.79 tok/s (3.07s) | 1,935 / 110.57 tok/s | 152.18 tok/s (1.01s) | Yes (within reasoning) |

Report: [`results/RESULTS-1m-load-v2-dflash.md`](results/RESULTS-1m-load-v2-dflash.md). Raw data: [`evidence/raw/load1m_v2_results.json`](evidence/raw/load1m_v2_results.json) and `load1mv2-*.log` server logs. All four servers released cleanly (`nvidia-smi` down to 245 MiB used at end). L2+DFlash at 1M runs **above** our measured daily Portside median (~116 tok/s) while staying off the WDDM cliff — but *deep* recall of facts buried near 1M tokens with sparse L2 still remains subject to selector misses.

### 3.5 Deep-context L2 recall (filled to ~192k non-spec / ~213k with DFlash, RAM-guarded)

Filled L2 `int8` context progressively with prompt cache reuse and greedy probes of 6 planted needles (hard guard stopping prefill if free system RAM dropped below 6 GB). Non-spec and DFlash arms both stopped safely via the guard when probe-time RAM spikes dropped free RAM below 6 GB; all RAM recovered to ~23 GB free after server exit.

| Context depth | Pass / decode mode | Exact hits on probed needles | Decode t/s | GPU VRAM used |
|---|---|---|---|---|
| 64,000 | L2 non-spec | **2/2** (`amber`, `cobalt`) | 43.6–44.0 | 12,690 MiB |
| 128,000 | L2 non-spec | **2/3** (`cobalt`, `violet` hit; `amber` swapped to `KESTREL-3917`) | 39.3–41.4 | 12,690 MiB |
| 192,000 | L2 non-spec | **3/4** milestone (`cobalt`, `violet`, `harbor` hit; repeat probes 2/4) | ~39.3–41.7 | **12,690 MiB (flat)** |
| 64,000 | L2 + DFlash-2 greedy | **2/2** | **66.7–90.7** | ~14.6 GB |
| 212,992 | L2 + DFlash-2 greedy | **3/4** (`cobalt`, `violet`, `harbor` hit) | **55.7–89.8** | ~14.75 GB |

Misses were systematic cross-code substitution on two template-identical vault-code memos (`amber` answering `violet`'s real code `KESTREL-3917`), not random gibberish — plus one borderline confabulated `VIOLET-4821` on repeat probes. **Memory finding:** GPU VRAM stayed O(1) flat, but host RAM grew ~40 KB RSS per filled context token plus multi-GB probe-time commit spikes, so on 32 GB system RAM filling all the way to 1M tokens needs the host-retention fix (or reading selected cold blocks from `.kv` via OS file cache instead of a private-heap mirror). Full details: [`results/RESULTS-deep-recall-guarded.md`](results/RESULTS-deep-recall-guarded.md).

### 3.6 Full 1,000,000-token fill on L2 `int8` after checkpoint `PARTIAL_ONLY` fix (measured)

Before this fix, filling deep context on L2 ran out of safe host RAM around ~200k tokens. Root cause found via allocation call-stack tracing: llama-server saves `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` context checkpoints (up to 32 per slot) and our `state_write`/`state_read` ignored that flag and serialized all cold records into every checkpoint, retaining multi-GB snapshots and spikes. Matching stock non-SWA convention (skip tiered non-SWA blobs on partial-only checkpoints; `seq_rm` trims after restore) fixed host RAM blow-up.

Two runs filled the full **1,000,000 tokens** at `n_ctx = 1,048,576` on L2 `int8` (`l2=2048`, `f16` stage, `l2` cold mirror on host) with **zero RAM guard stops**, **flat GPU VRAM of 12,845–12,872 MiB (~3.3 GiB free, zero WDDM spill)**, and **8.5–10 GB free host RAM left at 1M fill** (cold `.kv` ~6.54 GB on SSD). Wall time for 1M prefill + all milestone probes: **~701–713 s (~11.8 min)**.

At 1M filled with greedy probes over 8 exact needles: baseline selector recalled **3/8 verbatim** (non-spec decode dropped from ~42 t/s at 64k to ~26 t/s at 1M due to host block-scoring overhead). An experimental selector (key-bound multi-probe) reached **4/8** (rescuing a deep passkey at ~965k) but is **not** enabled in this branch — its prototype was reverted after testing to keep code minimal; raw JSONs and honest negative prototype results are in `evidence/raw/` and the full report: [`results/RESULTS-1m-fill-ram-fix-and-selector.md`](results/RESULTS-1m-fill-ram-fix-and-selector.md).

---

## 4. Full reports (`results/`)

- [`../docs/hkv-tiered-cache.md`](../docs/hkv-tiered-cache.md) — Glimmer's original design / tiered cache doc
- [`results/BASELINE-portside-espresso.md`](results/BASELINE-portside-espresso.md) — daily-driver launch config and real-turn baseline
- [`results/RESULTS-degradation-1.md`](results/RESULTS-degradation-1.md) — 4-mode cold degradation benchmark
- [`results/RESULTS-longctx-1.md`](results/RESULTS-longctx-1.md) — 64k / 124k / 150k recall and Phase-1 speed
- [`results/RESULTS-speed-2a.md`](results/RESULTS-speed-2a.md) — 2A fixed-row staging parity and speed
- [`results/RESULTS-dflash-compat.md`](results/RESULTS-dflash-compat.md) — DFlash-2 integration and #3 async readback/rollback results
- [`results/RESULTS-2b-l2.md`](results/RESULTS-2b-l2.md) — First L2 bounded VRAM tests
- [`results/RESULTS-l2v2-residuals.md`](results/RESULTS-l2v2-residuals.md) — L2 v2 fixed hot slots, residuals, and L2+DFlash rollback fix (#1)
- [`results/RESULTS-compaction-vs-tiered.md`](results/RESULTS-compaction-vs-tiered.md) — Two rounds of compaction vs tiered recall
- [`results/RESEARCH-context-systems.md`](results/RESEARCH-context-systems.md) — Related-paper analysis
- [`results/RESULTS-1m-load-and-looptest.md`](results/RESULTS-1m-load-and-looptest.md) — 1M load test and mini agent-loop rounds 1 & 2
- [`results/RESULTS-1m-load-v2-dflash.md`](results/RESULTS-1m-load-v2-dflash.md) — 1M load WITH full DFlash-2 + mmproj stack, 25,950-token needle test, and live WDDM spill cliff
- [`results/RESULTS-deep-recall-guarded.md`](results/RESULTS-deep-recall-guarded.md) — Deep-context L2 recall (192k–213k filled) and host RAM growth finding
- [`results/RESULTS-1m-fill-ram-fix-and-selector.md`](results/RESULTS-1m-fill-ram-fix-and-selector.md) — `PARTIAL_ONLY` checkpoint RAM fix, full 1M-token fill on L2, and selector experiments

---

## 5. Build & run

### Build on Windows (Visual Studio + CUDA + Ninja)

```powershell
.\hkv\scripts\configure.bat
.\hkv\scripts\build-server.bat

# Unit tests
.\build\bin\test-tiered-cache.exe
```

Optional build env vars: `HKV_VSDEVCMD` (path to `VsDevCmd.bat`), `HKV_CUDA_NVCC` (path to `nvcc.exe`). Tested with VS 18 and CUDA 13.5 on `120a-real`.

### Run a test server

```powershell
$env:HKV_MODEL = "C:\path\to\Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf"
$env:HKV_CUDA_BIN = "C:\path\to\cuda\bin\x64"   # optional if CUDA DLLs not on PATH

# Full cold int8, f16 staging, 32k context, port 8095
.\hkv\scripts\run-server.ps1 -ColdDtype int8 -StageDtype f16 -Ctx 32768

# Bounded-VRAM L2 (2048 exact cold tokens + 128 residual summary rows)
.\hkv\scripts\run-server.ps1 -ColdDtype int8 -L2Tokens 2048 -ResidualTokens 128 -Ctx 262144
```

### Benchmark harnesses (`benchmarks/`)

Environment variables used by scripts: `HKV_ROOT` (defaults to repo root inferred from script location), `HKV_MODEL` (target GGUF), `HKV_MODEL_DIR` (model/drafter folder for DFlash scripts), `HKV_CUDA_BIN` (optional CUDA DLL folder).

- `degradation_bench.py`, `stress_and_state.py` — quality, confusable codes, state save/restore
- `test_2a_speed.py`, `speed_bench_v2.py` — non-spec 2A speed and staging parity
- `test_dflash_compat.py`, `test_l2_dflash.py` — DFlash-2 compatibility and speed
- `test_l2v2.py`, `test_2b_l2.py` — L2 bounded VRAM and residuals
- `test_compaction.py`, `test_compaction_hard.py` — compaction vs tiered recall
- `test_1m_load.py` — true 1M context load-only benchmark
- `test_agent_loop.py`, `test_agent_loop_v2.py` — mini tool+gate+review loop experiments (all repo writes sandboxed under `scratch/`)

See [`PROOF.md` §4](PROOF.md#4-live-gpu-reproduction-on-your-own-machine) for run durations and expected output filenames.

---

## 6. Known limitations

- Built and tested around Glimmer 1.5's SWA layout (non-SWA layers tiered, SWA layers stock).
- Partial middle `seq_rm` and context position shifting are unsupported (clears tiered state with warning rather than returning corrupt positions). Use `--parallel 1` (multi-sequence tier storage `seq_id != 0` not implemented).
- Full cold staging uses `O(n_ctx)` GPU staging rows; only L2 (`--hkv-l2-tokens > 0`) has bounded `O(1)` GPU staging.
- Sparse L2 can miss unfetched cold blocks on exact-string queries and cause confident confabulation. Full cold (`l2_tokens=0`) `int8` had near-zero needle loss in our tests.

## Credits & license

- Built on llama.cpp (MIT license) and the moe-tier fork working state.
- `llama-tiered-cache.{h,cpp}` base cache primitive and initial integration task breakdown: **Glimmer**.
- HorizonKV concept and literature context: HorizonKV paper authors (see `results/RESEARCH-context-systems.md`).
- HorizonKV `llama_memory_tiered` graph/memory integration, 2A staging, L2 bounded working set, moment residuals, DFlash async readback/rollback compatibility, benchmarks, and evidence packaging: `bradl3y21` with OpenCode assistant sessions.
