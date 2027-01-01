# Deep Technical Design & Mechanics of HorizonKV in this Fork

This document explains *how* the integration works under the hood and *why* each measured behavior happens — the good numbers and the failure modes. For raw data and verification, see [`PROOF.md`](PROOF.md).

---

## 1. Why SWA layers stay stock and only non-SWA layers are tiered

Glimmer 1.5 has 52 layers arranged with SWA pattern 4:
- **39 sliding-window attention (SWA) layers** (`il % 4 != 0 ...` specifically every layer except `il % 4 == 3`), each with a **2,048-token sliding window**.
- **13 full-attention (global) layers**: `il % 4 == 3` -> layers `3, 7, 11, ..., 51`.

Sliding-window layers have **O(1) KV memory** with respect to context length. Even in `f16` (`2` KV heads × `128` head dim, `f16` KV for K and V), their total KV memory never exceeds roughly:
$$39 \text{ layers} \times 2 \text{ (K,V)} \times 2 \text{ kv\_heads} \times 128 \text{ dim} \times 2,048 \text{ positions} \times 2 \text{ bytes} \approx 78.4 \text{ MiB}$$
It stays that size at 32k, 150k, and 1,000k context. Offloading SWA layers to SSD would add engineering complexity and transfer overhead for **zero** long-context memory benefit. So the 39 SWA layers keep a completely stock `llama_kv_cache` (`kv_swa` in the hybrid ISWA memory wrapper), with standard masks, Hadamard rotations if configured, and `cache-type-k-swa f16` settings.

Only the 13 global layers grow linearly with context. Their KV size is `13 × 2 (K,V) × 2 kv_heads × 128 dim = 6,656` scalar values per token:
- In `f16` (2 bytes/value): **13,312 bytes/token** -> at 1,048,576 tokens = **13.0 GiB** of VRAM (impossible next to 12.9 GiB of weights on a 16 GB card).
- In `q4_0` (~4.5 bits/value including block scales): ~**3,744 bytes/token** -> at 1M tokens ~**3.65 GiB** (allocatable on GPU, as our 1M load test confirmed, but pushes total GPU memory to ~15.2 GiB with no headroom for desktop apps).
- In our `int8` host cold mirror (1 byte/value + fp16 row scale): roughly **~6.8 GB of host system RAM** at 1M tokens (of 32 GB installed), with **0 bytes of unbounded cold KV on GPU**.

`llama_memory_tiered` plugs into llama.cpp's memory abstraction (`llama_memory_i`) as the non-SWA branch when `--hkv-tiered` is enabled (`create_memory_attn` in `src/llama-model.cpp`). If the flag is not passed, the model constructs the exact same stock memory objects as before.

---

## 2. The three host tiers per non-SWA layer (`llama_tiered_cache`)

Glimmer's cache primitive (`src/llama-tiered-cache.{h,cpp}`) splits each tiered layer's K/V stream into three contiguous logical segments:

1. **Attention sinks (`sink_n`, default 4 tokens).**
   Early tokens in transformer contexts attract disproportionately large attention weights because softmax must distribute probability mass even when a query token does not semantically match any context token. Pinning the first few tokens prevents the well-known "evict token 0 -> attention entropy explodes / perplexity spikes" failure of naive FIFO KV eviction. Sinks never move and never spill.

2. **Hot ring (`hot_window`, default 512 tokens).**
   The most recent tokens stay unquantized (or in cache dtype on GPU) and are appended to per-layer host buffers. When a new token enters the hot ring and pushes its capacity past `hot_window`, the **oldest hot token is evicted into the cold archive**. Because eviction only ever removes the *oldest* surviving token, cold records are strictly ordered by original token position and appended sequentially.

3. **Cold archive (SSD `.kv` file + host RAM mirror in on-disk format).**
   Each evicted token's K and V vectors are quantized (or stored raw) into fixed-format records and appended sequentially to a per-layer `.kv` file on disk. Crucially, we also maintain a **host RAM mirror (`cold_ram_`) in the exact same quantized byte format as the `.kv` file**:
   - Why mirror in RAM at all if it's already on SSD? Because L2 block scoring and full-staging cold dequantization touch thousands of cold tokens per step; random/block reads from SSD would add milliseconds to tens of milliseconds per token. Reading from host RAM takes microseconds-to-low-milliseconds.
   - Why store the mirror in *quantized* form instead of dequantized f16? So RAM usage stays ~`int8`-sized (~7 GB per 1M tokens instead of ~13 GB f16), and dequantization is deterministic and bit-identical to what would be read back from `.kv`. Cold records never requantize more than once.

### Position-indexed immutable identity

Cold records sit at fixed cold indices `0, 1, ..., cold_n - 1`, with original logical token positions recorded alongside them (`cold_pos_begin()` etc.). `truncate` (`seq_rm` tail cut) drops cold records past the cut position but keeps every surviving cold record **bit-identical** (never requantized or shifted). This property is what makes caching block means and resident GPU slots valid across rollbacks.

### Operations intentionally unsupported

- **Partial (middle) range deletion** `[p0, p1)` and **context shifting** (`seq_add` / shifting positions): clearing tiered state with a warning rather than silently returning wrong positions (`get_can_shift() = false`). Partial middle deletion in a disk-append archive would require compaction/holes in the cold log; tail truncation covers all DFlash speculative rollbacks.
- **Multi-sequence tiered storage (`seq_id != 0`) and cross-sequence `seq_cp`**: benchmarks run `--parallel 1`.
- **Draft KV sharing (`mem_other`)**: the DFlash draft model keeps its own stock KV cache.

---

## 3. Keeping stock FlashAttention: staging tensors + causal mask

We deliberately did **not** write a custom paged-attention CUDA kernel. Instead, each tiered layer exposes standard GGML tensors `k_stage` and `v_stage` to `ggml_flash_attn_ext` (or non-FA graph path if disabled). This decision is why `fp16` cold staging achieved **0.00000 probability difference and byte-identical greedy outputs** against stock `f16` KV: at compute time, FlashAttention is looking at real `f16` K/V rows in normal position order, with a normal causal additive `0` / `-inf` mask. All of the tiering happens *before* FlashAttention runs (gather/upload) and *after* it runs (readback/append).

### 3.1 Full-staging layout (`--hkv-l2-tokens 0`, default tiered)

- GPU staging capacity is `n_stage = GGML_PAD(n_ctx_seq, 256)` rows — so full staging's VRAM grows linearly with configured context length (we reduced dtype footprint with `--hkv-stage-dtype cache`, e.g. `q4_0` staging, but row count still scales with `n_ctx`).
- Rows are laid out **sorted by logical token position**: `[sinks][cold records in order][hot tokens sorted by position]`.
  - Why sort hot tokens by position instead of physical ring order? A ring buffer wraps modulo its capacity: physically slot 0 may hold position 900 while slot 1 holds position 401. Concatenating physical ring order would interleave new and old tokens in the row dimension, breaking causal masks (`kpos[row] <= qpos`) and RoPE-relative locality. Sorting by position restores strict monotonic position order across the staging rows.
- New tokens for the current ubatch are **written directly on GPU during graph compute** via `ggml_set_rows` (`cpy_k`/`cpy_v`) into their destination staging rows (given by `self_k_idxs` / `self_v_idxs`). This is important: graph compute produces fresh RoPE-rotated `k_cur` and raw `v_cur` tensors on GPU. Rather than copying those from GPU to CPU and back to GPU before attention, `ggml_set_rows` scatters them straight into the right staging rows so FlashAttention can run immediately in the same graph.
- After graph compute finishes, `post_ubatch` (`post_ubatch_append` in `llama-memory-tiered.cpp`) copies those newly computed K/V rows from staging **back to host** and appends them into `llama_tiered_cache` (entering hot ring, spilling oldest hot to cold). So every token's K/V is computed **once**, on GPU, against the model's real weights, and then archived — never recomputed.

### 3.2 Why 2A (incremental fixed-row staging) was ~100x faster than Phase 1

In Phase 1 (full correctness-first gather), `set_input` re-read all sinks + all cold records from the host mirror, dequantized all `int8` cold records back to `f16` on CPU, and uploaded the whole `[sinks][cold][hot]` array over PCIe into `k_stage`/`v_stage` on **every decode step**:
- At 150k tokens across 13 layers, that is ~150k × 13 × 512 values × 2 bytes ≈ **2 GB of host-to-device copies per generated token**, plus ~2 billion bytes of CPU-side `int8` dequantization work per token.
- Measured result in `longctx_results.json`: **0.22–0.54 tok/s decode** and prefill wall times of 171–750 seconds (many minutes for a single cold 150k prompt).

In **2A**, staging rows for tokens already resident on GPU are tracked (`row_hot_valid`, `synced_cold_n`, `synced_sinks_n`). Cold records are immutable once archived, so a cold record's staging row only needs to be uploaded **once** (on spill or initial load), and hot slots only update when their occupant token changes. Incremental cold sync appends new cold records without touching older rows. Result: decode jumped to **~45 tok/s at 64k, ~35–36 tok/s at 150k** in `speed_bench_v2.json` (~98% of matched non-spec stock KV decode speed), and **~52.8–52.9 tok/s** in fresh-cache 28k runs (`2a_speed_results.json`).

A subtle bug we hit and fixed during 2A: a counter/validity mismatch made rows look "not synced" even though they were on GPU, which fell back to issuing **thousands of single-row `ggml_backend_tensor_set` micro-calls per step**. Each `tensor_set` has fixed driver submission overhead (~5–20 µs), so thousands of them cost tens of milliseconds per token. Fixing row bookkeeping restored bulk contiguous transfers and brought speed to ~98% of stock non-spec decode.

---

## 4. Pipelined async readback and rollback filtering (#3: why DFlash jumped from ~74 to 186 tok/s)

### 4.1 How DFlash uses the target cache

DFlash-2 runs a small draft model (`1.63 GB` NVFP4 Lean) that proposes up to `n-max` (15) candidate tokens. The target model (Espresso, on our tiered cache) verifies all candidates in **one batched forward pass**, accepts the matching prefix, and calls `seq_rm(seq_id, keep_pos, -1)` to discard the rejected suffix positions from the target KV cache.

Consequently, a single user turn issues many small ubatches and many `seq_rm` rollbacks. Anything that serializes GPU compute or touches SSD on each micro-step gets multiplied by that turn structure.

### 4.2 Three bottlenecks and the three fixes

1. **Blocking per-ubatch readback (`post_ubatch_append`)**
   - *Before:* reading back new K/V rows from GPU staging into host cache synchronized the GPU stream immediately after every ubatch compute. That drains the CUDA pipeline: the CPU cannot enqueue the next verification graph while the previous one is still running.
   - *After:* we implemented a 4-slot pipelined readback ring (`ReadSlot` in `llama-memory-tiered.h`):
     - Each `ReadSlot` owns preallocated host byte buffers (`kbuf`, `vbuf`) and per-backend event objects (`ggml_backend_event_t`).
     - After `graph_compute` enqueues graph execution, readback copies are enqueued asynchronously and an event is recorded on the backend — **CPU does not wait on the event right there**.
     - The slot enters `inflight_` FIFO queue. Only when **4 slots are already in flight** (`inflight_.size() >= 4`) do we retire (`drain_front_slot()`) and synchronize on the *oldest* slot — work that the GPU finished several ubatches ago.
     - A non-blocking helper (`drain_pending_to_cache(leave_inflight)`) drains only older already-completed slots so host cache append work is spread across steps without stalling on the newest ubatch.
     - Current ubatch rows stay available for immediate subsequent queries in the same graph because graph compute reads from `k_stage`/`v_stage` on GPU anyway — the readback is only for archiving future steps and cold spills.

2. **Whole-file `.kv` rewrite on `truncate`**
   - *Before:* `llama_tiered_cache::truncate(new_cold_n)` rewrote the entire `.kv` archive file to disk whenever `truncate` was called — even when `keep_pos` only cut recent **hot ring** tokens and `cold_n` never changed. With multi-hundred-MB cold files and several rollbacks per DFlash turn, this caused constant SSD write bursts.
   - *After:* if `cold_n` is unchanged by truncation (all surviving cold records `< new_cold_n` are immutable and already correctly on disk and in the RAM mirror), **skip the `.kv` rewrite entirely**. Only shrink/write when cold records are actually removed, and surviving bytes never move.

3. **Over-broad rollback drain**
   - *Before:* pending in-flight readbacks that belonged to soon-to-be-rejected draft positions were being drained into the host cache before or during `seq_rm`, leaving ghost hot records above `keep_pos` (or having to be rolled back messily).
   - *After:* `filter_drain_before_rm(keep_pos)` synchronizes pending readback events and appends **only records with position `< keep_pos`** to host cache. Rejected draft tokens are discarded cleanly before entering host cache, and their hot/GPU slots free immediately.

### 4.3 What the numbers actually show (including draft acceptance)

From our committed post-#3 run (`dflash_compat_results.json` + `print_timing` in server logs):

- Long prompt (`long_q1`, 26,095 tokens): **186.27 tok/s** tiered vs **235.29 tok/s** stock DFlash in the same session (79.2%), prefill **1,774.91** vs **2,252.81 tok/s** (78.8%). Across repeated runs with different cache state, long-prompt tiered DFlash decode landed in the **167–186 tok/s** band.
- Follow-up (`long_q2_reuse`): **276.57 tok/s** tiered vs **285.83 tok/s** stock (**96.8%** — essentially parity).
- Short prompt: **163.57 tok/s** tiered vs **156.28 tok/s** stock (tiered slightly higher here — explained by draft acceptance below).

**Why isn't tiered `long_q1` at 100% of stock DFlash? Look at draft acceptance in the raw logs:**
- Stock `long_q1`: `draft acceptance = 0.45646`, `mean len = 7.65` (7.65 tokens accepted per verification pass on average).
- Tiered `long_q1`: `draft acceptance = 0.35095`, `mean len = 6.03`.

Tiered `int8` cold K/V + `f16` staging differ slightly in floating-point numerics from stock `q4_0` global KV. Because speculative decoding accepts draft tokens only where they match target greedy/probabilistic choices, even small probability differences on branch tokens shift how many draft tokens get accepted. When mean accepted length drops from `7.65` to `6.03` (~21% fewer tokens per forward pass), throughput drops proportionally even though the memory machinery itself is fast. On `long_q2_reuse`, tiered acceptance (`0.52239`) actually exceeded stock (`0.50481`), and tiered hit **96.8%** of stock speed (and on short prompt tiered beat stock). That's an important reminder: in speculative decoding, tok/s = (tokens accepted per step) / (seconds per step) — you must check both terms before blaming KV retrieval overhead.

---

## 5. L2 bounded working set (`--hkv-l2-tokens N`): architecture and slot management

Full staging still allocates `O(n_ctx)` GPU rows. On a 16 GB GPU running a ~12.9 GiB model at 256k–1M context, `O(n_ctx)` staging either doesn't fit in `f16` or pushes total VRAM toward the Windows WDDM paging cliff.

**L2 mode replaces `O(n_ctx)` GPU staging with a fixed budget independent of `n_ctx`:**
$$n_{\text{stage}} = \operatorname{GGML\_PAD}\big(\text{res\_base} + R,\; 64\big)$$
containing only:
- `hkv_sink` sink rows (pinned),
- a fixed array of **hot slots** (`l2_hot_slots` / `hot_span` >= `hot_window` and >= `n_ubatch`),
- `n_l2_blocks = N / L2_BLOCK` blocks of exact cold tokens (`L2_BLOCK = 16` tokens per block -> `N = 2,048` gives 128 blocks = 2,048 exact cold tokens on GPU),
- `R` residual summary rows (`--hkv-residual-tokens R`), one virtual row per selected residual block.

Because the 13 non-SWA layers are tiered together, **all 13 layers share one common set of selected cold block indices** (`l2_slot_block` and `res_slot_block` on the host context, and identical row indices on each layer's `k_stage`/`v_stage`). That keeps `llm_graph_input_attn_tiered` simple: one mask and one row mapping for the non-SWA branch, with per-layer `k_stage`/`v_stage` tensor contents differing naturally per layer's own K/V vectors.

### 5.1 Block scoring, hysteresis, and refresh cadence

- Every full block of 16 cold tokens has a cached mean K vector $\mu_b$ and mean V vector $\nu_b$ computed once from dequantized cold records (`block_mean_k` / `block_mean_v` cached per layer, and `cached_mean_blocks` tracks how many blocks are already cached — only newly formed blocks are averaged on later steps).
- A **query proxy** is formed on the host from recent hot K vectors (mean of last ~16 hot keys — cheap, but a weak proxy for deep queries; more on this limitation below).
- Blocks are scored against the query proxy and ranked. Small hysteresis bonuses (`+0.06` for blocks already resident in L2 exact slots, `+0.03` for blocks already in residual slots) are added to scores to **reduce slot churn** between refreshes.
- Refresh runs **every 4 steps** (or after reset/incremental trigger), not necessarily every single micro-token, keeping host scoring overhead low.
- Selection splits cleanly:
  - Top-ranked untaken blocks up to `n_l2_blocks` -> `pick_l2` (exact rows on GPU).
  - Next untaken blocks up to `n_res_rows` -> `pick_res` (moment residual summary rows).
  - **Disjointness matters:** `taken[b]` guarantees a block chosen for exact L2 attention is *not also* represented by a residual row — otherwise its tokens would get counted twice in the softmax denominator!
- **`place_preserve` placement + slot upload markers:**
  - New slot assignments preserve existing placements wherever possible (`place_preserve(l2_slot_block, pick_l2, ...)` keeps block `b` in slot `s` if `b` is still selected, putting newcomers only in freed slots).
  - Each layer records `l2_gpu_slot_block[s]` = which cold block is *already physically uploaded* into GPU slot `s`. If `l2_slot_block[s] == l2_gpu_slot_block[s]`, **zero GPU upload happens** for that block. Only newly placed blocks get their 16 cold records dequantized and uploaded.

### 5.2 Fixed modulo GPU hot slots

Hot tokens are mapped to fixed positions in the hot staging span (`hot_slot_pos[j]` records logical position `p` of hot slot `j`, with modulo assignment), and `ggml_set_rows` writes new ubatch `k_cur`/`v_cur` directly into those fixed hot slots during graph compute. Host tracks `row_hot_valid` flags per slot so hot rows that still hold the same valid position are not re-uploaded from CPU.

### 5.3 The L2 rollback bug and why fixing it gave a 6.3x–9.1x DFlash speedup

On tail rollback (`seq_rm(seq, keep_pos, -1)`), our original `rewind_staging_tracking(keep_pos)` called `reset_l2_tracking()` unconditionally. That one call wiped three expensive caches on **every speculative rejection**:
1. `l2_initialized` -> forced full re-initialization on the next step.
2. `l2_gpu_slot_block` and `res_gpu_block` -> forgot that ~128 blocks (2,048 rows) per layer were **already sitting in VRAM**, forcing re-dequantize + re-upload of all L2 rows across all 13 layers on every rollback.
3. `block_mean_k` / `block_mean_v` (`cached_mean_blocks = 0`) -> forgot that block means of immutable cold records were already computed, forcing the CPU to **dequantize and average all ~24,000 cold tokens per layer from scratch on every rollback**.

Fix (`rewind_staging_tracking` L2 branch):
- Keep `l2_initialized = true` and keep `block_mean_k`/`block_mean_v` caches — surviving cold records are immutable so their means are still exact.
- Compute surviving cold length `new_cold_n`. Clear `l2_slot_block[s]` / `l2_gpu_slot_block[s]` **only** for slots holding a block index `b` with `b * 16 >= new_cold_n` (blocks that no longer exist). Resident surviving blocks keep their `l2_gpu_slot_block` marker so they are **not re-uploaded**.
- Same rule for residual rows (`res_slot_block` and `res_gpu_block` cleared only when `b * 16 >= new_cold_n`).
- Clear hot slot flags only where `hot_slot_pos[j] >= keep_pos`; leave surviving hot GPU slots untouched.
- Set `l2_step_counter = 0` so next step runs a cheap refresh using preserved state.

Result (`test_l2_dflash.py` before vs after, saved in `l2_dflash_results.json`):
- `long_q1` decode: **19.1 -> 120.49 tok/s** (6.3x), prefill **1,078 -> 1,419 tok/s**.
- `follow` decode: **11.3 -> 102.86 tok/s** (9.1x; wall time 11.81s -> 1.93s).
- Short prompt (little/no cold spill): already **105–158 tok/s** before and after — proving the slowdown was **CPU rebuild work on rollback**, not FlashAttention over 3k rows (attention over ~3k rows is trivially fast for a GPU).

---

## 6. Moment residuals: exact softmax math and Jensen's inequality

### 6.1 What a residual row computes

Suppose cold block $b$ has $n_b$ tokens ($n_b = 16$ for full blocks) with keys $k_1, \dots, k_{n_b}$ and values $v_1, \dots, v_{n_b}$. In exact attention, given a query vector $q$, this block contributes to the softmax numerator and denominator:

$$Z_b^{\text{exact}} = \sum_{i=1}^{n_b} e^{q^\top k_i}, \qquad N_b^{\text{exact}} = \sum_{i=1}^{n_b} e^{q^\top k_i} v_i.$$

A moment residual row replaces those $n_b$ keys/values with **one** virtual row whose key is the block mean $\mu_b = \frac{1}{n_b}\sum_i k_i$ and whose value is the mean value $\nu_b = \frac{1}{n_b}\sum_i v_i$, and adds **mask bias $\ln(n_b)$** to its attention logit before softmax.

In llama.cpp's FlashAttention, `attn_mask` is an additive logit bias tensor (`frow[j]` in `prepare_l2_inputs`). So for residual row `j` (which has no single token position `kpos` and instead gets `vbias[j] = log(n_b)` in our code), its unnormalized softmax weight is:

$$w_b^{\text{res}} = e^{\,q^\top \mu_b + \ln n_b} = n_b \cdot e^{\,q^\top \mu_b},$$

and it contributes `w_b_res * nu_b` to the weighted value sum, sharing the same softmax denominator as all other rows.

Notice two properties:
- **Scale correctness:** a block of 16 tokens gets total unnormalized weight multiplied by `n_b = 16` (`ln(16)` bias). Without `+ln(n_b)`, a 16-token block would get the weight of only *1* token — under-counting background mass by 16x.
- **Value approximation:** multiplying weight `n_b * exp(q·mu_b)` by mean value `nu_b` is exactly the right expression *if* all keys in the block were equal to `mu_b`.

### 6.2 Why Jensen's inequality limits residuals on sharp needles

Because $\exp(x)$ is strictly convex, Jensen's inequality gives for any query $q$:

$$\frac{1}{n_b}\sum_{i=1}^{n_b} e^{q^\top k_i} \;\ge\; e^{\,q^\top \left(\frac{1}{n_b}\sum_i k_i\right)} = e^{\,q^\top \mu_b}.$$

Multiplying by $n_b$:

$$Z_b^{\text{exact}} = \sum_{i=1}^{n_b} e^{q^\top k_i} \;\ge\; n_b\, e^{q^\top \mu_b} = Z_b^{\text{res}}.$$

**A mean-key residual row is a guaranteed lower bound on a block's true attention mass** (equality holds only if every key in the block has the *same* dot product with $q$ — i.e., no standout key at all).

Let's put concrete numbers on what that means for a single needle inside 16 tokens. Suppose 15 filler tokens have logit $q^\top k_{\text{filler}} = 0$ and 1 needle token has a sharp matching logit $q^\top k_{\text{needle}} = 5$ (an advantage of $e^5 \approx 148.4$ over filler):
- True block mass: $Z_b^{\text{exact}} \approx 15 \cdot 1 + 1 \cdot 148.4 = 163.4$.
- Mean key logit (assuming filler keys roughly cancel in direction relative to $q$): $q^\top \mu_b \approx \frac{1 \cdot 5 + 15 \cdot 0}{16} \approx 0.3125$.
- Residual row mass: $Z_b^{\text{res}} = 16 \cdot e^{0.3125} \approx 16 \cdot 1.367 = 21.87$.

The residual row gives the block **only 21.9 units of attention mass when the block's true mass is 163.4 — underestimating it by ~7.5x**. A sharp needle's key direction is also washed out in the average vector $\mu_b$, further lowering $q^\top \mu_b$. Mean-value residuals are great at approximating **smooth, diffuse context** (many similar keys — near-equality in Jensen) and poor at rescuing **one sparse high-contrast needle key** (huge variance in logits — large Jensen gap).

Our measured numbers (`l2v2_results.json`) demonstrate exactly this dichotomy:
- Background/fuzzy probes improved substantially when 128 residual rows were added:
  - `violet` JS divergence vs `ref_full` dropped from **0.3648 -> 0.1093** nats.
  - `reactor` JS divergence dropped from **0.1077 -> 0.0498** nats.
  - `delta` stayed low (**0.0902 -> 0.0899**).
- The missed needle `amber` (`FALCON-8041`) did **not** recover:
  - JS divergence actually edged slightly up: **0.3422 -> 0.3561** nats.
  - Model answers: `AMBER-7741` (`res=0`) and `AMBER-4821` (`res=128`) instead of `FALCON-8041`.

Why didn't `amber` get selected into exact L2 either? Because block selection itself used a query proxy derived from **mean of recent hot keys** (positions near ~23.5k in a 24k prompt, far from the needle at ~3% depth). If the query text asks about "vault access code for project amber", the *ideal* retrieval query vector is the model's **actual query `q` vector at the current query token** (as Quest / SparQ / NSA-style retrieval approximates), or better yet precomputed **min/max key bounds per block** (Quest-style bound: for a query $q$, an upper bound on attention logits within block $b$ is $\sum_d \max(q_d k^{\min}_{b,d}, q_d k^{\max}_{b,d})$). Neither requires a learned indexer and both are far stronger than scoring blocks by recent hot K averages.

### 6.3 Why `int8` full-cold attention preserves needles while L2 dropping does not

This is the cleanest conceptual result of the whole project:
- With **full-cold `int8` (`--hkv-l2-tokens 0`)**, **every cold token still gets an individual exact K vector and V row on GPU during attention**. Quantizing K to `int8` (with a per-vector scale) perturbs $k_i$ slightly ($k'_i = k_i + \epsilon_i$ with small $\|\epsilon_i\|$), which perturbs the logit $q^\top k_i$ by a tiny amount — but the needle's logit is still **present** and still wins softmax.
  - Measured: `int8` cold had 4/4 exact needles at 64k, 124k, and 150k, and at 28k `amber` `p_expected = 0.839583` vs `0.842724` on `f16` — a tiny **0.31%** absolute probability change (compared to **9.88%** for stock `q4_0` KV).
- With **sparse L2**, an unselected cold block isn't quantized — it is **absent** from the mask (`-inf`). Setting logit to $-\infty$ is infinite logit error on that block, and the model was never trained to abstain ("I don't know") when attention over a missing key feels missing. Instead, LLMs exhibit **schema-based confabulation**: `AMBER-7741` is a *plausible format-preserving string* conditioned on `"amber"` and prior codes in context, produced with high confidence because the exact anchor token `FALCON` never entered attention.

This is also why sparse retrieval behaves differently from **MoE (Mixture-of-Experts)** routing:
- An MoE router $W_g h$ is **trained jointly** with its experts via gradient descent, so the model learns redundancy and robustness to routing approximation; sending a token to the 2nd-best expert usually still yields sensible features.
- Bolted-on sparse KV retrieval is a **training-free heuristic on a frozen model** trained with dense attention. It must fetch the *right* block with near-100% precision on exact-fact queries, or accept occasional confident string hallucinations on missing facts. Research models like DeepSeek NSA / DSA (Lightning Indexer) / Qwen QSA close this gap with learned indexers or native sparse training — outside what bolt-on runtime tiering can achieve without fine-tuning.

---

## 7. Speculative decoding and memory state integration points

- **Draft context exclusion (`common/speculative.cpp`):** we set `result.hkv_tiered = false` for the draft model parameters so the DFlash draft context allocates its normal fast KV cache. Tiering only applies to the target model's non-SWA layers.
- **`seq_rm` and `state` hooks in `llama-memory-tiered.cpp`:**
  - Tail removal `seq_rm(seq_id, p0, -1)` computes `keep_pos = p0`, calls `filter_drain_before_rm(keep_pos)` so in-flight readbacks append only `< keep_pos`, truncates each layer's `llama_tiered_cache` (`truncate` keeping bit-identical surviving cold records and avoiding `.kv` rewrite when `cold_n` unchanged), and calls `rewind_staging_tracking(keep_pos)` to invalidate only cut GPU slots.
  - `clear()` clears SWA KV and all tiered caches (removing their `.kv` files).
  - `state_write` / `state_read` serialize SWA cache plus tiered counters, sinks, hot ring, and cold records (rewriting `.kv` files on restore) — tested live by wiping and restoring a slot with greedy `"FALCON-8041"` reproduced and ~438 MB exact byte count round-trip (`stress_and_state_results.json`).
- **Post-ubatch hook location:** in `llama-context.cpp` `process_ubatch`, the tiered post-step hook runs right after `graph_compute` (not on graph build), so it only archives K/V for ubatches that actually executed.

---

## 8. Windows WDDM and why flat VRAM matters on a 16 GB card

Windows uses the **WDDM** driver model: GPU memory allocations are pageable and can spill into shared system RAM (over PCIe) when physical VRAM is exhausted. On a 16,303 MiB RTX 5080:
- Windows Desktop Window Manager (DWM), OpenCode UI/browser, Discord, etc. already consume **~0.9–1.1 GiB** of VRAM at idle (recorded in our JSONs as `idle_mib = 1081.0` or `idle_gpu_mib = 1085.0` before tests; `868 MiB` once desktop apps were quieter).
- Model weights alone are ~12.9 GiB. Adding ~15.2 GiB total GPU allocation leaves only ~0.7 GiB of physical headroom.
- When allocations push past physical VRAM, WDDM starts paging KV/compute buffers to system RAM. Decode throughput collapses non-linearly — not from 120 to 100 tok/s, but to 20–37 tok/s or single digits. In our 1M load test, stock full-GPU `q4_0` at 1M loaded with 15,569 MiB total GPU used (`~0.7 GiB` free) and measured **3.79 tok/s** on a tiny prompt (`tiny_wall_s = 46.21s` total), versus L2 at **13,404 MiB** used (`~2.9 GiB` free) measuring **56.68 tok/s** on the same tiny prompt.

L2's bounded GPU working set guarantees that increasing `-c` (e.g. from 32k to 262k to 1M) does **not** increase GPU staging VRAM — keeping the server off that WDDM cliff on short-to-medium conversations too.

---

## 9. Mental models (and where they break)

Two analogies help build intuition, as long as we know their limits:

1. **Bookshelf / MoE analogy:** keeping the whole library open on your desk is bandwidth-impossible; keeping a small desk shelf plus a catalog of the stacks is how humans and retrieval systems work. The difference between MoE and KV retrieval is *who trained the librarian*: MoE's librarian (router) was trained jointly with the experts; our L2 librarian is an untrained heuristic choosing from book-cover averages (16-token mean K). At 1M tokens (~62,500 blocks of 16), a 2,048-slot desk holds **~3.3% of cold tokens (2048 / 1,048,576)** — or counting blocks, 128 out of 65,536 blocks = **0.195%** of blocks — so heuristic book selection has to be very sharp to find the exact ledger page on demand.
2. **Human episodic memory analogy:**
   - Working memory (~4 active chunks) = sinks + hot window + small L2 shelf.
   - Hippocampal fast buffer vs cortical consolidation = hot RAM ring -> cold RAM/SSD archive.
   - Cue-dependent retrieval = query-based block selection: memory traces can still exist on SSD even when a weak retrieval cue fails to surface them (that's why a missed L2 needle isn't "deleted" — it was never fetched into working attention).
   - Consolidation into semantic gist = compaction: human memory famously keeps gist and reconstructs details; when exact details are missing, humans confabulate confidently (eyewitness memory research) and frozen LLMs do the exact same thing (`TKN-NITR-1097` -> `ID-NITR-3401`, `FALCON-8041` -> `AMBER-7741`).

---

## 10. Where the next real gains would come from (roadmap, not implemented claims)

1. **Query-aware block scoring:** compute selection scores using the model's real per-layer query vectors `q` for the current ubatch (projected into K space) or Quest-style per-block `min(K)` / `max(K)` logit upper bounds stored in GPU/RAM alongside cold data — replacing the mean-of-last-16-hot-K proxy. That directly targets L2's `amber` miss.
2. **GPU-resident scoring tensors:** move block mean / min-max scoring to a tiny batched CUDA matmul over 65k × 256 dims (~33 MB fp16 for all blocks at 1M) so selection for 65k blocks takes microseconds instead of tens of ms of single-core CPU loops. Also parallelize host mean-cache computation across threads/SIMD.
3. **Keep L2's non-DFlash speed at parity with 2A:** L2 non-spec decode (~45 tok/s) and non-spec loop turns (152s wall in agent-loop v2 vs 20s stock) show host L2 selection/refresh work still costs real time outside DFlash; vectorizing + reducing refresh frequency without losing recall is the lever.
4. **Hybrid compaction + tiered cold:** compact bulky irrelevant logs (proven best for gist and disk state in our agent-loop and Portside hypotheses) while preserving tiered cold KV for exact identifiers — and verify exact strings via tool reads on disk whenever files hold ground truth.
