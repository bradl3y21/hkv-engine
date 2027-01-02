# Context & Memory Research — Round 4 (2027-01-02)

Focus of this round: (1) training-free methods measured on **multi-key NIAH** (our exact multi-needle failure mode, not single-needle), (2) RoPE frequency-subspace scoring and GPU-resident compressed K indexes, (3) **when NOT to evict at all** (capacity-bound safety gating), (4) attention-OOD vector retrieval and multi-hop PageRank importance, and (5) fresh agent-memory results — sleep-time compute / "dreaming" and verbatim vs summary storage (Anthropic Nov 2026 research).

---

## 1. L2 / KV-selection findings

### 1.1 ManifoldKV — geometric outlier scoring finds a *different* set of important tokens than attention-based scoring
**"ManifoldKV: Training-Free KV Cache Compression via Euclidean Outlier Detection"**
Datta et al., ICML 2026 (arXiv:2602.08343). https://arxiv.org/abs/2602.08343

- **Score:** `s_i = ||k_i - mu||_2` (Euclidean distance of key `k_i` from mean key centroid `mu`), no query vector required. Cosine distance from centroid (`1 - cos(k_i, mu)`, used by KeyDiff) normalizes away magnitude and misses "radial magnitude outliers" (`k_o = alpha * mu`, `alpha >> 1`, which has cosine similarity 1 to the centroid and gets evicted by cosine-based scorers).
- **Multi-key NIAH win:** on RULER 3-key NIAH at 50% compression, ManifoldKV hits **92.4% vs KeyDiff's 77.0% (+15.4 points)** by avoiding "directional collisions" where similarly-directed tokens of different magnitudes get conflated. Overall RULER at 4K–16K with 20% compression: **95.7% vs SnapKV's 84.0% (+11.7 pts)** inside the AdaKV framework.
- **Crucial complementarity evidence (App. G):** ManifoldKV scores correlate with attention scores at **Pearson r = 0.06, Spearman rho = 0.08 — near zero!** At 20% retention, ManifoldKV and attention-based top-k overlap on only **45%** of selected tokens: 18% ManifoldKV-only (rare entities, names, numbers, technical terms — geometric outliers attention proxies miss), 22% attention-only. **Unioning a query-attention score set with a geometric-outlier set covers far more ground than either alone.**
- **Centroid dilution past ~32k–48k and windowed fix:** a single global centroid over long multi-topic contexts becomes a meaningless "grand mean" and collapses accuracy (64k: global L2 = **35.2%**). Computing **local centroids per non-overlapping sliding window of ~4K tokens** recovers 64k accuracy to **84.3% (+49.1 pts)** vs KeyDiff 81.1% (4K window beats 8K/16K/2K windows).

**Concrete L2 application (`windowed K-outlier` slot reservation):**
- In our tiered cache, `block_mean_k` computation already dequantizes cold K incrementally once per new cold block. Alongside `block_mean_k`, compute and cache **per-block local-outlier score**: `outlier[b] = max_{j in block} ||k_j - mu_window||_2` where `mu_window` is the mean K over the ~4,096-token window containing block `b` (256 blocks). Cost: one linear pass over cold K once per context, cached forever (`outlier` array = `full_blocks` floats, <250 KB).
- Reserve a fraction of L2 slots (say **20–30%**) for top outlier-scored blocks not already picked by query/K-similarity selection, and fill the rest with query/K selection (combining two near-uncorrelated selectors). Zero query dependence means outliers can be selected **once and held**, making rare codes available even before knowing exact phrasing.

### 1.2 FASA — RoPE frequency-chunk subspace scoring, and a GPU-resident compressed K index idea
**"FASA: Frequency-Aware Sparse Attention"**
Wang et al., ICLR 2026 (arXiv:2602.03152). https://arxiv.org/html/2602.03152v3

- **RoPE frequency chunks (FCs)** are 2D pairs `(2i, 2i+1)` rotated together by angle `m * theta_i`. High-frequency FCs (low indices) primarily encode **position / recency / attention-sink structure**; low-frequency FCs carry **semantics and long-range context**.
- **Functional sparsity:** a tiny subset of FCs ("dominant FCs") accounts for contextual selection. Dominant FCs with Contextual Agreement (CA) > 0.4 are only **~0.5–0.8% of all FCs** (~90% of FCs have CA < 0.15), and CA maps are **task-invariant** (>70% overlap across tasks, calibrated on **a single Qasper sample**). Keeping **16 of 64 FCs (25% of channels)** reproduces attention ranking far better than full-mean or SnapKV: compound CA at budget 64 = **55.3% vs SnapKV 37.9% / StreamingLLM 34.4%**; scores from dominant FCs classify top-20% full-attention tokens at **~81% accuracy vs ~4.5% for non-dominant FCs**.
- **Why SparQ's heuristic is weak:** SparQ picks dimensions with high `|q|` magnitude *per query*. FASA shows this heuristic **collapses at tight budgets (256 tokens)** on LongBench and must be recomputed per query. Calibrated CA-based FC selection is static per layer/head and beats it.
- **Two design laws (App. D.2):**
  1. **Never split 2D RoPE pairs when selecting dimensions** — selecting individual scalar dims instead of FC pairs causes catastrophic failure ("disrupting pairs severs the positional encoding"). Use whole `(2i, 2i+1)` pairs.
  2. **Subspace proxy scores are for *ranking/selection only*, never as substitute attention weights** — feeding them as softmax attention weights causes catastrophic degradation. Our L2 architecture already obeys this law: we only use scores to *select* full blocks and run **exact f16 K/V attention** on fetched rows (unlike pure attention-approximation methods).

**Big architectural idea for L2 on a 16 GB GPU — GPU-resident dominant-FC K index ("FASA-M meets L2"):**
- FASA-M keeps only the **dominant K subspace** (`d_dom = 2*F` dims, e.g., F=16 pairs -> 32 dims per KV group = 64 dims per token per layer) for **all** cold tokens on GPU and offloads the rest.
- At 1M cold tokens on Glimmer's 13 tiered layers (2 KV heads/group, 32 dims/group = 64 dims/token/layer):
  - f16 index size ≈ `1e6 * 64 * 2 bytes * 13` ≈ **1.66 GB** (int8 ≈ **0.83 GB**). Our L2 runs peak at **~12.87–13.05 GB**, leaving ~3 GB VRAM headroom -> **a ~1.6 GB GPU-resident subspace K index of ALL 1M tokens fits!**
- Then once per turn (or per slow-loop interval), compute **exact per-token scores `Q_dom · K_dom^T` for every individual cold token on GPU** via cuBLAS (`ggml_mul_mat`) using real Q:
  - Compute: ~32 query heads × 64 dims × 1M keys ≈ 4 GFLOPs/layer × 13 layers ≈ **~52 GFLOPs** (RTX 5080 ~50 TFLOPS f16 -> few ms compute), bandwidth ~1.66 GB / ~900 GB/s ≈ **~2 ms**. Total **~5–15 ms per full-context exact per-token scoring sweep on GPU**, **zero PCIe transfer** for scoring, **zero block-mean dilution**, and **every single cold token scored directly** (no shortlist recall cap!).
  - Convert winning individual token positions into **whole 16-token blocks (or 32-token windows centered on peaks)** — so surrounding phrase context comes along — and upload just those blocks into existing fixed L2 slots.
  - Dominant FC indices can be calibrated **once on Glimmer itself** on 1–2 short prompts using real Q from our Q-capture hook and cold K from `cold_ram_` (compute CA top-k overlap per FC on CPU offline over a 32k prompt — a one-time Python script, no model training!).

### 1.3 PAGE — Multi-key retrieval is *capacity-bound*: sometimes the right decision is NOT to evict at all
**"PAGE: Partition-Aware Gated KV-Cache Eviction"**
Kumar & Mishra, Aug/Sept 2026 (arXiv:2609.22157). https://arxiv.org/abs/2609.22157

- Shows a **label-free scalar computed from prefill attention** — the drop from early to late layers in **cross-head agreement** on which tokens heads read — predicts whether KV eviction helps or destroys accuracy on a given input.
- Key result: on multi-key retrieval with Mistral-7B, **plain SnapKV drops from 99% to 0% as budget shrinks** — multi-key is **capacity-bound** (needs many specific tokens simultaneously available; a single observation query cannot rank all of them into a tiny budget). PAGE detects capacity-bound inputs and **keeps full cache** on them: cuts harm rate on capacity-bound inputs from **0.75 to 0.026**, holding multi-key retrieval at **89% where plain SnapKV collapses to 0%**.
- Also explains why eviction *sometimes beats* full KV (redundant prefill tokens dilute attention away from answer tokens on non-capacity-bound tasks) — matches our occasional observation of L2 answering cleanly on specific prompts.

**Architectural takeaway for HorizonKV / Portside (adaptive tiering instead of one static L2 mode):**
- Our L2 vs non-L2 (`l2_tokens`) choice is currently a server launch flag. On a 16 GB card with `q4_0` (`cache`) staging, **non-L2 full cold fits to ~256k context without DFlash (~128k with DFlash)** and scores 48/48 at 256k.
- A **capacity-aware gate** could run non-L2 full cold by default whenever context fits safely in the staging budget and only switch to bounded L2 sparse slots when context exceeds the budget (or when the input is non-capacity-bound and user opts into L2 for speed/VRAM). The principle from PAGE is clear: **sparse KV is a safety-gated fallback for context that can't fit, not a default on capacity-bound inputs within fit range.**

### 1.4 RetrievalAttention — Query/Key distribution mismatch ("OOD") breaks vanilla ANN/cosine retrieval
**"RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval"**
Liu et al. (Microsoft Research etc.), Sept 2024 / v3 Dec 2024 (arXiv:2409.10516). https://arxiv.org/abs/2409.10516

- Builds ANN indexes over CPU-resident KV vectors for dynamic sparse attention retrieval on CPU, achieving **near full-attention accuracy accessing only 1–3% of KV data** (serving 128k 8B context on one RTX 4090 at 0.188 s/token).
- **Key observation explaining why naive vector retrieval fails on attention K:** off-the-shelf ANNS indexes are ineffective because of **out-of-distribution (OOD) between query vectors and key vectors** — query vectors and key vectors occupy different geometric distributions in attention space, so standard nearest-neighbor/cosine geometry assumptions break. Their fix is an **attention-aware vector search** adapted to query distribution.
- Reinforces two of our findings: (a) `K-probe · K` dot products inherit Key-space OOD issues even without Q; (b) scoring **block-mean K** shifts vectors further away from the per-token key manifold that Q is trained to match — scoring **individual cold K vectors** (as in our `--hkv-l2-peak-score` and the GPU subspace index above) avoids averaging away the exact geometry Q looks for.

### 1.5 PRKV — Multi-hop Personalized PageRank over attention transition graphs
**"Global Importance Estimation for KV Cache Eviction"**
Kim & Park, NeurIPS 2026 (arXiv:2611.24969). https://arxiv.org/abs/2611.24969

- Builds a transition graph from attention weights between tokens and runs **Personalized PageRank** to estimate multi-hop token importance — capturing tokens important because they bridge or connect heavily attended regions, not just tokens directly attended by the current observation window. Competitive up to 90% eviction ratios on retrieval, QA, and CoT reasoning with low overhead.
- Cost for us: requires attention transition matrix over context (expensive to build over 1M tokens from scratch per turn). More relevant as conceptual support for multi-hop/link importance in external graph memory (HippoRAG) than for per-turn L2 block selection on 1M tokens. Low priority to implement directly.

---

## 2. Agent context & memory systems — verbatim ground truth vs summaries, and offline "dreaming"

### 2.1 Anthropic — "The components of agent memory" (Nov 6, 2026 — very fresh)
Lance Martin et al. https://anthropic.com/research/components-of-agent-memory

Four-layer memory hierarchy (explicitly **separate from weights and separate from compaction summaries**):
1. **Transcripts / session logs** — verbatim searchable event log (the ground-truth layer).
2. **Memory notes** — salient observations/facts written by the agent during a session.
3. **Memory representations (e.g., wikis)** — linked topic pages, indices, deduplicated and cross-checked over time.
4. **Small injected context** — a tiny auto-loaded header per session (Claude Code loads only **first 200 lines or 25 KB** of `MEMORY.md`, acting as an **index of pointers** to lower layers, because long instruction files reduce adherence and wrong injected notes poison every session).

**Offline consolidation ("dreaming" — related to Letta's sleep-time compute):**
- Agent or background pass reviews transcripts offline to **test notes against transcripts (ground truth)**, fix wrong notes, build linked wiki/index representations, and promote/prune top-level injected pointers.

**Measured numbers and practical findings directly relevant to Portside:**
- **Verbatim quoting vs summary tables — huge result:** when building a wiki from contract documents, having multiple agents summarize terms into one shared table (with overwrites and paraphrase loss) preserved only **41 of 57 graded facts (72%)**. Changing instructions so **each contract gets its own page written by one agent that quotes terms word for word** preserved **57 of 57 (100%)**. -> Direct parallel to our KV results: **verbatim exact tokens survive; summarization drops exact identifiers.** This is the strongest independent support yet for non-L2 full cold `int8` + verbatim transcript logs over lossy summary compaction for codes.
- **Salience discipline > volume:** in Pokémon Red, Sonnet 3.7 wrote 413 memory files (~978k chars) tracking everything including screen-readable game state -> earned **1 badge**; Fable 5 wrote ~10 focused files + a small `global.md` dashboard of goals/plans/tested rules -> **4 badges** (and Opus 5.5 with small goal-focused notes beat the game). **Rule of thumb: do not memorize what is directly readable on disk/screen right now; memorize non-obvious verified facts, cross-document links, and exact pointers (file:line + exact token).**
- **Rigid rules hurt; reading memory helps weaker models:**
  - Prompting "record only failures" reduced memory gains on stronger models (−0.234 for Opus 5, −0.150 for Opus 4.7). General guidance ("write a memory note when something is clearly worth remembering or asked") worked best.
  - Weaker models often *forget to read memory* unless prompted: Sonnet 4.6 left alone read memory <50% of the time and scored 0.364 vs 0.330 baseline; **explicitly prompting to read memory files before answering and test hypotheses nearly doubled its score to 0.641** (stronger models did this on their own 9/10 times).
  - On CL-Bench DB task, persistent memory directory lifted reward from **0.383 -> 0.700** (Opus 4.7), **0.564 -> 0.828** (Opus 5), **0.306 -> 0.610** (Sonnet 5).
- **Dreaming verified against transcripts fixes fatal memory errors:** a wrong note about a one-way ledge location caused uncorrected-memory Claude to repeatedly loop and **never reach Cerulean City in 3,000 actions** (ended back at Pewter). Dreaming checked the note against the verbatim transcript, caught the error, rewrote it -> agent returned to the cave and **reached Cerulean at action 1,935**. **Lesson: keep an immutable/searchable verbatim log and treat summaries/notes as fallible caches that must be checkable against it.**
- **Wiki + search > either alone; single-doc facts don't need a wiki:**
  - On a 420M-token, 350k-file internal codebase, **wiki + search tool** scored **54% -> 61%** as the wiki grew over 128 dreaming sessions, while **search alone stayed flat at 53%** and **wiki alone maxed at 48%** (wiki-only without search capped early). Using wiki+search also saved **~20,000 tokens per question**.
  - On multi-document legal synthesis questions, wiki beat search (**87% vs 73%**); **when answers were greppable in a single document, wiki gave no clear gain over search.** And one wiki grew to **1.77x the size of the source corpus** ("map larger than the empire") — bloated memory representations add cost without adding signal.

### 2.2 Sleep-time compute (Lin, Snell, Packer, Stoica et al. — Letta / UC Berkeley, Apr 2025)
arXiv:2504.13171. https://arxiv.org/abs/2504.13171

- Models "think offline" about context **before** queries arrive: precomputing reasoning/associations about the context reduces test-time compute needed for equal accuracy by **~5x** on Stateful GSM-Symbolic and Stateful AIME; scaling sleep-time compute further **raises accuracy by up to +13% (Stateful GSM-Symbolic) and +18% (Stateful AIME)**.
- **Multi-query amortization:** preparing one reorganized context for multiple related future questions cuts average cost per query by **2.5x**.
- **Limit condition:** benefit **correlates strongly with predictability of the user's future query** — anticipating the right question matters; unpredictable queries gain less.
- **Mapping to Portside:** during idle time between user turns (or after a large tool read), a background pass could pre-build a compact **exact-fact index** (file paths, line ranges, verbatim identifier strings + what they refer to) from recent transcript chunks — offline CPU/disk work, not competing with GPU decode — instead of trying to pre-heat GPU KV slots for unknown future queries.

---

## 3. Updated ranked action list for L2 & Portside (synthesizing rounds 1–4 + our measured results)

What we have measured so far on our 48-needle suite at 256k (`l2_warm_maxl` base = 12/23, 16/48 at 2k; 15/23, 21/48 at 8k; slow-loop interval 8 at 2k = 12/23, **18/48**):
- Inner closed-loop Q refinement failed badly (`2/48` — echo-chamber collapse).
- Real Q vs block-mean K failed (`7/48`), while K-probe warm works (`16/48`), slow-loop bounded exploration with real decode Q works (`18/48`), and whole-block structure matters (token scatter failed).

Ranked next candidates informed by this round:
1. **GPU-resident dominant-FC subspace K index ("FASA-M index + L2 exact blocks")** — highest ceiling conceptually:
   - Calibrate top `F` (e.g., 12–16 of 64) RoPE 2D-pair frequency chunks on Glimmer once (one 32k prompt, using captured Q and `cold_ram_` K; CPU script).
   - Store only those 2F dims per KV group for **all cold tokens in an `int8` (or f16) tensor on GPU** (~0.8–1.6 GB VRAM at 1M context — fits in our ~3 GB headroom).
   - Score **every individual cold token on GPU** with real decode Q via `ggml_mul_mat` in a few ms per turn/slow-loop interval (no PCIe traffic for scoring, no block means, no shortlist miss cap), then group top token positions into whole 16-token blocks (union of containing blocks) and upload into fixed L2 slots.
   - Respects FASA laws: whole 2D FC pairs only; proxy score used only to select rows for exact f16 attention.
2. **Windowed geometric outlier slot reservation (`WindowedManifoldKV`-inspired)** — very cheap (~30 lines C++, precomputed once per block):
   - Cache `outlier_score[b] = max_j ||k_j - mu_{4K local window}||` per block during incremental `block_mean_k` construction.
   - Reserve ~20–25% of L2 blocks for top `outlier_score` blocks not already chosen by K/Q-probe selection. Independent from attention proxy (r=0.06 correlation in paper), targets rare entity/code tokens at their local semantic scale (no global-centroid dilution).
3. **Capacity-bound safety gate for Portside (`PAGE` principle)** — non-L2 full cold `q4_0` stage stays default whenever context fits its safe VRAM ceiling (~256k non-DFlash, ~128k DFlash on 16 GB), L2 sparse only engages beyond that ceiling (or when explicitly requested). Do not run L2 on capacity-bound multi-key tasks that easily fit full cold staging.
4. **For Portside context design (no C++ model work needed to prototype in our sandbox):**
   - Keep an immutable verbatim transcript/log on disk as ground truth; use small `MEMORY.md`-style index (<=200 lines) pointing to exact file paths + verbatim-quoted facts.
   - For memory consolidation notes or wikis: quote identifiers **word for word** (the 57/57 vs 41/57 result) rather than summarizing codes into tables; verify notes against raw transcript on an offline pass ("dreaming" check) and use wiki/notes **together with** search, not as a replacement for search.
