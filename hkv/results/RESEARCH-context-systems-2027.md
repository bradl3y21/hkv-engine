# Context Systems & Sparse Retrieval Papers — focused literature pass (2027-01-01)

Targeted at the specific bottlenecks measured in our runs on 2027-01-01: L2 sparse block selection losing broad multi-needle recall (~10/48 at 256k with 2,048 slots vs 48/48 full cold `int8`), selector under-ranking vs GPU budget, offloaded KV scan bandwidth, and how agent harnesses (compaction + grep tools) recover or avoid context recall failures.

## 1. Directly explains our L2 failure: per-head / few-head needle blindness and mean-pool dilution

### "Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention"
Zhang & Chen, arXiv:2611.21917 (submitted Nov 16, 2026, rev. v2 Nov 28, 2026). https://arxiv.org/abs/2611.21917

- Uses **exact attention-mass selection at the shipped budget as an oracle** to show **the selector under-ranks the needle rather than running out of budget** — matching our own pin test: budget was not the hard wall; ranking/selection was.
- Identifies a **small number of "blind" attention heads** responsible for multi-key retrieval loss: they attend to the needle under full attention, **while mean-pooled key summaries dilute its single decisive token**. This is the same mean-dilution mechanism we derived via Jensen's inequality for 16-token block means, localized to specific heads.
- **Measured numbers reported:**
  - On four InfLLM-V2 checkpoints and NOSA-8B, 3 specific blind heads cause most of the multi-key loss. Full attention in just those heads or a **4-bit scorer that keeps the shipped budget** recovers most of the loss **without training**.
  - **MiniCPM4.1-8B at 64K:** either fix lifts multi-key retrieval from **54.1% to 97.5%** (level with full attention in every head).
  - **Qwen3-8B with SeerAttention-R gates:** full attention in **18 of 288 KV heads** lifts multi-key retrieval from **29.8% to 97.7%**.
  - Full attention in just those blind heads keeps **84–89% of the TTFT savings** sparse attention got at 32K–128K context.
  - Similar blind-head concentration also found for NSA and DashAttention (and more spread in MoBA).

**Takeaway for our L2:** we aggregated selection scores **across all 13 non-SWA layers into one shared selection and summed scores across layers**. Summing across layers/heads buries a sharp needle match present in only a few layers or heads. Two cheap training-free remedies to test:
1. Layer aggregation by **max (or top-2 mean) of layer scores instead of sum**, so a strong needle match in one or two retrieval heads pulls the cold block/key into the GPU working set even if other layers ignore it.
2. **Per-layer cold mask/row selection** (or small "blind-layer full-cold" exception: keep full attention or denser cold slots on the few non-SWA layers that actually carry retrieval) — analogous to their "full attention in the few blind heads" fix, adapted to a KV tiered system with shared GPU slots (per-layer cold rows on GPU, per-layer mask). Per-head masks are also possible because FlashAttention takes `kq_mask` per layer call, though our shared `l2_slot_block` currently forces one identical block map across layers.

## 2. Hierarchical block -> token selection and trained indexers

### "HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention"
Xu et al., COLM 2026 (v5 Nov 3, 2026), arXiv:2603.28458. https://arxiv.org/abs/2603.28458
- DSA (DeepSeek Sparse Attention) uses a **learned token-level indexer** scoring every historical key per query. HISA replaces flat token scanning with a training-free plug-and-play **two-stage hierarchy**: (1) block coarse filtering by pooled block scores, (2) token-level refinement only inside retained blocks.
- Plugged into DeepSeek-V3.2 and GLM-5 without finetuning: closely matches original DSA quality on NIAH and LongBench while substantially outperforming block-sparse baselines.
- Relevance: our `--hkv-l2-pick-tokens` implements a similar coarse-block shortlist -> exact token-K refinement structure, except our base indexer is **untrained hot-K / block-mean scoring** rather than DSA's trained indexer. HISA shows coarse-to-token refinement preserves quality *given a strong base scorer* — reinforcing that the weak link for us is the scoring signal (mean probe + cross-layer summing).

### "TokenSelect: Efficient Long-Context Inference and Length Extension" (EMNLP 2025)
Wu et al., ACL Anthology 2025.emnlp-main.1079 — training-free **dynamic token-level KV selection** (individual key/value selection per head rather than page/block selection).
### "Coarse Semantic Blocks for Efficient Training-Free Sparse Attention" (arXiv:2611.04313)
Kobayashi, 2026 — directly notes larger blocks make centroid scoring cheaper **but token selection less precise**; uses coarse semantic blocks with token-level handling, reporting near-dense behavior on several RULER tasks at 1M on a 35B-A3B MoE while smaller 4B models lose accuracy on harder settings.

## 3. Offloaded KV scan efficiency (why host-side key scans can be practical)

### "Fathom: Per-Query Read Depth for Sparse Decoding over Offloaded KV Caches"
Kalyanarangan, arXiv:2609.17652 (Sept 2026, rev v3 Sept 18, 2026). https://arxiv.org/abs/2609.17652
- When KV index lives in **host memory** (millions of tokens across sessions), scanning all n keys for top-k selection becomes the decode bottleneck.
- Stores 4-bit K channel-major in **bit planes**; a prefix of `t` bit planes is exactly a `t`-bit quantizer. Each query allocates a bit-read budget by **reverse water-filling** over channel variance-weighted importance, reading partial bits first.
- At 1M on Qwen3-8B: decode step 1.67x faster GPU time than 136-bit scans (Double Sparsity, Loki, SparQ r=32); on RULER-style tasks every per-token scan matches exact top-k decoding; on real coding-agent sessions matches top accuracy step agreement at 92 bits. Explicitly notes it helps when index is offloaded, not when already GPU-resident.
- Other related scan systems cited in its related work: **Loki** (low-rank K projection on GPU for top-k selection, offloaded V), **SpeCache** (retrieves candidate blocks from host), **RetrievalAttention** (CPU-resident KV vector search via ANN index), **ShadowKV** (8-token mean-K chunk selection on GPU, low-rank K on GPU, offloaded V — ICML 2025, arXiv:2410.21465).
- Relevance: an exact/host-side per-query cold-key scan over our `int8` cold K mirror is feasible and consistent with this literature — Fathom shows you can keep only a compact quantized key index in RAM and scan cheaply at high precision without GPU-resident full keys.

## 4. Multi-tier KV storage engines (DRAM + NVMe SSD)

- **KVDrive: A Holistic Multi-Tier KV Cache Management System for Long-Context LLM Inference** (arXiv:2605.18071, 2026) — spans GPU memory, host DRAM, SSD, emphasizing algorithm-system co-design over pure sparsity for latency. https://arxiv.org/html/2605.18071
- **Tutti: Making SSD-Backed KV Cache Practical for Long-Context LLM Serving** (arXiv:2605.03375, 2026) — SSD-backed KV offload I/O bottlenecks and making SSD restore practical at long context. https://arxiv.org/html/2605.03375v1
- **SARIA: Persistence-Aware KV Caching with Coordinated DRAM–SSD Reload for LLM Agents** (arXiv:2610.31169, 2026) — exploits **session-level temporal locality of LLM agents** to reduce SSD writes and coordinate DRAM–SSD reloads (relevant to Portside multi-turn sessions).
- **LoomKV: Lossless KV Cache Compression from GPU Memory to SSD** (arXiv:2611.32954, Nov 2026) — lossless KV offload compression for multi-turn/agent serving. (Note: most of these optimize *prefill/reload* of cached KV for repeated prefixes rather than per-token sparse needle retrieval — important distinction.)

## 5. Agent context management: lossy compaction vs grep/verification vs KV memory

### "Forget Freely, Grep Later: Lossless, Index-Free Memory for Long-Horizon LLM Agents" ("GrepMem")
Yang, Shi, Zhao, arXiv:2611.25123 (Nov 18, 2026). https://arxiv.org/abs/2611.25123
- Mechanism: **append-only plain-text log of full agent history + a regex grep tool** for on-demand recall. No embeddings, vector index, memory extraction model, or summarizer needed.
- Reports **95–97% accuracy on ContextBench vs at most 21% for lossy summarization baselines**, beats SUPO summarization by +8.8 points on BCP-Multi; stays on accuracy/token-cost Pareto frontier.
- Important caveat: evaluated with **reinforcement learning training Qwen3.5-9B to use grep effectively** under five context strategies. Without tool-use training, prompting alone must guide grep (in our live Portside run tonight, Glimmer unprompted fell back from `grep` to Windows `findstr` and recovered all 4 codes — but on loudly labeled strings).
- Directly matches our Portside hypothesis and ACM's warning below: **if exact history is stored verbatim on disk in a plain-text log, an agent that greps well does not depend on KV cold retrieval or lossless compaction summaries.**

### "Agentic Context Management: Solving Agent Memory and Cost by Treating Them as Lifecycle and Architecture Problems" (ACM)
Dadhich, arXiv:2607.21503 (July 23, 2026). https://arxiv.org/abs/2607.21503
- Frames context management as a lifecycle (architecting, ingesting, scoping, anticipating, compacting/consolidation), not just a store.
- Key line echoed in abstract/snippets: losing a critical fact in compaction produces **confident wrong answers**; naive accumulation costs quadratically in tokens, crude summarization gets linear cost at an accuracy cliff, **validated compaction** achieves linear cost with preserved fidelity (reference implementation reports 92% LongMemEval, 93.2% LoCoMo).
- Related: *"Letting Models Manage Their Own Context: Where We Stand"* (arXiv:2611.34147, Nov 2026) — survey of model-directed context management and context rot; *"What to Keep, What to Forget: A Rate–Distortion View of Memory Compaction"* (arXiv:2607.08032, July 2026).

## Synthesis — what to try on L2 next (ranked by expected impact / effort)

1. **Stop summing scores across all 13 layers.** Following *Lost in a Few Heads*, aggregate candidate block/token scores by **max (or top-2 mean) over layer scores and probes** so the few retrieval-specialist layers that see the needle dominate selection instead of being outvoted by 11 non-retrieval layers. Zero extra VRAM, few lines of code.
2. **Token-level exact selection + question warm + freeze (`--hkv-l2-pick-tokens` + `--hkv-l2-turn-warm`)** — already coded and `.obj`-compiled; test on the exact same 48-needle suite (2,048 individual tokens instead of 2,048 rows grouped into 16-token blocks).
3. **If cross-layer shared slots still bottleneck multi-key recall:** move to **per-layer L2 slot assignments** (each non-SWA layer keeps its own top cold blocks in its own L2 slots and its own `kpos` mask row) — `kq_mask` is already passed per layer in `build_attn_mha`, so per-layer masks are architecturally possible. This lets each layer's "retrieval heads" fetch their own needle blocks rather than sharing one compromise block list.
4. **Or follow Fathom/RetrievalAttention:** exact per-token `int8` cold-K scan on host/GPU against the real last-layer query vector `q` once per query turn, selecting top individual cold tokens directly (no block approximation at all). One scan of 256k keys at 256 dims in `int8` is ~65 MB read -> tens of ms on GPU — very affordable once per query turn.
