# Context system papers and how they relate to hkv-engine

Compiled 2027-01-01 via web search (papers from 2024 through late 2026, plus HorizonKV's upstream technical report).

## 1. Upstream HorizonKV's own report (ashhart/HKV, v0.8.0 / v0.9.0)

Source: https://github.com/ashhart/HKV/blob/main/TECHNICAL_REPORT.md

Why this matters most: our Phase 1 bridge in llama.cpp gathers **all** cold KV and rebuilds a full staging tensor every step. Upstream HKV does **not** attend to all cold tokens every step.

- **Real tier layout**: `L0` sinks (on GPU, pinned) + `L1_hot` hot ring (`512` tokens on GPU) + `L2` small GPU working set (blocks fetched from cold cache that stay briefly on GPU) + `L4` cold archive on NVMe SSD or host RAM. Cold blocks are fetched in groups (`B = 16` tokens by default) selected per query.
- **Why naive sparse dropping fails (and what Zero-Drop Value Moment Residuals fix)**:
  - On needle prompts attention mass concentrates on the needle, so dropping non-fetched cold blocks barely matters.
  - On **dense code or high-entropy prose**, attention mass is spread across many cold blocks. Dropping unfetched blocks sets their softmax partition mass `Z_P` to zero, shifting the output toward the local hot window. On Phi-3.5 at 8K code, naive `int8` dropping raised perplexity from **1.2559 to 2.3460** (`KL = 0.581`).
  - HKV's fix (**Zero-Drop Value Moment Residual**) summarizes pruned blocks with compact per-block statistics (`mean key`, `mean value`, and a partition-mass estimate bounded by certified box/ball bounds) and merges them into softmax as a virtual residual `(key, value, log Z)`. It cut KL from `0.581` to `0.0024` (`238x` reduction) and restored perplexity. Theorem 2/2b give deterministic L2 error bounds.
- **Upstream independently confirms our int8-on-GQA finding**:
  - In v0.9.0 RULER 64K on pure-RoPE GQA (`Qwen2.5-7B-1M`), `hkv_drop_int8` matched stock (`63.5%` vs `63.5%`), while `wht4` (4-bit) dropped to `47.5%` due to digit rounding swaps on random 7-digit strings.
  - Their explicit guidance: keep `cold_quant="int8"` for verbatim exact-digit workloads on pure-RoPE GQA. This matches our finding on Glimmer 1.5 (int8 cold kept exact recall and stayed closer to fp16 than stock `q4_0` KV).
- **Why upstream was Mac-specific**: Metal FlashDecode fused kernels + Darwin `F_NOCACHE` / Linux `POSIX_FADV_DONTNEED` direct I/O + MLX unified memory (`gqa_cache.py`, `torch_mla.py`). On Windows discrete GPU (RTX 5080 over PCIe) none of Metal/`F_NOCACHE` applies; host RAM mirror + block transfers to GPU staging is the right adaptation.
- **RoPE refresh-interval pitfall**: caching block-mean selection scores across `refresh_interval = 16` decode steps caused **rotary centroid drift** on pure-RoPE K (`KL 0.173` vs `0.115`), because cached mean keys keep old RoPE phase while queries rotate. Any query-caching scheme we try on Glimmer post-RoPE keys must handle RoPE drift (score fresh per step or score on RoPE-free content features).

## 2. Selective fetching / recallable eviction (how to avoid full O(T) rebuild)

- **Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference** (ICML 2024, arXiv:2406.10774)
  - Tracks per-page min and max key values (`min K`, `max K` per page). Scores pages with the query and loads only top-k pages.
  - Simple metadata (`min/max` of 16–64 token blocks) is tiny and fast on GPU. Caveat: Quest drops non-selected pages -> combine with moment residuals or measure drop cost on Glimmer.
- **ArkVale: Recallable KV Eviction** (NeurIPS 2024)
  - Page-based backup in CPU RAM + bounding-volume digests; recalls evicted pages when they regain importance. Key finding: token importance shifts dynamically over decoding, so irreversible eviction loses tokens later queries need.
- **PQCache** (SIGMOD 2025, DOI 10.1145/3725338)
  - Very close design pattern for Windows/CUDA: offload full KV to CPU, store Product Quantization (PQ) codes on CPU and small PQ centroids on GPU (fixed ~16 MB even at long context). Per decode step: approximate scores via GPU matmul with centroids, select top-k tokens, fetch their K/V from CPU, and serve repeated blocks from a block-level LRU/LFU GPU cache.
  - Explicitly splits cache into initial tokens + local recent tokens on GPU, middle tokens on CPU.
- **RetrievalAttention** (NeurIPS 2025 / VLDB 2026, arXiv:2409.10516, Microsoft)
  - Treats KV cache as vector storage with approximate nearest-neighbor (ANNS) indexes on CPU, tuned for query-key distribution mismatch. Powerful, more moving parts than PQ/block bounds.
- **ShadowKV** (ICML 2025)
  - Low-rank landmark keys on GPU + value cache offloaded to CPU; landmark attention selects chunks, values fetched from CPU and keys reconstructed only for missed chunks; cache-aware CUDA kernels cut value fetching by ~60% via temporal locality.
- **SpeCache** (ICML 2025) and **FreeKV** (arXiv:2505.13109, Dec 2025)
  - Low-bit proxy KV on GPU guides prefetch of full KV from CPU ahead of time. FreeKV combines speculative retrieval + fine-grained correction, hybrid layouts (NHD on GPU, HND on CPU to avoid per-step transposes), and double-buffered streamed recall (up to 13x over prior retrieval baselines).

## 3. SSD / NVMe tiering (why SSD per-token I/O stalls and how systems fix it)

- **KVDrive** (SIGMOD 2026, DOI 10.1145/3802077, arXiv:2605.18071)
  - Explicitly identifies our Phase 1 mechanism as anti-pattern **"(a) Naive Layer-wise Transfer"**: at each decode step moving whole KV layers SSD -> DRAM -> HBM has no reuse and causes massive redundant I/O (FlexGen's bottleneck).
  - Fixes:
    1. **Importance-guided warm-up**: use the last 16–64 prompt tokens' attention (SnapKV observation window) to initialize GPU/DRAM/SSD placement.
    2. **SSD-aware layout**: pack semantically related entries into contiguous extents (sequential large I/Os instead of random small reads), segmented by layer/head.
    3. **Pinned staging buffers + parallel sparse fetching + prefetch overlap**: fetch only needed blocks coalesced into extent-sized reads, overlap SSD->pinned->GPU transfer with QKV projection.
- **Tutti: Making SSD-Backed KV Cache Practical for Long-Context LLM Serving** (May 2026, arXiv:2605.03375)
  - Shows SSD prefix-cache restore stalls come from fragmented KV layouts causing tiny random I/Os and CPU-side I/O launch overhead (even GPU Direct Storage still uses CPU per I/O). Builds GPU-initiated bulk object I/O (`gpu io_uring`) on Linux vLLM.
  - Takeaway for Windows 5080: do not read SSD synchronously per decode token. Use 32 GB host RAM as active cold tier and NVMe SSD as persistent/backing tier.
- **KVSwap: Disk-aware KV Cache Offloading for Long-Context On-device Inference** (Nov 2025, rev Dec 2025, arXiv:2511.11907)
  - Tailored to local on-device inference with tight memory budgets: full cache on disk, highly compact in-memory metadata predicting which entries to preload, overlaps compute with hardware-aligned disk I/O.
- **HiFC: High-efficiency Flash-based KV Cache Swapping** (NeurIPS 2025)
  - Direct SSD-to-GPU via GPU Direct Storage into pSLC NAND zones (DRAM-free). Specialized Linux GDS path; not a first step on consumer Windows.
- **TENURE: Residency Leases for Tiered LLM KV Caches** (SoCC Dec 2026, DOI 10.1145/3828161.3857864)
  - KV blocks are immutable once written: keep a valid NVMe copy so demotion moves zero bytes; use reference-count leases so blocks needed by active/queued requests stay off NVMe. Matches our append-only `.kv` archive design (write-once, read-many; quantization noise on a cold token never compounds).

## 4. The "mix of solutions" literature (compaction + quantization + eviction interactions)

- **The Compression Square: Weight Quantization and KV-Cache Eviction Do Not Compose at the Operating Point** (ICLR 2027 submission, OpenReview `QlvNqskhdY`)
  - 2x2 factorial of weight quantization x attention-based KV eviction. **Combined effect is super-additive (worse than sum of parts) in 71 of 143 cells**; tail exact-match failure rate **16.4% jointly vs 8.6% sum of individual failure rates**.
  - Why: eviction/selection scores are computed by the weight-quantized model, and quantization + score noise interact; neither axis alone looks bad (weight quant alone median -0.002 nats, eviction alone +0.14, interaction +0.09 nats).
  - **Direct warning for our project**: Glimmer Espresso uses **NVFP4 weight quantization**. If we add top-k selective cold-block dropping scored by the model's own attention, test its degradation specifically on Espresso rather than assuming selection is free. Favor non-dropping (full int8 attention) or moment-residual merging, or measure dropping explicitly as its own ablation.
- **MomentKV: Closing the Directional Gap in KV Cache Eviction** (June 2026, arXiv:2606.01563)
  - Observes sub-output of retained tokens and sub-output of evicted tokens are often near-orthogonal, so dropping evicted tokens produces substantial directional output error. Maintains compact moment statistics over the evicted set. Same mathematical family as HKV's Value Moment Residuals.
- **HqeKV: Towards Hybrid Quantization and Eviction for KV Cache in Long-Context LLM Inference** (ACL 2026) and **RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization** (ICLR 2027)
  - Assign tokens to mixed fidelity levels (exact fp16, quantized, evicted) instead of one uniform rule — supports the user's "mix of solutions" thesis at token granularity.
- **DuoAttention: Retrieval and Streaming Heads** (ICLR 2025)
  - Only some attention heads need long-range retrieval KV; streaming heads need only local window. Head-level analogue of Glimmer's layer-level split (39 SWA layers + 13 full-attention layers).
- **What to Keep, What to Forget: A Rate-Distortion View of Memory Compaction in LLMs and Agents** (July 2026, arXiv:2607.08032)
  - Unifies KV cache compression, context-window compaction, and long-term agent memory under one rate-distortion budget objective. Notes importance heuristics fail by discarding information before the query is known, irreversibly, and that **repeated compaction (what coding agents actually do) is almost never measured**.
  - Directly motivates benchmarking repeated Portside/OpenCode-style compaction vs. tiered cold KV recall on exact earlier strings/tool outputs.

## 5. Implications for our roadmap on Windows + RTX 5080 + Glimmer 1.5 Espresso

1. Keep Phase 1 (full cold attention over int8/fp16 cold records, zero dropping) as the high-fidelity reference: both our Espresso tests and upstream HKV's RULER GQA results show int8 cold with full cold attention preserves verbatim recall and beats stock q4_0 closeness to fp16.
2. For speed (Phase 2), avoid full O(T) SSD->GPU staging rebuild per token. Best first move for 16 GB VRAM / 32 GB RAM:
   - Cold stays in host RAM in int8 (RAM mirror we already have) with NVMe SSD as backing.
   - Keep a small persistent GPU working set (`L2` block cache in HKV terms, or block LRU/LFU as in PQCache) holding sinks + hot ring + a bounded set of fetched cold blocks.
   - Fetch/select blocks using small metadata (block mean keys or min/max bounds per 16–64 tokens) scored fresh per step (avoid multi-step RoPE score caching).
   - Because Espresso weights are NVFP4 (Compression Square risk) and dropping biases diffuse attention (HKV zero-drop finding): evaluate both **fetch-only (drop non-fetched)** and **moment-residual merge (no drop)** as separate measured arms, comparing quality and tok/s against our Phase 1 full-attention reference and stock compaction.
