# Official baseline: how Portside launches Muse Glimmer 1.5 CoffeyRoast Espresso

Source of truth (read-only):
- Running harness binary: `llm-client - Copy\target\release\llm-client.exe web` (PID 21912 during this work).
- Launch code: `llm-client - Copy\src\server.rs` — `tuned_args` for `"muse-espresso"`, `tuned_env`, `apply_llama_env`, `launch_tuned_ctx`.
- Binary Portside launches: `moe-tier-mixed\build-mixed\bin\llama-server.exe` (or `PORTSIDE_TUNED_SERVER_EXE` override), cwd = binary's folder, PATH extended with exe dir, `toolkit13\bin\x64`, `b12210`, etc.

## Exact arguments (`tuned_args` for `muse-espresso`)

```text
-m C:\Users\<you>\models\muse-glimmer-1.5-30b-coffeyroast\Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf
--mmproj <dir>\mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
--no-mmproj-offload
--image-max-tokens 4096
--spec-draft-model <dir>\dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf
--spec-type draft-dflash2
--spec-draft-n-max 15
--spec-draft-p-min 0
--spec-draft-sampling probabilistic
--spec-draft-n-ubatch 256
-ngl 99
-ngld 99
--load-mode none
-c 131072                      (spec.ctx = 131072; ctx_override can change it)
-b 512
-ub 256
-ctk q4_0
-ctv q4_0
--cache-type-k-swa f16
--cache-type-v-swa f16
-ctkd f16
-ctvd f16
--backend-sampling
--alias muse-glimmer-1.5-coffeyroast
-np 1
-t 20
-tb 20
--flash-attn on
--fit off
--host 127.0.0.1
--port 8094
--jinja
--no-warmup
```

## Exact environment flags (`tuned_env`, coffey_patch = true)

```text
LLAMA_DFLASH_SWA_BOUND=1
LLAMA_DFLASH_SWA_SKIP_PREFILL=1
LLAMA_DFLASH_DEFER_INJECT=1
LLAMA_DFLASH2_PROB_TEMP_SCALE=0.85
LLAMA_DFLASH2_PROB_TOP_P=0.95
```

## Measured baseline from Portside's own log (today, `.../llm-client/logs/server-8094.log`)

Log header confirms: target loaded with `n_ctx_slot = 131072`, drafter `dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf`, `draft-dflash2` with `n_max=15, p_min=0.00`, 20 threads.

Across **54 real decode turns** in that Portside session:

- Decode throughput: **median 116.0 tok/s, mean 138.0 tok/s, min 82.1 tok/s, max 290.4 tok/s**.
- By generated length bucket (median tok/s):
  - 0–100 tokens: median 131.1 (range 113–176)
  - 100–300 tokens: median 197.1 (range 98–286)
  - 300–700 tokens: median 123.7 (range 97–256)
  - 700+ tokens: median 108.1 (range 82–290)
- Long-prompt prefill throughput (real cached-prompt workloads):
  - ~100k-token prompt: **1,859 tok/s** (53.7s)
  - ~76k-token prompt: **1,873 tok/s**
  - ~60k-token prompt: **1,932 tok/s**
  - ~15k-token prompt: **1,837 tok/s**
- Load to healthy (`n_slots = 1`, target + drafter + mmproj): **~4.4 s**.

Also corroborated by `moe-tier-mixed\docs\FORK-UPDATE-2026-12-19.md`:
- Peak synthetic decode 143–165 tok/s (up to ~295 tok/s bursts); coding suite 139–239 tok/s.
- WDDM VRAM oversubscription warning: Espresso + Lean + mmproj at 256K uses ~15.7–15.9 GiB; with desktop apps using ~1.1 GB, WDDM spills to shared memory and decode collapses to 20–37 tok/s. At 128K (`131072` ctx) Portside's config keeps KV cache small enough to avoid the WDDM cliff (~15.0–15.5 GiB total, ~300–400 MiB margin).

## How this differs from the stock baselines we used earlier

Our earlier `stock` runs in `test_smoke.ps1` / `degradation_bench.py` / `longctx_bench.py` deliberately disabled speculative decoding (`temperature=0` greedy KV comparisons) and used `-ctk q4_0 -ctv q4_0` for ALL layers (including SWA cache in q4_0 rather than Portside's f16 SWA) and `-t` default rather than `-t 20` / `--backend-sampling` / `--load-mode none`.

Therefore:
1. **For output-degradation (quality) comparisons:** use a matched non-speculative stock baseline (same greedy prompt tokens, same `-t 20`, same f16 SWA cache `--cache-type-k-swa f16 --cache-type-v-swa f16`, same target global `-ctk/-ctv`, `--load-mode none`, `--no-warmup`, `--flash-attn on`) — greedy logits with deterministic KV are the cleanest quality reference.
2. **For end-to-end daily-driver speed comparison:** Portside's tuned DFlash-2 config above is the official baseline (**~108–116 tok/s median decode, ~1,850 tok/s long-prompt prefill**). Non-speculative stock (~50 tok/s decode on our short tests) is NOT the right target for daily speed parity; DFlash-2 acceleration is part of the user's real setup.

## HKV + DFlash-2 compatibility notes (for future integration, currently untested)

- In `common/speculative.cpp` draft `common_params` are derived from target params, so `result.hkv_tiered` must be forced `false` for the draft model (same as `result.moe_cache_size = 0`) so only the target context uses `llama_memory_tiered`. (Source edit added; rebuild pending after current 2A run.)
- `llama_memory_tiered` currently rejects `mem_other != nullptr` and `seq_cp`, and `get_can_shift() = false`. Whether DFlash-2 target rollout (`seq_rm` tail truncation) and target hidden-feature injection into drafter (`LLAMA_DFLASH_DEV` device feature buffer) work cleanly with tiered target memory needs an explicit isolated test after Phase 2 speed work.
