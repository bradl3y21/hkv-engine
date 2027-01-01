# 1M context load test v2 — WITH DFlash-2 + mmproj, real needle prompt, and WDDM cliff measured

Date: 2027-01-01. Script: `test_1m_load.py` follow-up `test_1m_load_v2.py` (published in `hkv/benchmarks/test_1m_load_v2.py`).
Raw JSON: `scratch/load1m_v2_results.json` (published at `hkv/evidence/raw/load1m_v2_results.json`).
Raw server logs: `load1mv2-*.log` (published under `hkv/evidence/raw/`).

## Setup

- GPU: RTX 5080 (**16,303 MiB** total). Idle desktop GPU memory before each server launch was **864 MiB** (837 MiB before #4).
- Binary: `hkv-engine\build\bin\llama-server.exe` on **port 8095** (never 8094), `-c 1048576 --fit off -ngl 99` (`n_ctx_slot = 1048576` verified in startup logs AND `props_n_ctx = 1048576` via `/props` for all four runs — zero auto-fit context shrink).
- Portside DFlash configs used all exact `tuned_args` and `tuned_env` from `BASELINE-portside-espresso.md` (`--spec-draft-model` Lean drafter, `--spec-type draft-dflash2`, `n-max 15`, `p-min 0`, `probabilistic`, `-ctkd f16 -ctvd f16`, `--backend-sampling`, mmproj with `--no-mmproj-offload --image-max-tokens 4096`, and the 5 `LLAMA_DFLASH*` env flags).
- Three sequential `/v1/chat/completions` requests per healthy server (`temperature: 0.2`, `cache_prompt: true`):
  1. `short`: 3-sentence summary of caches, `max_tokens = 256` (`prompt_n = 166`).
  2. `needle_18k_q1` (script tag name; actual tokenized `prompt_n` = **25,950 tokens**): ~900 ledger log lines with `Special memo: the vault access code for project amber is FALCON-8041.` at line 1, `max_tokens = 200`, full non-cached prefill.
  3. `needle_follow`: repeat-the-code follow-up on the same prompt (`prompt_n = 15` new tokens after prefix cache hit), `max_tokens = 120`.

### Measurement note on Glimmer `content` vs `reasoning_content`

On all healthy runs, Glimmer spent the 200/256-token budget inside its thinking channel (`reasoning_content`), so the final `content` field was empty (`""`). Recall `has_code` was checked over `content + reasoning_content` and confirmed by reading `reasoning_tail` — the model quoted `FALCON-8041` inside its thinking (e.g. `"special memo says code is FALCON-8041"` and `"vault access code for project amber is FALCON-8041"` on follow-up), not in a final answer sentence within the budget.

## Measured results

| # | Configuration at `-c 1048576` | Loads healthy / `n_ctx` | Load time | Total GPU used on load / peak during prompts | Free VRAM left on 16,303 MiB card | Short decode (`max 256`) | 25,950-token needle prefill / decode | Follow-up decode (wall) | Needle recalled (`FALCON-8041` in generated text) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **L2 tiered, no DFlash drafter** (`l2=2048`, `f16` stage) | **Yes** (`1,048,576`) | **3.55s** | **13,183 / 13,201 MiB** | **~3.0 GiB** | **56.42 tok/s** (4.73s wall) | **1,422 t/s / 50.45 tok/s** (22.26s wall) | 48.32 tok/s (3.25s wall) | **Yes** on Q1 and follow |
| 2 | **L2 tiered + full DFlash-2 + mmproj** | **Yes** (`1,048,576`) | **9.26s** | **14,989 / 15,125 MiB** | **~1.15 GiB** | **148.39 tok/s** (1.96s wall) | **1,407 t/s / 123.87 tok/s** (20.12s wall) | **130.30 tok/s** (1.75s wall) | **Yes** on Q1 and follow |
| 3 | **Stock `q4_0` KV on GPU + full DFlash-2 + mmproj** | **Yes** (`1,048,576`) | 10.77s | **15,592 / 15,614 MiB** | **~0.67 GiB (~364 MiB free of 16.3 GB) — over WDDM cliff** | **4.28 tok/s** (**64.58s wall**) | **Timed out after 90s** (`needle_18k_q1` incomplete) | **Timed out after 90s** | **Failed to complete prompts** |
| 4 | **Stock KV in host RAM (`--no-kv-offload`) + full DFlash-2 + mmproj** | **Yes** (`1,048,576`) | 11.84s | **15,822 / 15,860 MiB** | **~0.43 GiB (~440 MiB free — very tight)** | 95.79 tok/s (3.07s wall) | **1,935 t/s / 110.57 tok/s** (15.28s wall) | **152.18 tok/s** (1.01s wall) | Yes (`FALCON-8041` appears in reasoning text before token cutoff) |

All four servers were terminated cleanly after testing. `nvidia-smi` `memory.used` dropped back to **864 MiB** after runs 1, 2, 3, and to **245 MiB used (15,733 MiB free)** at the end of the test (`0` leftover `llama-server` processes). Cold `.kv` test folders were deleted.

## What this proves

1. **Yes — Glimmer loads at true 1M context on all four setups**, including your full Portside DFlash-2 + mmproj daily-driver stack. Loading takes ~3.5–12 seconds.
2. **L2 bounded VRAM + your full DFlash + mmproj stack is the clean winner for a 1M session on this 16 GB card:**
   - Leaves **~1.1–1.15 GiB of free VRAM** at 1M (vs ~364 MiB on stock GPU KV).
   - Decodes at **124–148 tok/s** with DFlash on short and 26k-prompt runs — above your measured daily Portside median (~116 tok/s).
   - Prefills a fresh 25,950-token prompt at **~1,407 tok/s** (~18s), and follow-up turns reuse cache so 120 tokens generate in **1.75s**.
   - Recalled `FALCON-8041` accurately on both the fresh 26k query and follow-up.
   - Still non-spec / smaller-prompt fast without drafter (**56.4 tok/s short, 50.5 tok/s on 26k needle**, ~3 GiB free VRAM).
3. **Stock KV on GPU (`-ctk q4_0` without tiering) hits the WDDM paging cliff live at 1M:** it *allocates* and reports healthy at `n_ctx_slot = 1048576`, but with only ~364 MiB free VRAM it dropped to **4.28 tok/s decode (64.6s wall for 256 tokens)** on the tiny prompt and **timed out (>90s)** on the 26k needle prompt and follow-up. Compare: on our non-DFlash stock 1M load test earlier it did 3.79 tok/s on a tiny prompt too. Allocation succeeds; usability does not.
4. **Stock `--no-kv-offload` (KV in system RAM) + DFlash surprised us on a 26k prompt:** it ran at **110–152 tok/s decode and 1,935 tok/s prefill** with correct needle recall — **but** total GPU usage still rose to **15,860 MiB** (~440 MiB free VRAM). So it worked in this quiet desktop state, yet is exposed to the exact same WDDM cliff the moment a browser/Discord/OpenCode tab grabs another ~500 MiB (exactly what happened to config 3). Also note: we tested a 26k filled prompt at a 1M context allocation here, **not** a fully filled 1M prompt; host-RAM KV attention cost grows once context actually fills.
5. **Caveats to keep separate:**
   - L2 *loading and running short/26k prompts* at 1M is proven above. L2 *sparse recall of facts buried near 1M tokens* (with only ~2,048 cold slots on GPU) is still subject to selector misses and confabulation (`AMBER-7741`) as documented earlier.
   - Config 4's `needle_follow` used cache reuse (`prompt_n = 15` new tokens); its `prompt_tps` figure in timings is not meaningful as full-prefill throughput, so we report its decode speed and 1.01s wall time.
   - Follow-up `draft acceptance` on config 4 rose to `0.562` (`mean len = 8.43`) — part of why its follow-up decode reached 152 tok/s. L2+DFlash follow-up acceptance was `0.257` (`mean len = 4.76`), still giving **130.3 tok/s**.
