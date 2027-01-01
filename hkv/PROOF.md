# Proof of Work — raw artifacts, hashes, and how to verify every claim

This file is the evidence index for the benchmarks reported in [`README.md`](README.md) and [`DESIGN.md`](DESIGN.md). Nothing here is simulated, mocked, or generated after the fact to fill in numbers: the files under [`evidence/`](evidence/) are the actual JSON responses, probability distributions, and `llama-server` logs written by the benchmark runs on **2027-01-01** on our RTX 5080 machine.

Only two edits were made when copying files from local scratch into `hkv/evidence/`:
1. Local username paths (`C:\Users\magnu\...`) were replaced with `C:\Users\<you>\...`.
2. Encoding was normalized to UTF-8 for Markdown/GitHub display.

No timing values, token probabilities, model strings, byte counts, or `nvidia-smi` readings were changed. [`evidence/MANIFEST.sha256`](evidence/MANIFEST.sha256) lists the SHA-256 of every evidence file as committed.

---

## 1. What this proof does — and does not — establish

Being precise about evidence matters:

- **What you can verify offline (no GPU needed):** that every headline number in our summary tables is faithfully computed from the saved per-request JSON responses (`p_expected`, `predicted_per_second`, `dist`, `content`, `timings`), server `print_timing` log lines, and `nvidia-smi` memory samples stored in `hkv/evidence/raw/`. We include [`evidence/verify_results.py`](evidence/verify_results.py) to do this automatically.
- **What hardware hashes establish:** the exact model weight files (13.87 GB target GGUF and 1.63 GB DFlash drafter), compiled binaries (`llama-server.exe`, `test-tiered-cache.exe`), GPU model/driver, and git commit tree used, so another person on an RTX 5080 can run the same binaries/config on the byte-identical weights.
- **What saved logs alone cannot prove:** cryptographic remote attestation that a particular GPU produced them. Anyone publishing benchmarks asks for trust on self-reported logs. **The independent way to verify is live re-execution** using the scripts in [`benchmarks/`](benchmarks/), which run real servers on port `8095` and write fresh JSONs. We give exact commands below.

---

## 2. Hardware, software, model, and binary identities

Full text with hashes: [`evidence/environment.txt`](evidence/environment.txt) and fresh unit test log [`evidence/unit_test_output.txt`](evidence/unit_test_output.txt).

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080, **16,303 MiB** total VRAM, driver `621.47` |
| OS / Build | Windows 11 x64, Visual Studio 18 (`VsDevCmd`), CMake Ninja, `BUILD_SHARED_LIBS=OFF` |
| CUDA | CUDA **13.5** nvcc, `CMAKE_CUDA_ARCHITECTURES=120a-real` (`sm_120a`), flash-attention ON |
| Code commits (pushed) | Code integration commit `81d228fb4f466575a19db0fd9007bec53571a359` (parent history `6724b27`, `2eaa968`); benchmark scripts + docs commit `539e866744dc1e1b519ad3edf47dc9fe0ed46f4d`; evidence/docs commit is HEAD of `main` |
| Target model | `Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf` — **13,869,830,208 bytes**, SHA-256 `535aa8fef7976471f0df733fa3faeb5933318daf646bc75f33d72e417799cfd6` |
| DFlash drafter | `dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf` — **1,626,199,360 bytes**, SHA-256 `6e919e184030ee1ab021c9abbba3ab34d76a26f0ae8470048b9a5bdfca560cd5` |
| `llama-server.exe` SHA-256 | `f69a146ca3880dd940a3bf4b4e2f54fb838a3b83d5bd34e546e8aa6f9545a545` |
| `test-tiered-cache.exe` SHA-256 | `a720206cdd9c40a4f03ce32aa7c30b9053e0838d9e322ef517153201de064aa5` |

### Fresh unit-test execution for this evidence package

We re-ran the compiled unit test binary while packaging this evidence (exit code `0`):

```
test-tiered-cache: all checks passed
```

(`test-tiered-cache` covers cold `int8` and `fp16` modes, ring spill, `truncate` tail cut correctness and byte preservation of surviving cold records, and `save_state`/`load_state` round-trips; source in `tests/test-tiered-cache.cpp`.)

---

## 3. One-command offline verification (no GPU required)

From a clone of this repo:

```bash
python hkv/evidence/verify_results.py
```

Expected exit code: `0`. It recomputes and prints all summary metrics directly from `hkv/evidence/raw/*.json` and asserts consistency (e.g., `fp16` cold `<1e-9` probability difference vs stock `f16`, `23/48` vs `47/48` compaction counts, L2 VRAM reduction `>=1,200 MiB`, true `n_ctx=1,048,576` on 1M runs). Our own run's captured stdout is committed at [`evidence/verification_output.txt`](evidence/verification_output.txt).

To verify file integrity against the SHA-256 manifest in PowerShell:

```powershell
$ev = ".\hkv\evidence"
Get-Content "$ev\MANIFEST.sha256" | Where-Object { $_ -and -not $_.StartsWith('#') } | ForEach-Object {
    $hash, $rel = $_ -split '\s+', 2
    $actual = (Get-FileHash (Join-Path $ev $rel) -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $hash) { Write-Error "MISMATCH: $rel" }
}
Write-Output "Manifest check complete."
```

To verify unit tests on your own build:

```bash
cmake --build build --target test-tiered-cache
./build/bin/test-tiered-cache.exe    # from a writable working directory
```

---

## 4. Live GPU reproduction on your own machine

All benchmark scripts are in [`benchmarks/`](benchmarks/). They launch `llama-server` from `build/bin/`, bind only **port `8095`**, terminate their child processes in `finally` blocks, and keep cold `.kv` files inside `scratch/`. Build with `hkv/scripts/configure.bat` and `hkv/scripts/build-server.bat` first.

Set environment variables once:
```powershell
$env:HKV_MODEL = "C:\models\Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf"
$env:HKV_MODEL_DIR = "C:\models"        # folder containing Espresso GGUF and DFlash-Lean drafter GGUF
$env:HKV_CUDA_BIN = "C:\path\to\cuda\bin\x64"  # only if CUDA DLLs are not already on PATH
```

| To reproduce... | Run (from repo root) | Approx duration | Writes (overwrites local copy only; committed evidence is untouched) |
|---|---|---|---|
| Unit tests | `./build/bin/test-tiered-cache.exe` | < 2 s | scratch `.kv` in CWD (clean up after) |
| Cold `fp16` vs `int8` degradation | `python hkv/benchmarks/degradation_bench.py` | ~15–25 min | `scratch/degradation_results.json` |
| Long-context 64k/124k/150k recall | `python hkv/benchmarks/longctx_bench.py` | several hours on Phase-1 paths | `scratch/longctx_results.json` |
| State save/wipe/restore + confusable codes | `python hkv/benchmarks/stress_and_state.py` | ~20 min | `scratch/stress_and_state_results.json` |
| 2A non-spec speed (64k/124k/150k) | `python hkv/benchmarks/speed_bench_v2.py` | ~45–60 min | `scratch/speed_bench_v2.json` |
| DFlash-2 compatibility & speed | `python hkv/benchmarks/test_dflash_compat.py` | ~5–8 min | `scratch/dflash_compat_results.json` |
| Compaction vs tiered (hard 48 codes) | `python hkv/benchmarks/test_compaction_hard.py` | ~15–25 min | `scratch/compaction_hard_results.json` |
| L2 v2 + residuals VRAM/speed/recall | `python hkv/benchmarks/test_l2v2.py` | ~15 min | `scratch/l2v2_results.json` |
| L2 + DFlash speed (current fixed build) | `python hkv/benchmarks/test_l2_dflash.py` | ~3 min | `scratch/l2_dflash_results.json` |
| True 1M context load test | `python hkv/benchmarks/test_1m_load.py` | ~2–3 min | `scratch/load1m_results.json` |

Note: the scripts inside `hkv/benchmarks/` are sanitized versions of the scripts that produced the committed JSONs — paths replaced by `HKV_*` environment variables; logic and prompts unchanged. If you run them in a fresh directory, compare your new `scratch/*.json` against the committed `hkv/evidence/raw/*.json`.

---

## 5. Claim-by-claim proof map (with verbatim excerpts)

### A. Cold `fp16` equals stock `f16`; `int8` cold is far closer than stock `q4_0`

- **Raw file:** `evidence/raw/degradation_results.json` (keys `stock_f16`, `stock_q4`, `hkv_fp16`, `hkv_int8`, then context length `"8000"`, `"28000"`, then needle name).
- **Recomputed result:**
  - `hkv_fp16` vs `stock_f16`: **4/4 byte-identical greedy `content` strings at both 8k and 28k**, `max top-token prob diff = 0.00000` (exact `p_expected` equality, e.g., `0.816029` at 8k and `0.842724` at 28k).
  - `hkv_int8` at 28k (`amber`): `p_expected = 0.839583` vs `stock_f16` `0.842724` — an absolute probability shift of **0.00314 (0.31 percentage points)** — and greedy output `FALCON-8041` still exact.
  - `stock_q4` at 28k (`amber`): `p_expected = 0.743956` — a **0.09877 (9.88 percentage points)** shift from F16, and byte-identical greedy output on only **1/4** queries. So on this measure `int8` cold is ~31x closer to F16 than stock `q4_0` KV.
- **Note on `hit=3/4` at 8k across *all* arms:** one of the four probes at 8k did not pass its strict hit predicate even on `stock_f16` (all 4 arms got identical `3/4`); we never claimed `fp16` cold improved recall over F16 — we claimed it *matches* F16 exactly, which the JSON proves (`4/4` identical strings).

### B. Long-context needle recall to 150k tokens, and Phase-1 speed cost

- **Raw file:** `evidence/raw/longctx_results.json` (+ `longctx_summary.txt`).
- **Recall:** all four tested needles (`amber`, `violet`, `delta`, `reactor`) returned `hit=true` (verbatim `FALCON-8041` and companions in `content`) on `stock_q4_160`, `hkv_fp16_160`, and `hkv_int8_160` at **64k, 124k, and 150k** (`doc_len = 64,069`, `124,069`, `150,069`). Example `content`: `"FALCON-8041\n\nThe vault access code for project amber is FALCON-8041..."`.
- **Phase-1 speed cost (why 2A was needed):** `predicted_per_second` on `hkv_fp16_160` decode was **0.39 tok/s** at 64k, **0.20 tok/s** at 124k, **~0.17 tok/s** at 150k (and first-prompt prefill wall ~167s at 64k to ~750s at 150k), because Phase 1 re-uploaded the entire cold+hot history to GPU staging every step.

### C. Live slot state save -> wipe -> restore

- **Raw file:** `evidence/raw/stress_and_state_results.json` -> `state_restore`.
- **Verbatim values:**
  ```json
  {"before_content": "FALCON-8041", "after_restore_content": "FALCON-8041", "identical_greedy": true, "n_saved": 8045, "n_written": 438105012, "n_restored": 8045, "n_read": 438105012}
  ```
  `n_written = n_restored = 438,105,012` bytes (~418 MiB serialized state blob) round-tripped, and greedy generation after wiping and restoring reproduced the exact pre-save code `FALCON-8041`.
- **8-code confusable probe** (`confusable_28k`): all 4 modes scored `8/8` exact first-line matches (`KX-4821` etc.).

### D. 2A fixed-row staging speed vs non-spec stock

- **Raw files:** `evidence/raw/speed_bench_v2.json` and `2a_speed_results.json` (+ `speed_bench_v2_summary.txt`).
- **Exact measured decode `dec_tps`** (queries 2–4, warm incremental cache):
  - 64k: stock `45.61 / 45.66 / 45.62` vs HKV `int8` `44.45 / 44.70 / 44.82` (~98% of stock).
  - 124k: stock `39.15 / 39.12 / 39.18` vs HKV `int8` `38.36 / 38.16 / 38.29` (~98%).
  - 150k: stock `36.87 / 36.83 / 36.79` vs HKV `int8` `35.89 / 36.06 / 35.92` (~98%).
  - Cold prefill `prefill_tps` on `amber` (`cache_prompt=false`): stock `2320.4 / 2065.5 / 1958.5` vs HKV `int8` `1731.4 / 1503.7 / 1420.6` tok/s (~74–75%).
- In `2a_speed_results.json` (separate 28k and 150k runs): `predicted_per_second` = **52.93** (`fp16` 28k), **52.77** (`int8` 28k), **32.67** (`int8` 150k), all returning `FALCON-8041`.

### E. DFlash-2 speed after async readback (#3)

- **Raw files:** `evidence/raw/dflash_compat_results.json`, plus full server logs `dflash_stock.server.log` and `dflash_tiered.server.log`.
- **Recomputed `predicted_per_second` (`tok/s`):**

  | Request | Stock KV + DFlash | Tiered full cold + DFlash | Ratio |
  |---|---|---|---|
  | `long_q1` (26,095-token prompt, 200 gen) | **235.29** (prefill 2,252.81) | **186.27** (prefill 1,774.91) | 79.2% |
  | `long_q2_reuse` (15 new tokens, cache reused, 120 gen) | **285.83** | **276.57** | **96.8%** |
  | `short` (21 prompt tokens, 256 gen) | **156.28** | **163.57** | 104.7% |

- **Verbatim server log lines (`raw/dflash_tiered.server.log`):**
  ```
  0.21.346.362 I slot print_timing: id  0 | task 0 |        eval time =    1068.32 ms /   200 tokens (    5.37 ms per token,   186.27 tokens per second)
  0.21.346.370 I slot print_timing: id  0 | task 0 | draft acceptance = 0.35095 (  166 accepted /   473 generated), mean len =  6.03
  0.22.443.557 I slot print_timing: id  0 | task 88 |        eval time =     430.27 ms /   120 tokens (    3.62 ms per token,   276.57 tokens per second)
  0.22.443.564 I slot print_timing: id  0 | task 88 | draft acceptance = 0.52239 (  105 accepted /   201 generated), mean len =  8.50
  ```
- **Portside reference baseline:** `docs/BASELINE-portside-espresso.md` (copied at `results/BASELINE-portside-espresso.md`) records Portside's real launch config and our measurement of ~116 tok/s median decode across 54 real turns from its server log (that external log is not redistributed in this repo; the launch flags are documented verbatim so you can benchmark against your own daily driver).

### F. Compaction vs tiered: Round 1 tie and Round 2 separation

- **Raw files:** `compaction_results.json` (Round 1) and `compaction_hard_results.json` (Round 2).
- **Round 1:** 16/16 verbatim and 4/4 gist on all 3 arms. The final 4th summary was **708 tokens** (`compaction_details[3].summary_tokens = 708`) — preserved in raw JSON in full. It fit easily because the prompt and summary format explicitly enumerated the fact categories.
- **Round 2** (48 random codes across 4 segments, generic <350-word summary prompt, 4 iterative summary-of-summaries compactions):

  | Arm | Verbatim exact (`kind="verbatim"`) | Segment 1 verbatim | Gist (`kind="gist"`) | Live context size |
  |---|---|---|---|---|
  | `full_stock` | **48/48** | 12/12 | 3/4 (see footnote) | 71,423 tokens (`raw_len`) |
  | `tiered_full` (HKV `int8` cold) | **47/48** | 12/12 | 3/4 | 71,423 tokens (`raw_len`) |
  | `compacted_iterative` | **23/48 (47.9%)** | **0/12** | 3/4 | **1,206 tokens** (`final_context_tokens`) |

  - *Footnote on gist scoring:* raw `hit` field checks substring containment of `expected`. The 4th gist item had `expected="three"` and `full_stock` answered `"3"` (`hit=false`), which the earlier report counted as semantically correct (4/4). Compaction answered `"The exact token/value is not known from the provided context."` on item 4. We disclose both numbers here; raw `hit` booleans are unaltered in JSON.
  - **Verbatim confabulation examples from raw JSON** (`seg=1`, `kind="verbatim"`):

    | Expected code | Code returned by model after iterative compaction | `hit` |
    |---|---|---|
    | `TKN-NITR-1097` | `ID-NITR-3401` | `false` |
    | `KEY-UMBE-1308` | `REF-UMBE-3612` | `false` |
    | `ID-DELT-1519` | `TKN-DELT-2671` | `false` |
    | `REF-KEST-1730` | `TKN-KEST-2882` | `false` |
    | `SIG-RAVE-1941` | `TKN-RAVE-3093` | `false` |
    | `CHK-AMBE-2152` | `ID-AMBE-3304` | `false` |

  - **Mechanism proven inside `comp_log` of the same JSON:** the round-1 summary of segment 1 actually contained all 12 correct codes (`nitro-0 TKN-NITR-1097`, etc.). On round 3, merging segment summaries into a bounded summary **cross-contaminated codes across segments** — segment 3's summary line reads `nitro-10 ID-NITR-3401, umber-11 REF-UMBE-3612` (colliding labels with segment 1's `nitro` and `umber`), overwriting the surviving exact strings. That corrupted text is then what the model sees and quotes. Tiered cold KV never overwrites those cold vectors with a summary.

### G. L2 bounded VRAM, moment residuals, and sparse confabulation

- **Raw files:** `l2_results.json`, `l2v2_results.json` (+ `l2v2_summary.txt`).
- **VRAM samples (`nvidia-smi` total GPU `memory.used` MiB at `-c 262144`, recorded in JSON):**
  - Full staging reference: `used_mib = 14796.0` (idle desktop `idle_mib = 1081.0`, delta `13,715 MiB`).
  - L2 v1 (`2048` slots): `used_mib = 13500.0`.
  - L2 v2 (`2048` slots, `256` residual rows): `used_mib = 13496.0` — **1,300 MiB lower** than full staging.
- **24k needle benchmark (`ref_full` vs L2 v2 modes):**
  - `ref_full`: 4/4 hits, decode `53.16 / 53.59 / 53.49 / 53.59` tok/s, `prefill_amber_tps = 1867.8`.
  - `l2v2_2048_res0` (`res=0`): 3/4 hits, decode `~45.3` tok/s, prefill `1557.6` tok/s. JS divergence (nats, recomputed by `verify_results.py` from saved `dist` dicts) vs `ref_full`: `amber=0.3422`, `violet=0.3648`, `delta=0.0902`, `reactor=0.1077`.
  - `l2v2_2048_res128` (`res=128`): 3/4 hits, decode `~42.2–43.5` tok/s, prefill `1490.8` tok/s. JS divergences: `amber=0.3561`, `violet=0.1093` (down from 0.3648!), `delta=0.0899`, `reactor=0.0498` (down from 0.1077!). This is direct numeric proof that residuals reduced background distribution divergence (`violet` and `reactor`) while **not rescuing the missed `amber` needle** (`0.3422 -> 0.3561`).
  - **Verbatim missed-needle confabulations from `l2v2_results.json`:**
    - `l2v2_2048_res0/queries/amber/content`:
      > `The vault access code for project amber is **AMBER-7741**.` (expected `FALCON-8041`; `dist` shows top token `954` = `"The"` at `0.5094` vs token `50` = `"F"` at `0.0771`)
    - `l2v2_2048_res128/queries/amber/content`:
      > `The vault access code for project amber is **AMBER-4821**.`

### H. L2 + DFlash after rollback cache-preservation fix (#1)

- **Raw file:** `l2_dflash_results.json` (post-fix run on the fixed build).
- **Values:**
  - `l2dflash_2048_r0`: `long_q1` decode **120.49 tok/s** (prefill 1,418.9 t/s, `has_code=true`), `follow` **102.86 tok/s** (`has_code=true`, wall 1.93s), `short` **116.17 tok/s**; total GPU used `15,206 MiB` (with DFlash drafter loaded).
  - `l2dflash_2048_r128`: `long_q1` **109.62 tok/s** (`has_code=true`), `follow` **92.59 tok/s** (`has_code=true`), `short` **158.39 tok/s**.
- *Transparency on pre-fix numbers:* the pre-fix `19.1 / 11.3` tok/s run overwrote `l2_dflash_results.json` earlier in the session, and was then overwritten by the post-fix JSON committed here. Pre-fix `19.1/11.3` and `20.6/11.8` values (plus post-fix values) are recorded together with timestamps and analysis in [`results/RESULTS-l2v2-residuals.md`](results/RESULTS-l2v2-residuals.md) §4–§5. Similarly, pre-#3 async readback DFlash numbers (`~74` / `~108` tok/s) are documented in [`results/RESULTS-dflash-compat.md`](results/RESULTS-dflash-compat.md). We keep that distinction explicit rather than pretending overwritten intermediate files still exist.

### I. True 1M context load (`-c 1048576`)

- **Raw files:** `load1m_results.json` and three complete startup logs `load1m-*.log`.
- **Startup logs (verbatim, confirming true `n_ctx_slot` with `--fit off`):**
  ```
  load1m-L2_tiered_1m.log:             0.04.114.243 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 1048576, kv_unified = 'false'
  load1m-Stock_full_offload_q4_1m.log: 0.04.034.245 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 1048576, kv_unified = 'false'
  load1m-Stock_no_kv_offload_q4_1m.log:0.03.976.637 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 1048576, kv_unified = 'false'
  ```
- **`/props` and `nvidia-smi` values in `load1m_results.json`:**
  - L2 tiered: `props_n_ctx = 1048576`, `healthy=true`, `load_or_exit_time_s=4.58`, `gpu_used_after_load_mib=13404.0` (idle `1085.0`), tiny prompt decode `56.68 tok/s`, reasoning tail ended with `"The capital of Japan is Tokyo."`.
  - Stock `q4_0` GPU: `props_n_ctx = 1048576`, `gpu_used_after_load_mib=15569.0`, tiny prompt `predicted_per_second = 3.788` tok/s (`tiny_wall_s = 46.21` including prefill/queue overhead).
  - Stock `--no-kv-offload`: `props_n_ctx = 1048576`, `gpu_used_after_load_mib=14837.0`, tiny prompt `43.07` tok/s.
- *Drafter note:* DFlash drafter weights were **not** loaded in this 1M load test (common flags do not include `--model-draft`). All three generated normal English reasoning (visible in `tiny_prompt_reasoning_tail`; Glimmer spent its 160-token `max_tokens` budget in `reasoning_content`, so `content` field was empty — a known Glimmer chat-template trait).

### J. Mini Portside-style tool+gate+review loop (null result, published honestly)

- **Raw files:** `agent_loop_results.json` (round 1) and `agent_loop_v2_results.json` (round 2).
- **Result:** both rounds ended with all four arms (`full_stock`, `compaction`, `tiered_full`, `tiered_l2`) passing unit gates (`main_gate=True`) and owner chat-only rules (`main_chat_only=True`), before and after partial-brief and full-brief reviews.
- We **did not** get a clean "L2 forgets -> review recovers it" arc:
  - Round 1 had script artifacts (probe `max_tokens=120` consumed by thinking -> empty `content`; deliverables written to disk on steps 4–5 before context pressure; summary input clipped per message).
  - Round 2 fixed those, but Glimmer's compaction summary retained the exact owner strings verbatim, and the model strongly preferred issuing `read` tool calls rather than answering from memory (see `raw_recall_txt` in round 2 JSON: `'{"cmd": "read", "path": "test_suite.py"}'`).
  - What round 2 *did* measure honestly: deliverable wall time (`20.18s` stock, `25.3s` compaction, `44.33s` tiered_full non-spec, `152.49s` tiered_l2 non-spec host selection overhead) and prompt tokens processed.

---

## 6. Summary of why you can trust (and check) these numbers

1. **Unedited raw data is in the repo:** probabilities, timings, token counts, model text, and `nvidia-smi` MiB numbers are in plain JSON/log files — not just claimed in prose tables.
2. **Reproducible offline recomputation:** `verify_results.py` derives the tables from those JSONs and passes on a fresh clone.
3. **Reproducible live on hardware:** every script and launch flag used is in the repo, plus exact SHA-256 hashes of the model GGUFs, binaries, and GPU driver version so configuration differences can be ruled out.
4. **Failures and null results are included:** L2's `AMBER-7741`/`AMBER-4821` hallucinations, compaction's fake codes and `comp_log` contamination, Phase-1's 0.2 tok/s decode, and the null agent-loop result are all committed alongside the wins.
