import json
import os
import shutil
import subprocess
import time
import urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MDIR = os.environ.get("HKV_MODEL_DIR", ".")
MODEL = os.path.join(MDIR, "Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf")
DRAFT = os.path.join(MDIR, "dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf")
MMPROJ = os.path.join(MDIR, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
SCRATCH = os.path.join(ROOT, "scratch")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"

base_env = dict(os.environ)
if os.environ.get("HKV_CUDA_BIN"): base_env["PATH"] = os.environ["HKV_CUDA_BIN"] + os.pathsep + base_env["PATH"]
TUNED_ENV = {
    "LLAMA_DFLASH_SWA_BOUND": "1",
    "LLAMA_DFLASH_SWA_SKIP_PREFILL": "1",
    "LLAMA_DFLASH_DEFER_INJECT": "1",
    "LLAMA_DFLASH2_PROB_TEMP_SCALE": "0.85",
    "LLAMA_DFLASH2_PROB_TOP_P": "0.95",
}

LINES = ["Special memo: the vault access code for project amber is FALCON-8041."]
for i in range(1, 900):
    LINES.append(f"The ledger record {i} tracks container {i*11} at dock {(i%31)+1} with serial {i*13} and batch {i%19}. Routine note {i%7}.")
DOC = "\n".join(LINES)
NEEDLE_Q = "Question: What is the vault access code for project amber? Answer with only the exact code word."


def gpu_used():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())


def post(path, body, timeout=90):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


COMMON = [
    EXE, "-m", MODEL, "-c", "1048576",
    "-ngl", "99", "-ngld", "99", "--load-mode", "none",
    "-b", "512", "-ub", "256",
    "-ctk", "q4_0", "-ctv", "q4_0",
    "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
    "--flash-attn", "on", "--fit", "off",
    "-np", "1", "-t", "20", "-tb", "20",
    "--host", "127.0.0.1", "--port", str(PORT), "--jinja", "--no-warmup",
]

DFLASH_ARGS = [
    "--spec-draft-model", DRAFT,
    "--spec-type", "draft-dflash2",
    "--spec-draft-n-max", "15",
    "--spec-draft-p-min", "0",
    "--spec-draft-sampling", "probabilistic",
    "--spec-draft-n-ubatch", "256",
    "-ctkd", "f16", "-ctvd", "f16",
    "--backend-sampling",
]

MMPROJ_ARGS = ["--mmproj", MMPROJ, "--no-mmproj-offload", "--image-max-tokens", "4096"]

L2_ARGS = ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-stage-dtype", "f16"]

cases = [
    ("1_L2_1M_no_draft", COMMON + L2_ARGS, False),
    ("2_L2_1M_DFlash_mmproj", COMMON + MMPROJ_ARGS + DFLASH_ARGS + L2_ARGS, True),
    ("3_Stock_1M_DFlash_mmproj", COMMON + MMPROJ_ARGS + DFLASH_ARGS, True),
    ("4_Stock_RAMKV_1M_DFlash_mmproj", COMMON + ["--no-kv-offload"] + MMPROJ_ARGS + DFLASH_ARGS, True),
]

out = {}
out_path = os.path.join(SCRATCH, "load1m_v2_results.json")

for name, args, use_tuned_env in cases:
    cold_dir = os.path.join(SCRATCH, "cold-load1m-v2", name)
    if os.path.exists(cold_dir):
        shutil.rmtree(cold_dir)
    os.makedirs(cold_dir, exist_ok=True)
    if "--hkv-tiered" in args:
        args = args + ["--hkv-dir", cold_dir]

    idle_mib = gpu_used()
    logp = os.path.join(SCRATCH, f"load1mv2-{name}.log")
    lf = open(logp, "w")
    env = dict(base_env)
    if use_tuned_env:
        env.update(TUNED_ENV)
    print(f"\n=== START {name} (idle GPU used {idle_mib} MiB) ===", flush=True)
    p = subprocess.Popen(args, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
    entry = {"idle_gpu_mib": idle_mib, "healthy": False, "requests": {}}
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            if p.poll() is not None:
                entry["startup_exit_code"] = p.returncode
                entry["startup_fail_s"] = round(time.time() - t0, 2)
                break
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        entry["healthy"] = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        entry["load_time_s"] = round(time.time() - t0, 2)
        print(f"{name}: healthy={entry['healthy']} load_s={entry['load_time_s']} exit={entry.get('startup_exit_code')}", flush=True)

        if entry["healthy"]:
            with urllib.request.urlopen(BASE + "/props", timeout=20) as r:
                props = json.loads(r.read().decode())
            dgs = props.get("default_generation_settings") or {}
            entry["props_n_ctx"] = dgs.get("n_ctx") or props.get("n_ctx")
            entry["gpu_used_after_load_mib"] = gpu_used()
            entry["gpu_free_after_load_mib"] = 16303.0 - entry["gpu_used_after_load_mib"]
            print(f"{name}: n_ctx={entry['props_n_ctx']} gpu_after_load={entry['gpu_used_after_load_mib']} MiB", flush=True)

            reqs = [
                ("short", "Write a 3-sentence summary of why caches matter in computing.", 256),
                ("needle_18k_q1", DOC + "\n\n" + NEEDLE_Q, 200),
                ("needle_follow", DOC + "\n\nQuestion: Repeat the exact code word from the special memo.\nAnswer:", 120),
            ]
            for tag, prompt_txt, mt in reqs:
                tq = time.time()
                r_entry = {}
                try:
                    r = post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": prompt_txt}],
                        "max_tokens": mt, "temperature": 0.2, "cache_prompt": True,
                    }, timeout=90)
                    dt = time.time() - tq
                    msg = r["choices"][0]["message"]
                    tm = r.get("timings") or {}
                    r_entry = {
                        "ok": True, "wall_s": round(dt, 2),
                        "dec_tps": tm.get("predicted_per_second"),
                        "prompt_tps": tm.get("prompt_per_second"),
                        "prompt_n": tm.get("prompt_n"),
                        "content_head": (msg.get("content") or "")[:160],
                        "reasoning_tail": (msg.get("reasoning_content") or "")[-160:],
                        "has_code": "FALCON-8041" in ((msg.get("content") or "") + (msg.get("reasoning_content") or "")),
                        "gpu_used_mib": gpu_used(),
                    }
                    print(f"  {tag}: dec={r_entry['dec_tps']} prefill={r_entry['prompt_tps']} wall={r_entry['wall_s']}s has_code={r_entry['has_code']} gpu={r_entry['gpu_used_mib']}", flush=True)
                except Exception as e:
                    r_entry = {"ok": False, "wall_s": round(time.time() - tq, 2), "error": str(e), "gpu_used_mib": gpu_used()}
                    print(f"  {tag} ERROR: {e}", flush=True)
                entry["requests"][tag] = r_entry
                if not entry["healthy"] or p.poll() is not None:
                    break
    except Exception as e:
        entry["outer_error"] = str(e)
        print(f"{name} outer error: {e}", flush=True)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except Exception:
                p.kill()
                p.wait(timeout=20)
        lf.close()
        time.sleep(6)
        entry["gpu_used_after_stop_mib"] = gpu_used()
        out[name] = entry
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
        if os.path.exists(cold_dir):
            shutil.rmtree(cold_dir, ignore_errors=True)

        log_text = open(logp, encoding="utf-8", errors="replace").read()
        keep = [l for l in log_text.splitlines() if any(k in l.lower() for k in ["n_ctx_slot", "kv buffer", "compute buffer", "out of memory", "oom", "error", "failed", "draft", "exceed", "shared memory", "alloc"])]
        entry["log_highlights"] = keep[-25:]
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
        print(f"{name} stopped. GPU used now: {entry['gpu_used_after_stop_mib']} MiB", flush=True)

print("\n================ SUMMARY ================")
for name, e in out.items():
    print(name, "healthy=", e.get("healthy"), "n_ctx=", e.get("props_n_ctx"), "gpu_load=", e.get("gpu_used_after_load_mib"),
          "short_dec=", (e["requests"].get("short") or {}).get("dec_tps"),
          "needle_dec=", (e["requests"].get("needle_18k_q1") or {}).get("dec_tps"),
          "has_code=", (e["requests"].get("needle_18k_q1") or {}).get("has_code"),
          "exit=", e.get("startup_exit_code"))
