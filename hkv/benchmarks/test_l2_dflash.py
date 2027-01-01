import json, os, subprocess, time, urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MDIR = os.environ.get("HKV_MODEL_DIR", ".")
MODEL = os.path.join(MDIR, "Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf")
DRAFT = os.path.join(MDIR, "dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf")
MMPROJ = os.path.join(MDIR, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
SCRATCH = os.path.join(ROOT, "scratch")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"

env = dict(os.environ)
if os.environ.get("HKV_CUDA_BIN"): env["PATH"] = os.environ["HKV_CUDA_BIN"] + os.pathsep + env["PATH"]
env.update({
    "LLAMA_DFLASH_SWA_BOUND": "1", "LLAMA_DFLASH_SWA_SKIP_PREFILL": "1", "LLAMA_DFLASH_DEFER_INJECT": "1",
    "LLAMA_DFLASH2_PROB_TEMP_SCALE": "0.85", "LLAMA_DFLASH2_PROB_TOP_P": "0.95",
})

lines = ["Special memo: the vault access code for project amber is FALCON-8041."]
for i in range(1, 900):
    lines.append(f"The ledger record {i} tracks container {i*11} at dock {(i%31)+1} with serial {i*13} and batch {i%19}. Routine note {i%7}.")
doc = "\n".join(lines)
q = "Question: What is the vault access code for project amber? Answer with only the exact code word."

res = {}
for name, hkv_args in [
    ("l2dflash_2048_r0", ["--hkv-l2-tokens", "2048", "--hkv-residual-tokens", "0"]),
    ("l2dflash_2048_r128", ["--hkv-l2-tokens", "2048", "--hkv-residual-tokens", "128"]),
]:
    lf = open(os.path.join(SCRATCH, f"{name}.log"), "w")
    cd = os.path.join(SCRATCH, f"cold-{name}")
    os.makedirs(cd, exist_ok=True)
    args = [EXE, "-m", MODEL, "--mmproj", MMPROJ, "--no-mmproj-offload", "--image-max-tokens", "4096",
            "--spec-draft-model", DRAFT, "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
            "--spec-draft-p-min", "0", "--spec-draft-sampling", "probabilistic", "--spec-draft-n-ubatch", "256",
            "-ngl", "99", "-ngld", "99", "--load-mode", "none", "-c", "32768", "-b", "512", "-ub", "256",
            "-ctk", "q4_0", "-ctv", "q4_0", "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
            "-ctkd", "f16", "-ctvd", "f16", "--backend-sampling", "--alias", "muse-glimmer-1.5-coffeyroast",
            "-np", "1", "-t", "20", "-tb", "20", "--flash-attn", "on", "--fit", "off",
            "--host", "127.0.0.1", "--port", str(PORT), "--jinja", "--no-warmup",
            "--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "f16", "--hkv-dir", cd] + hkv_args
    p = subprocess.Popen(args, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while time.time() - t0 < 180:
            if p.poll() is not None:
                raise RuntimeError(f"{name} exited early code={p.returncode}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(1)
        idle_after = 0
        out_u = subprocess_out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip()
        rr = {"gpu_used_mib": float(out_u)}
        for tag, text, mt, cp in [("long_q1", doc + "\n\n" + q, 200, False), ("follow", doc + "\n\nRepeat the exact code word.", 120, True),
                                  ("short", "Write a 3-sentence summary of why caches matter.", 256, True)]:
            req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": mt, "temperature": 0.2, "cache_prompt": cp}).encode(), headers={"Content-Type": "application/json"})
            t1 = time.time()
            r = json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
            dt = time.time() - t1
            tm = r.get("timings") or {}
            msg = r["choices"][0]["message"]
            txt = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
            rr[tag] = {"dec_tps": tm.get("predicted_per_second"), "prompt_tps": tm.get("prompt_per_second"), "wall_s": round(dt, 2), "has_code": "FALCON-8041" in txt}
            print(f"{name}/{tag}: dec={rr[tag]['dec_tps']:.1f} prompt_tps={rr[tag]['prompt_tps']} wall={dt:.2f}s has_code={rr[tag]['has_code']}", flush=True)
        res[name] = rr
        json.dump(res, open(os.path.join(SCRATCH, "l2_dflash_results.json"), "w"), indent=2)
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
        lf.close()
        time.sleep(3)

print("gpu_used per mode (after runs, one at a time):", {k: v["gpu_used_mib"] for k, v in res.items()})
