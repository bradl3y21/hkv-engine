import json
import os
import subprocess
import time
import urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MDIR = os.environ.get("HKV_MODEL_DIR", ".")
MODEL = os.path.join(MDIR, "Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf")
MMPROJ = os.path.join(MDIR, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
DRAFT = os.path.join(MDIR, "dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf")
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


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# ~18k-token prompt with buried code
lines = ["Special memo: the vault access code for project amber is FALCON-8041."]
for i in range(1, 900):
    lines.append(f"The ledger record {i} tracks container {i*11} at dock {(i%31)+1} with serial {i*13} and batch {i%19}. Routine note {i%7}.")
doc = "\n".join(lines)
question = "Question: What is the vault access code for project amber? Answer with only the exact code word."

out = {}
for name, use_hkv in [("dflash_stock", False), ("dflash_tiered", True)]:
    log(f"=== DFlash test {name} ===")
    lf = open(os.path.join(SCRATCH, f"{name}.server.log"), "w")
    env = dict(base_env)
    env.update(TUNED_ENV)
    args = [
        EXE, "-m", MODEL,
        "--mmproj", MMPROJ, "--no-mmproj-offload", "--image-max-tokens", "4096",
        "--spec-draft-model", DRAFT,
        "--spec-type", "draft-dflash2",
        "--spec-draft-n-max", "15",
        "--spec-draft-p-min", "0",
        "--spec-draft-sampling", "probabilistic",
        "--spec-draft-n-ubatch", "256",
        "-ngl", "99", "-ngld", "99",
        "--load-mode", "none",
        "-c", "32768", "-b", "512", "-ub", "256",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
        "-ctkd", "f16", "-ctvd", "f16",
        "--backend-sampling",
        "--alias", "muse-glimmer-1.5-coffeyroast",
        "-np", "1", "-t", "20", "-tb", "20",
        "--flash-attn", "on", "--fit", "off",
        "--host", "127.0.0.1", "--port", str(PORT), "--jinja", "--no-warmup",
    ]
    if use_hkv:
        cd = os.path.join(SCRATCH, "cold-dflash-tiered")
        os.makedirs(cd, exist_ok=True)
        args += ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache", "--hkv-dir", cd]

    p = subprocess.Popen(args, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
    res = {"use_hkv": use_hkv}
    try:
        healthy = False
        t0 = time.time()
        while time.time() - t0 < 240:
            if p.poll() is not None:
                log(f"{name} server exited during startup code={p.returncode}")
                res["startup_error_code"] = p.returncode
                break
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        healthy = True
                        break
            except Exception:
                pass
            time.sleep(1)
        log(f"{name} healthy={healthy} load_s={time.time()-t0:.1f}s")
        res["healthy"] = healthy

        if healthy:
            for tag, prompt_text, max_tok in [
                ("long_q1", doc + "\n\n" + question, 200),
                ("long_q2_reuse", doc + "\n\nQuestion: Repeat the exact code word from the special memo.\nAnswer:", 120),
                ("short", "Write a 3-sentence summary of why caches matter in computing.", 256),
            ]:
                tq = time.time()
                try:
                    r = post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": prompt_text}],
                        "max_tokens": max_tok,
                        "temperature": 0.2,
                        "cache_prompt": (tag != "long_q1"),
                    }, timeout=600)
                    dt = time.time() - tq
                    tm = r.get("timings") or {}
                    msg = r["choices"][0]["message"]
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    res[tag] = {
                        "wall_s": round(dt, 2),
                        "usage": r.get("usage"),
                        "predicted_per_second": tm.get("predicted_per_second"),
                        "prompt_per_second": tm.get("prompt_per_second"),
                        "predicted_n": tm.get("predicted_n"),
                        "prompt_n": tm.get("prompt_n"),
                        "content": content[:800],
                        "reasoning_tail": reasoning[-300:],
                        "has_code": "FALCON-8041" in (content + reasoning),
                    }
                    log(f"{name}/{tag}: dec_tps={res[tag]['predicted_per_second']} prompt_tps={res[tag]['prompt_per_second']} wall={dt:.1f}s has_code={res[tag]['has_code']} content={content!r}")
                except Exception as e:
                    log(f"{name}/{tag} request FAILED: {e}")
                    res[tag] = {"error": str(e)}
                json.dump(out | {name: res}, open(os.path.join(SCRATCH, "dflash_compat_results.json"), "w", encoding="utf-8"), indent=2)
    except Exception as e:
        log(f"{name} runner exception: {e}")
        res["exception"] = str(e)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except Exception:
                p.kill()
                p.wait(timeout=20)
        lf.close()
        time.sleep(5)
        # Grab relevant server log lines
        s_lines = open(os.path.join(SCRATCH, f"{name}.server.log"), encoding="utf-8", errors="replace").read().splitlines()
        interesting = [l for l in s_lines if ("acceptance" in l or "eval time =" in l or "ERROR" in l or "error" in l.lower() or "hkv_tiered" in l or "speculative" in l.lower())]
        res["server_log_excerpts"] = interesting[-30:]
        out[name] = res
        json.dump(out, open(os.path.join(SCRATCH, "dflash_compat_results.json"), "w", encoding="utf-8"), indent=2)

log("DFLASH COMPAT TEST COMPLETE")
