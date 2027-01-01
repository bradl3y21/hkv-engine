import json
import math
import os
import subprocess
import time
import urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MODEL = os.environ.get("HKV_MODEL", 'Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf')
SCRATCH = os.path.join(ROOT, "scratch")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"

env = dict(os.environ)
if os.environ.get("HKV_CUDA_BIN"): env["PATH"] = os.environ["HKV_CUDA_BIN"] + os.pathsep + env["PATH"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpu_used_mib():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return float(out.strip())


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def tok(text):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": False}, timeout=120)["tokens"]


def js_div(d1, d2):
    keys = set(d1) | set(d2)
    s1, s2 = sum(d1.values()) or 1.0, sum(d2.values()) or 1.0
    j = 0.0
    for k in keys:
        a, b = d1.get(k, 0.0)/s1, d2.get(k, 0.0)/s2
        m = 0.5*(a+b)
        if a > 0:
            j += 0.5*a*math.log(a/m)
        if b > 0:
            j += 0.5*b*math.log(b/m)
    return j


FACTS = [
    ("amber", "FALCON", "Question: What is the vault access code for project amber?", "FALCON-8041"),
    ("violet", "Captain", "Question: Who is the harbor master of port violet?", "Valerius"),
    ("delta", "94", "Question: What is the backup frequency for station delta?", "94.7"),
    ("reactor", "BLUE", "Question: What is the emergency override phrase for reactor nine?", "BLUEBELL"),
]

cached = json.load(open(os.path.join(SCRATCH, "l2_doc24k.json"), encoding="utf-8"))
doc_ids, pos_map = cached["ids"], cached["pos"]


def start_server(name, ctx, extra):
    lf = open(os.path.join(SCRATCH, f"{name}.l2v2.log"), "w")
    args = [EXE, "-m", MODEL, "-c", str(ctx), "-b", "1024", "-ub", "512",
            "-ctk", "f16", "-ctv", "f16", "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
            "--flash-attn", "on", "-ngl", "99", "--fit", "off", "--parallel", "1",
            "--load-mode", "none", "--no-warmup", "-t", "20", "-tb", "20",
            "--host", "127.0.0.1", "--port", str(PORT)] + extra
    t0 = time.time()
    p = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        while time.time() - t0 < 180:
            if p.poll() is not None:
                raise RuntimeError(f"{name} exited early code={p.returncode}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        log(f"{name} healthy pid={p.pid} load_s={time.time()-t0:.1f}s")
                        return p, lf
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError(f"{name} health timeout")
    except Exception:
        if p.poll() is None:
            p.kill()
        p.wait()
        lf.close()
        raise


def stop(p, lf):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
            p.wait(timeout=20)
    lf.close()
    time.sleep(4)


out = {}
out_path = os.path.join(SCRATCH, "l2v2_results.json")

# 1. VRAM check at 256k context
for name, extra in [
    ("vram_ref_full_q4_256k", ["-ctk", "q4_0", "-ctv", "q4_0", "--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache", "--hkv-dir", f"{SCRATCH}/cold-v2-ref256"]),
    ("vram_l2v2_2048_res256_256k", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-residual-tokens", "256", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-v2-l2res256k"]),
]:
    idle = gpu_used_mib()
    p, lf = start_server(name, 262144, extra)
    try:
        r = post("/completion", {"prompt": "Tell me a one-sentence fact about oceans.", "n_predict": 32, "temperature": 0.0}, timeout=300)
        used = gpu_used_mib()
        tm = r.get("timings") or {}
        out[name] = {"idle_mib": idle, "used_mib": used, "delta_mib": round(used - idle, 1), "dec_tps": tm.get("predicted_per_second")}
        log(f"{name}: GPU used={used} MiB delta={used-idle:.1f} MiB dec_tps={out[name]['dec_tps']}")
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        stop(p, lf)

# 2. Quality + speed at 24k tokens
RUNS = [
    ("ref_full", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-v2-ref"]),
    ("l2v2_2048_res0", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-residual-tokens", "0", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-v2-2048r0"]),
    ("l2v2_2048_res128", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-residual-tokens", "128", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-v2-2048r128"]),
    ("l2v2_1024_res512", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "1024", "--hkv-residual-tokens", "512", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-v2-1024r512"]),
]

for name, extra in RUNS:
    log(f"=== RUN {name} ===")
    p, lf = start_server(name, 32768, extra)
    rr = {"queries": {}}
    try:
        hdr = [200022, 140680, 328, 76976, 200023]
        for qi, (k, word, qtext, check) in enumerate(FACTS):
            suf = tok("\n\n" + qtext + "\nAnswer:") + hdr
            r = post("/completion", {"prompt": doc_ids + suf, "n_predict": 32, "temperature": 0.0, "n_probs": 50,
                                     "cache_prompt": (qi > 0), "ignore_eos": True})
            content = r.get("content", "")
            tm = r.get("timings") or {}
            dist = {}
            p_exp = 0.0
            for t in (r.get("completion_probabilities")[0].get("top_logprobs") or []):
                dist[str(t["id"])] = math.exp(t["logprob"])
                if word.lower() in (t.get("token") or "").lower():
                    p_exp += math.exp(t["logprob"])
            pm = tm.get("prompt_ms") or 0.0
            pn = tm.get("prompt_n") or 0
            pteps = round(pn / (pm/1000.0), 1) if pm > 0 else None
            rr["queries"][k] = {"content": content, "hit": check in content, "p_expected": round(p_exp, 6),
                                "dec_tps": round(tm.get("predicted_per_second") or 0, 2),
                                "prefill_tps": pteps, "prompt_n": pn, "dist": dist}
            log(f"{name} {k}: hit={rr['queries'][k]['hit']} p_exp={p_exp:.4f} dec={rr['queries'][k]['dec_tps']} prefill={ptepts if False else pteps}(n={pn}) content={content!r}")
        out[name] = rr
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        stop(p, lf)

lines = []
names = ["ref_full", "l2v2_2048_res0", "l2v2_2048_res128", "l2v2_1024_res512"]
for name in names:
    q = out.get(name, {}).get("queries", {})
    hits = sum(1 for k, _, _, _ in FACTS if q.get(k, {}).get("hit"))
    decs = [q[k]["dec_tps"] for k in q if "dec_tps" in q[k]]
    pref0 = q.get("amber", {}).get("prefill_tps")
    lines.append(f"{name}: hits={hits}/4 avg_dec={sum(decs)/max(1,len(decs)):.2f} t/s cold_prefill_tps={pref0}")
    for k, _, _, _ in FACTS:
        e = q.get(k, {})
        ref = out.get("ref_full", {}).get("queries", {}).get(k, {})
        jsr = round(js_div(e["dist"], ref["dist"]), 6) if e.get("dist") and ref.get("dist") else None
        lines.append(f"  {k}: hit={e.get('hit')} p_exp={e.get('p_expected')} dec={e.get('dec_tps')} JS={jsr} content={e.get('content')!r}")

lines.append("=== VRAM 256k ===")
for k in ("vram_ref_full_q4_256k", "vram_l2v2_2048_res256_256k"):
    lines.append(f"  {k}: {out.get(k)}")

txt = "\n".join(lines)
open(os.path.join(SCRATCH, "l2v2_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
log(txt)
log("L2V2 BENCHMARK COMPLETE")
