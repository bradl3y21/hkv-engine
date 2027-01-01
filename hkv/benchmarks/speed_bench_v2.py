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


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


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


LC = json.load(open(os.path.join(SCRATCH, "longctx_doc_ids.json"), encoding="utf-8"))
# Also need a 28k doc exact same pool? Reuse longctx docs where available; build 28k from 64k prefix plus spliced facts
# Simpler: use lengths 64000, 124000, 150000 which all already exist in longctx_doc_ids.json!
LENGTHS = [64000, 124000, 150000]
DOCS = {int(k): v["ids"] for k, v in LC.items() if k in ("64000", "124000", "150000")}

FACTS = [
    ("amber", "FALCON", "Question: What is the vault access code for project amber?", "FALCON-8041"),
    ("violet", "Captain", "Question: Who is the harbor master of port violet?", "Valerius"),
    ("delta", "94", "Question: What is the backup frequency for station delta?", "94.7"),
    ("reactor", "BLUE", "Question: What is the emergency override phrase for reactor nine?", "BLUEBELL"),
]

RUNS = [
    ("stock_nospec", None),
    ("hkv_fp16_2a", "fp16"),
    ("hkv_int8_2a", "int8"),
]

out = {}
out_path = os.path.join(SCRATCH, "speed_bench_v2.json")

for name, cold in RUNS:
    lf = open(os.path.join(SCRATCH, f"{name}.server.log"), "w")
    args = [EXE, "-m", MODEL, "-c", "163840", "-b", "1024", "-ub", "1024",
            "-ctk", "q4_0", "-ctv", "q4_0", "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
            "--flash-attn", "on", "-ngl", "99", "--fit", "off", "--parallel", "1",
            "--load-mode", "none", "--no-warmup", "-t", "20", "-tb", "20",
            "--host", "127.0.0.1", "--port", str(PORT)]
    if cold:
        cd = os.path.join(SCRATCH, f"cold-{name}")
        os.makedirs(cd, exist_ok=True)
        args += ["--hkv-tiered", "--hkv-cold-dtype", cold, "--hkv-stage-dtype", "cache",
                 "--hkv-hot-window", "512", "--hkv-sink", "4", "--hkv-dir", cd]
    log(f"Starting {name}")
    p = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    res = {}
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
        log(f"{name} healthy pid={p.pid} ({time.time()-t0:.1f}s)")
        hdr = [200022] + tok("assistant to=user") + [200023]

        for L in LENGTHS:
            doc = DOCS[L]
            lres = {}
            for qi, (k, word, qtext, check) in enumerate(FACTS):
                suf = tok("\n\n" + qtext + "\nAnswer:") + hdr
                body = {"prompt": doc + suf, "n_predict": 32, "temperature": 0.0, "n_probs": 50,
                        "cache_prompt": (qi > 0), "ignore_eos": True}
                tq = time.time()
                r = post("/completion", body)
                dt = time.time() - tq
                tm = r.get("timings") or {}
                content = r.get("content", "")
                cp = r.get("completion_probabilities", [])
                dist = {}
                p_exp = 0.0
                if cp:
                    for t in (cp[0].get("top_logprobs") or []):
                        dist[str(t["id"])] = math.exp(t["logprob"])
                        if word.lower() in (t.get("token") or "").lower():
                            p_exp += math.exp(t["logprob"])
                prompt_ms = tm.get("prompt_ms") or 0.0
                prompt_n = tm.get("prompt_n") or 0
                prefill_tps = (prompt_n / (prompt_ms / 1000.0)) if prompt_ms > 0 else None
                dec_tps = tm.get("predicted_per_second")
                lres[k] = {
                    "content": content,
                    "hit": check in content,
                    "p_expected": round(p_exp, 6),
                    "wall_s": round(dt, 2),
                    "prompt_n": prompt_n,
                    "prompt_ms": round(prompt_ms, 1),
                    "prefill_tps": round(prefill_tps, 1) if prefill_tps else None,
                    "dec_tps": round(dec_tps, 2) if dec_tps else None,
                    "predicted_n": tm.get("predicted_n"),
                    "predicted_ms": round(tm.get("predicted_ms") or 0, 1),
                    "dist": dist,
                }
                log(f"{name} L={L} {k}: hit={lres[k]['hit']} prefill_tps={lres[k]['prefill_tps']} (n={prompt_n}, ms={prompt_ms:.0f}) dec_tps={lres[k]['dec_tps']} wall={dt:.1f}s p_exp={p_exp:.4f}")
            res[str(L)] = lres
            out[name] = res
            json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        log(f"{name} FAILED: {e}")
        out[name] = res or {"error": str(e)}
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except Exception:
                p.kill()
                p.wait(timeout=20)
        lf.close()
        time.sleep(4)

lines = []
for L in LENGTHS:
    ls = str(L)
    lines.append(f"================ L={L} ================")
    for k, _, _, _ in FACTS:
        ref = out.get("stock_nospec", {}).get(ls, {}).get(k)
        lines.append(f"  {k}:")
        for name, _ in RUNS:
            e = out.get(name, {}).get(ls, {}).get(k)
            if not e:
                lines.append(f"    {name}: missing")
                continue
            js_ref = js_div(e["dist"], ref["dist"]) if ref and "dist" in ref else None
            lines.append(
                f"    {name:14s} hit={e['hit']} p_exp={e['p_expected']:.4f} prefill={e['prefill_tps']} t/s (n={e['prompt_n']}, ms={e['prompt_ms']}) dec={e['dec_tps']} t/s JS_vs_stock={js_ref if js_ref is None else round(js_ref, 6)}"
            )
            lines.append(f"        {e['content']!r}")

txt = "\n".join(lines)
open(os.path.join(SCRATCH, "speed_bench_v2_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
log(txt)
log("SPEED BENCH V2 COMPLETE")
