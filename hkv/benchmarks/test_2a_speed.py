import json
import math
import os
import random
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


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tok(text, parse_special=False):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": parse_special}, timeout=300)["tokens"]


def js_div(d1, d2):
    keys = set(d1.keys()) | set(d2.keys())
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


# Part A: 28k parity check against benchmark 1 (identical doc, prompts, flags)
b1 = json.load(open(os.path.join(SCRATCH, "degradation_results.json"), encoding="utf-8"))
b1_docs = json.load(open(os.path.join(SCRATCH, "bench_docs.json"), encoding="utf-8"))["28000"]
lc_docs = json.load(open(os.path.join(SCRATCH, "longctx_doc_ids.json"), encoding="utf-8"))["150000"]["ids"]

FACTS_28 = [
    ("amber", "FALCON", "Question: What is the vault access code for project amber?"),
    ("violet", "Captain", "Question: Who is the harbor master of port violet?"),
    ("delta", "94", "Question: What is the backup frequency for station delta?"),
    ("reactor", "BLUEBELL", "Question: What is the emergency override phrase for reactor nine?"),
]

FACTS_LONG = [
    ("amber", "FALCON", "Question: What is the vault access code for project amber?", "FALCON-8041"),
    ("violet", "Captain", "Question: Who is the harbor master of port violet?", "Valerius"),
    ("delta", "94", "Question: What is the backup frequency for station delta?", "94.7"),
    ("reactor", "BLUEBELL", "Question: What is the emergency override phrase for reactor nine?", "BLUEBELL"),
]

RUNS = [
    {"name": "2a_fp16_28k", "cold": "fp16", "stage": "f16", "kv": "f16", "ctx": 32768, "bs": 512, "ub": 512,
     "L": 28000, "doc": b1_docs, "facts": FACTS_28, "npred": 48, "ref": b1["hkv_fp16"]["28000"]},
    {"name": "2a_int8_28k", "cold": "int8", "stage": "f16", "kv": "f16", "ctx": 32768, "bs": 512, "ub": 512,
     "L": 28000, "doc": b1_docs, "facts": FACTS_28, "npred": 48, "ref": b1["hkv_int8"]["28000"]},
    {"name": "2a_int8_150k", "cold": "int8", "stage": "cache", "kv": "q4_0", "ctx": 163840, "bs": 1024, "ub": 1024,
     "L": 150000, "doc": lc_docs, "facts": FACTS_LONG, "npred": 16, "ref": None},
]

out = {}
out_path = os.path.join(SCRATCH, "2a_speed_results.json")

for r_cfg in RUNS:
    name = r_cfg["name"]
    log(f"=== RUN {name} ===")
    lf = open(os.path.join(SCRATCH, f"{name}.log"), "w")
    args = [EXE, "-m", MODEL, "-c", str(r_cfg["ctx"]), "-b", str(r_cfg["bs"]), "-ub", str(r_cfg["ub"]),
            "-ctk", r_cfg["kv"], "-ctv", r_cfg["kv"], "--flash-attn", "on", "-ngl", "99", "--fit", "off",
            "--parallel", "1", "--host", "127.0.0.1", "--port", str(PORT)]
    cd = os.path.join(SCRATCH, f"cold-{name}")
    os.makedirs(cd, exist_ok=True)
    args += ["--hkv-tiered", "--hkv-cold-dtype", r_cfg["cold"], "--hkv-stage-dtype", r_cfg["stage"],
             "--hkv-hot-window", "512", "--hkv-sink", "4", "--hkv-dir", cd]
    p = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    r_res = {}
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            if p.poll() is not None:
                raise RuntimeError(f"{name} exited early code={p.returncode}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(1)
        log(f"{name} healthy pid={p.pid}")
        hdr = tok("<|start|>assistant to=user<|message|>", parse_special=True)
        doc = r_cfg["doc"]
        q_res = {}
        for qi, item in enumerate(r_cfg["facts"]):
            if len(item) == 3:
                k, word, qtext = item
            else:
                k, word, qtext, check = item
            suf = tok("\n\n" + qtext + "\nAnswer:", False) + hdr
            body = {"prompt": doc + suf, "n_predict": r_cfg["npred"], "temperature": 0.0, "n_probs": 50,
                    "cache_prompt": (qi > 0), "ignore_eos": True}
            tq = time.time()
            r = post("/completion", body)
            dt = time.time() - tq
            content = r.get("content", "")
            cp = r.get("completion_probabilities", [])
            dist = {}
            p_exp = 0.0
            if cp:
                for t in (cp[0].get("top_logprobs") or []):
                    dist[str(t["id"])] = math.exp(t["logprob"])
                    tt = t.get("token") or ""
                    if word.lower() in tt.lower():
                        p_exp += math.exp(t["logprob"])
            timings = r.get("timings") or {}
            entry = {
                "content": content,
                "p_expected": round(p_exp, 6),
                "wall_s": round(dt, 2),
                "prompt_n": timings.get("prompt_n"),
                "prompt_ms": timings.get("prompt_ms"),
                "predicted_per_second": timings.get("predicted_per_second"),
                "predicted_ms": timings.get("predicted_ms"),
                "predicted_n": timings.get("predicted_n"),
                "dist": dist,
            }
            q_res[k] = entry
            ref_info = ""
            if r_cfg["ref"] and k in r_cfg["ref"]:
                ref = r_cfg["ref"][k]
                entry["ref_p_expected"] = ref["p_expected"]
                entry["js_vs_b1_same_mode"] = round(js_div(dist, ref["dist"]), 6)
                entry["content_matches_b1"] = (content == ref["content"])
                ref_info = f" JS_vs_b1={entry['js_vs_b1_same_mode']} ref_p={ref['p_expected']} match_b1={entry['content_matches_b1']}"
            log(f"{name} {k}: p_exp={p_exp:.4f} wall={dt:.1f}s prompt_n={entry['prompt_n']} prompt_ms={entry['prompt_ms']} dec_tps={entry['predicted_per_second']} content={content!r}{ref_info}")
            out[name] = {"queries": q_res}
            json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
        out[name] = {"queries": q_res}
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        log(f"RUN {name} ERROR: {e}")
        out[name] = r_res or {"error": str(e)}
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except Exception:
                p.kill()
                p.wait(timeout=30)
        lf.close()
        time.sleep(4)

log("2A SPEED AND PARITY TEST COMPLETE")
