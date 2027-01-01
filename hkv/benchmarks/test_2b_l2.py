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


def gpu_used_mib():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return float(out.strip())


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def tok(text, special=False):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": special}, timeout=120)["tokens"]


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


ADJ = ["quiet", "northern", "amber", "rusted", "steady", "coastal", "modular", "granite", "silver", "seasonal",
       "distant", "partial", "clinical", "modest", "frequent", "lunar", "southern", "dry", "bright", "narrow"]
NOUN = ["warehouse", "ledger", "manifest", "shipment", "invoice", "terminal", "depot", "harvest", "container",
        "pallet", "register", "archive", "cargo", "freight", "station", "parcel", "route", "inventory", "consignment"]
VERB = ["arrived at", "departed from", "transferred to", "stored near", "logged inside", "forwarded toward", "inspected at"]


def filler_line(i):
    rng = random.Random(991 + i * 6151)
    return (f"The {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(VERB)} the {rng.choice(ADJ)} {rng.choice(NOUN)} "
            f"near sector {rng.randint(100, 999)} on batch {rng.randint(1000, 99999)} with {rng.randint(10, 999)} sealed units "
            f"and checksum {rng.randint(10000, 99999)}.")


FACTS = [
    ("amber", "FALCON", "Question: What is the vault access code for project amber?", "FALCON-8041"),
    ("violet", "Captain", "Question: Who is the harbor master of port violet?", "Valerius"),
    ("delta", "94", "Question: What is the backup frequency for station delta?", "94.7"),
    ("reactor", "BLUE", "Question: What is the emergency override phrase for reactor nine?", "BLUEBELL"),
]


def build_24k_doc():
    target = 24000
    pool = tok("\n".join(filler_line(i) for i in range(1100)))
    specs = [
        (int(target * 0.03), "Special memo: the vault access code for project amber is FALCON-8041."),
        (int(target * 0.25), "Special memo: the harbor master of port violet is Captain Valerius."),
        (int(target * 0.65), "Special memo: the backup frequency for station delta is 94.7 megahertz."),
        (target - 220, "Special memo: the emergency override phrase for reactor nine is BLUEBELL."),
    ]
    specs.sort(key=lambda x: x[0])
    out = []
    cur = 0
    pos_map = []
    for p, text in specs:
        p = max(cur, min(p, target))
        out.extend(pool[cur:p])
        cur = p
        fids = tok("\n" + text + "\n")
        pos_map.append(len(out) + len(fids)//2)
        out.extend(fids)
    out.extend(pool[cur:target])
    return out, pos_map


def start_server(name, ctx, extra):
    lf = open(os.path.join(SCRATCH, f"{name}.l2.log"), "w")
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
out_path = os.path.join(SCRATCH, "l2_results.json")

# Part A: VRAM footprint at 256k (-c 262144) for L2 bounded vs full staging, plus inference smoke
for name, extra in [
    ("vram_full_q4stage_256k", ["-ctk", "q4_0", "-ctv", "q4_0", "--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache", "--hkv-dir", f"{SCRATCH}/cold-vram-full"]),
    ("vram_l2_2048_f16stage_256k", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-vram-l2"]),
]:
    idle_mib = gpu_used_mib()
    log(f"VRAM test {name}: idle GPU mem used before launch = {idle_mib} MiB")
    p, lf = start_server(name, 262144, extra)
    try:
        hdr = [200022] + tok("assistant to=user", True) + [200023]
        body = {"prompt": ("Hello, tell me a two-sentence story about the sea." ), "n_predict": 32, "temperature": 0.0}
        r = post("/completion", body, timeout=300)
        used_mib = gpu_used_mib()
        tm = r.get("timings") or {}
        out[name] = {"idle_mib": idle_mib, "used_mib": used_mib, "delta_mib": round(used_mib - idle_mib, 1),
                     "dec_tps": tm.get("predicted_per_second"), "prompt_tps": tm.get("prompt_per_second"), "content": r.get("content", "")}
        log(f"{name}: GPU used={used_mib} MiB delta_vs_idle={used_mib - idle_mib:.1f} MiB dec_tps={out[name]['dec_tps']}")
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        stop(p, lf)

# Part B: Recall and speed of L2 budgets vs full-cold reference at 24k context
doc_cache = os.path.join(SCRATCH, "l2_doc24k.json")
if os.path.exists(doc_cache):
    cached = json.load(open(doc_cache, encoding="utf-8"))
    doc_ids, pos_map = cached["ids"], cached["pos"]
else:
    idle_tmp = start_server("tmp_tok_srv", 32768, ["-ctk", "q4_0", "-ctv", "q4_0"])
    try:
        doc_ids, pos_map = build_24k_doc()
    finally:
        stop(*idle_tmp)
    json.dump({"ids": doc_ids, "pos": pos_map}, open(doc_cache, "w"))

RUNS = [
    ("ref_full_int8_f16stg", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-l2-ref"]),
    ("l2_1024", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "1024", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-l2-1024"]),
    ("l2_2048", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-l2-2048"]),
    ("l2_8192", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "8192", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-l2-8192"]),
]

for name, extra in RUNS:
    idle_mib = gpu_used_mib()
    log(f"=== RECALL/SPEED RUN {name} ===")
    p, lf = start_server(name, 32768, extra)
    r_res = {"idle_mib": idle_mib, "needle_positions": pos_map, "queries": {}}
    try:
        hdr = [200022] + tok("assistant to=user", True) + [200023]
        # Note: earlier tok with parse_special=True split <|message|>; use explicit IDs for reliability
        hdr = [200022, 140680, 328, 76976, 200023]
        for qi, (k, word, qtext, check) in enumerate(FACTS):
            suf = tok("\n\n" + qtext + "\nAnswer:", False) + hdr
            body = {"prompt": doc_ids + suf, "n_predict": 32, "temperature": 0.0, "n_probs": 50,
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
            pm = tm.get("prompt_ms") or 0.0
            pn = tm.get("prompt_n") or 0
            pteps = round(pn / (pm/1000.0), 1) if pm > 0 else None
            used_mib = gpu_used_mib()
            r_res["queries"][k] = {
                "content": content, "hit": check in content, "p_expected": round(p_exp, 6),
                "dec_tps": round(tm.get("predicted_per_second") or 0, 2),
                "prefill_tps": pteps, "prompt_n": pn, "wall_s": round(dt, 2),
                "dist": dist, "gpu_used_mib": used_mib,
            }
            log(f"{name} {k}: hit={r_res['queries'][k]['hit']} p_exp={p_exp:.4f} dec={r_res['queries'][k]['dec_tps']} t/s prefill={ptepts if False else pteps} t/s(n={pn}) gpu_used={used_mib} MiB content={content!r}")
        out[name] = r_res
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        stop(p, lf)

lines = []
for name, _ in [("ref_full_int8_f16stg", 0), ("l2_1024", 1024), ("l2_2048", 2048), ("l2_8192", 8192)]:
    res = out.get(name, {}).get("queries", {})
    hits = sum(1 for k, _, _, _ in FACTS if res.get(k, {}).get("hit"))
    decs = [res[k]["dec_tps"] for k in res if "dec_tps" in res[k]]
    gpu = res.get("amber", {}).get("gpu_used_mib")
    lines.append(f"{name}: hits={hits}/4 avg_dec={sum(decs)/max(1,len(decs)):.2f} t/s gpu_used_after_reqs={gpu} MiB")
    for k, _, _, _ in FACTS:
        e = res.get(k, {})
        ref = out.get("ref_full_int8_f16stg", {}).get("queries", {}).get(k, {})
        jsr = round(js_div(e["dist"], ref["dist"]), 6) if e.get("dist") and ref.get("dist") else None
        lines.append(f"  {k}: hit={e.get('hit')} p_exp={e.get('p_expected')} dec={e.get('dec_tps')} JS_vs_ref={jsr} content={e.get('content')!r}")

lines.append("=== 256k VRAM TESTS ===")
for k in ("vram_full_q4stage_256k", "vram_l2_2048_f16stage_256k"):
    lines.append(f"  {k}: {out.get(k)}")

txt = "\n".join(lines)
open(os.path.join(SCRATCH, "l2_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
log(txt)
log("L2 BENCHMARK COMPLETE")
