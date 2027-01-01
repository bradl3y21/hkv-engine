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

os.makedirs(SCRATCH, exist_ok=True)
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


ADJ = ["quiet", "northern", "amber", "rusted", "steady", "coastal", "modular", "granite", "silver", "seasonal",
       "distant", "partial", "clinical", "modest", "frequent", "lunar", "southern", "dry", "bright", "narrow"]
NOUN = ["warehouse", "ledger", "manifest", "shipment", "invoice", "terminal", "depot", "harvest", "container",
        "pallet", "register", "archive", "cargo", "freight", "station", "parcel", "route", "inventory", "consignment"]
VERB = ["arrived at", "departed from", "transferred to", "stored near", "logged inside", "forwarded toward", "inspected at"]


def filler_line(i):
    rng = random.Random(4242 + i * 7919)
    return (f"The {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(VERB)} the {rng.choice(ADJ)} {rng.choice(NOUN)} "
            f"near sector {rng.randint(100, 999)} on batch {rng.randint(1000, 99999)} with {rng.randint(10, 999)} sealed units "
            f"and checksum {rng.randint(10000, 99999)}.")


FACTS = [
    {"key": "amber", "frac": 0.02, "fact": "Special memo: the vault access code for project amber is FALCON-8041.",
     "q": "Question: What is the vault access code for project amber?", "word": "FALCON", "check": "FALCON-8041"},
    {"key": "violet", "frac": 0.25, "fact": "Special memo: the harbor master of port violet is Captain Valerius.",
     "q": "Question: Who is the harbor master of port violet?", "word": "Captain", "check": "Valerius"},
    {"key": "delta", "frac": 0.60, "fact": "Special memo: the backup frequency for station delta is 94.7 megahertz.",
     "q": "Question: What is the backup frequency for station delta?", "word": "94", "check": "94.7"},
    {"key": "reactor", "tail_tokens": 250, "fact": "Special memo: the emergency override phrase for reactor nine is BLUEBELL.",
     "q": "Question: What is the emergency override phrase for reactor nine?", "word": "BLUEBELL", "check": "BLUEBELL"},
]


def build_doc_exact(target_len, tok_pool):
    ordered = sorted(FACTS, key=lambda f: f.get("pos_frac", f.get("frac", 0)) if "tail_tokens" not in f else target_len)
    resolved = []
    for f in FACTS:
        pos = f["frac"] * target_len if "frac" in f else target_len - f["tail_tokens"]
        resolved.append((int(pos), f))
    resolved.sort(key=lambda x: x[0])
    out = []
    cur = 0
    positions = {}
    for p, f in resolved:
        p = max(cur, min(p, target_len))
        out.extend(tok_pool[cur:p])
        fact_ids = tok("\n" + f["fact"] + "\n", False)
        cur = p
        positions[f["key"]] = len(out) + len(fact_ids)  # approx token pos just after fact end
        out.extend(fact_ids)
    out.extend(tok_pool[cur:target_len])
    return out, positions


def js_div(d1, d2):
    keys = set(d1.keys()) | set(d2.keys())
    s1 = sum(d1.values()) or 1.0
    s2 = sum(d2.values()) or 1.0
    jsd = 0.0
    for k in keys:
        p = d1.get(k, 0.0) / s1
        q = d2.get(k, 0.0) / s2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log(q / m)
    return jsd


# name, tiered_cold_dtype_or_None, server_ctx, lengths
RUNS = [
    ("stock_q4_160", None, 163840, [64000, 124000]),
    ("hkv_fp16_160", "fp16", 163840, [64000, 124000, 150000]),
    ("hkv_int8_160", "int8", 163840, [64000, 124000, 150000]),
]

out_path = os.path.join(SCRATCH, "longctx_results.json")
results = {}
cache_docs_path = os.path.join(SCRATCH, "longctx_doc_ids.json")
docs_cache = json.load(open(cache_docs_path, encoding="utf-8")) if os.path.exists(cache_docs_path) else {}

for run_name, cold, srv_ctx, lengths in RUNS:
    log(f"=== RUN {run_name} (-c {srv_ctx}) ===")
    lf = open(os.path.join(SCRATCH, f"{run_name}.server.log"), "w")
    args = [
        EXE, "-m", MODEL, "-c", str(srv_ctx), "-b", "1024", "-ub", "1024",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--flash-attn", "on", "-ngl", "99", "--fit", "off", "--parallel", "1",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if cold:
        cd = os.path.join(SCRATCH, f"cold-{run_name}")
        os.makedirs(cd, exist_ok=True)
        args += ["--hkv-tiered", "--hkv-cold-dtype", cold, "--hkv-stage-dtype", "cache",
                 "--hkv-hot-window", "512", "--hkv-sink", "4", "--hkv-dir", cd]
    t_load = time.time()
    p = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    run_res = {}
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            if p.poll() is not None:
                lf.flush()
                raise RuntimeError(f"{run_name} exited early code={p.returncode}, log={os.path.join(SCRATCH, run_name + '.server.log')}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"{run_name} health timeout")
        log(f"{run_name} healthy pid={p.pid} in {time.time() - t_load:.1f}s")

        hdr = tok("<|start|>assistant to=user<|message|>", parse_special=True)
        for L in lengths:
            if str(L) not in docs_cache:
                log(f"Tokenizing filler pool for L={L}...")
                pool = tok("\n".join(filler_line(i) for i in range(int(L / 20) + 500)))
                log(f"Pool tokens={len(pool)}")
                doc_ids, pos_map = build_doc_exact(L, pool)
                docs_cache[str(L)] = {"ids": doc_ids, "pos": pos_map}
                json.dump(docs_cache, open(cache_docs_path, "w"))
            entry_doc = docs_cache[str(L)]
            doc_ids = entry_doc["ids"]
            pos_map = entry_doc["pos"]
            log(f"--- {run_name} L={L} actual doc_ids={len(doc_ids)} needle positions={pos_map} ---")
            run_res[str(L)] = {"doc_len": len(doc_ids), "needle_positions": pos_map, "queries": {}}

            for qi, f in enumerate(FACTS):
                suf = tok("\n\n" + f["q"] + "\nAnswer:", False) + hdr
                body = {
                    "prompt": doc_ids + suf,
                    "n_predict": 16,
                    "temperature": 0.0,
                    "n_probs": 50,
                    "cache_prompt": (qi > 0),
                    "ignore_eos": True,
                }
                tq = time.time()
                try:
                    r = post("/completion", body, timeout=3600)
                except Exception as e:
                    log(f"QUERY FAILED {run_name} L={L} {f['key']}: {e}")
                    run_res[str(L)]["queries"][f["key"]] = {"error": str(e)}
                    json.dump(results | {run_name: run_res}, open(out_path, "w", encoding="utf-8"), indent=2)
                    continue
                dt = time.time() - tq
                content = r.get("content", "")
                cp = r.get("completion_probabilities", [])
                dist = {}
                p_exp = 0.0
                top1_tok = None
                if cp:
                    top = cp[0].get("top_logprobs") or []
                    for t in top:
                        dist[str(t["id"])] = math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0.0)
                    top1_tok = cp[0].get("token")
                    id_plain = tok(f["word"], False)
                    id_space = tok(" " + f["word"], False)
                    for t in top:
                        if t["id"] in (id_plain[0], id_space[0]):
                            p_exp += math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0.0)
                        else:
                            tt = t.get("token") or ""
                            if f["word"].lower() in tt.lower():
                                p_exp += math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0.0)

                timings = r.get("timings") or {}
                qe = {
                    "content": content,
                    "top1_token": top1_tok,
                    "p_expected": round(p_exp, 6),
                    "hit": f["check"] in content,
                    "wall_s": round(dt, 2),
                    "prompt_n_processed": timings.get("prompt_n"),
                    "prompt_ms": timings.get("prompt_ms"),
                    "predicted_per_second": timings.get("predicted_per_second"),
                    "cache_prompt": qi > 0,
                    "dist": dist,
                }
                run_res[str(L)]["queries"][f["key"]] = qe
                log(f"{run_name} L={L} {f['key']}: hit={qe['hit']} p_exp={p_exp:.4f} wall={dt:.1f}s prompt_n={qe['prompt_n_processed']} dec_tps={qe['predicted_per_second']} content={content!r}")
                json.dump({**results, run_name: run_res}, open(out_path, "w", encoding="utf-8"), indent=2)

        # Capture cold file sizes on disk before shutdown
        if cold:
            cd = os.path.join(SCRATCH, f"cold-{run_name}")
            kv_sizes = {fn: os.path.getsize(os.path.join(cd, fn)) for fn in os.listdir(cd) if fn.endswith(".kv")}
            run_res["cold_files"] = kv_sizes
            run_res["cold_total_bytes"] = sum(kv_sizes.values())
            log(f"{run_name} cold .kv files count={len(kv_sizes)} total bytes={sum(kv_sizes.values())}")
        results[run_name] = run_res
        json.dump(results, open(out_path, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        log(f"RUN {run_name} FAILED: {e}")
        results[run_name] = run_res or {"fatal_error": str(e)}
        json.dump(results, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=60)
            except Exception:
                p.kill()
                p.wait(timeout=30)
        lf.close()
        log(f"{run_name} server stopped returncode={p.returncode}")
        time.sleep(5)

# Build summary with cross-mode JS comparisons vs stock_q4 and hkv_fp16
lines = []
for L in [64000, 124000, 150000]:
    ls = str(L)
    lines.append(f"================ L={L} ================")
    for f in FACTS:
        k = f["key"]
        s_q4 = (results.get("stock_q4_160", {}).get(ls, {}).get("queries", {}) or {}).get(k, {})
        s_fp16cold = (results.get("hkv_fp16_160", {}).get(ls, {}).get("queries", {}) or {}).get(k, {})
        s_int8 = (results.get("hkv_int8_160", {}).get(ls, {}).get("queries", {}) or {}).get(k, {})
        if not s_q4 or "content" not in s_q4:
            lines.append(f"  [{k}] missing reference (stock_q4) entry")
            continue
        lines.append(f"  {k} (positions={results['stock_q4_160'][ls].get('needle_positions', {}).get(k) if k in results.get('stock_q4_160', {}).get(ls, {}).get('needle_positions', {}) else 'n/a'}):")
        ref_d = s_q4["dist"]
        for name, entry in [("stock_q4", s_q4), ("hkv_fp16", s_fp16cold), ("hkv_int8", s_int8)]:
            if not entry or "content" not in entry:
                lines.append(f"    {name}: missing")
                continue
            d = entry["dist"]
            js_vs_q4 = js_div(d, ref_d)
            js_vs_hkvfp16 = js_div(d, s_fp16cold["dist"]) if s_fp16cold and "dist" in s_fp16cold else None
            lines.append(
                f"    {name:10s}: hit={entry['hit']} p_exp={entry['p_expected']:.4f} JS_vs_stockq4={js_vs_q4:.6f} JS_vs_hkvfp16={js_vs_hkvfp16 if js_vs_hkvfp16 is None else round(js_vs_hkvfp16, 6)} top1={entry['top1_token']!r} wall={entry['wall_s']}s"
            )
            lines.append(f"        content={entry['content']!r}")

# Remove large dist maps from summary output file readability (keep in JSON)
summary = "\n".join(lines) + "\n"
open(os.path.join(SCRATCH, "longctx_summary.txt"), "w", encoding="utf-8").write(summary)
for l in lines:
    log(l)
log("LONGCTX BENCHMARK COMPLETE")
