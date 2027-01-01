import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MODEL = os.environ.get("HKV_MODEL", 'Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf')
SCRATCH = os.path.join(ROOT, "scratch")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"
COLD_CTX = 32768

os.makedirs(SCRATCH, exist_ok=True)
env = dict(os.environ)
if os.environ.get("HKV_CUDA_BIN"): env["PATH"] = os.environ["HKV_CUDA_BIN"] + os.pathsep + env["PATH"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post(path, body, timeout=900):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize_ids(text, parse_special=False):
    r = post("/tokenize", {"content": text, "add_special": False, "parse_special": parse_special}, timeout=60)
    return r["tokens"]


def build_needles():
    return [
        {
            "key": "amber",
            "pos_frac": 0.03,
            "fact": "Special memo: the vault access code for project amber is FALCON-8041.",
            "question": "Question: What is the vault access code for project amber?",
            "expected_substr": "FALCON",
            "expected_word": "FALCON",
        },
        {
            "key": "violet",
            "pos_frac": 0.35,
            "fact": "Special memo: the harbor master of port violet is Captain Valerius.",
            "question": "Question: Who is the harbor master of port violet?",
            "expected_substr": "Valerius",
            "expected_word": "Captain",
        },
        {
            "key": "delta",
            "pos_frac": 0.65,
            "fact": "Special memo: the backup frequency for station delta is 94.7 megahertz.",
            "question": "Question: What is the backup frequency for station delta?",
            "expected_substr": "94.7",
            "expected_word": "94",
        },
        {
            "key": "reactor",
            "pos_frac": 0.99,
            "fact": "Special memo: the emergency override phrase for reactor nine is BLUEBELL.",
            "question": "Question: What is the emergency override phrase for reactor nine?",
            "expected_substr": "BLUEBELL",
            "expected_word": "BLUEBELL",
        },
    ]


ADJ = ["quiet", "northern", "amber", "rusted", "steady", "coastal", "modular", "granite", "silver", "seasonal",
       "distant", "partial", "clinical", "modest", "frequent", "lunar", "southern", "dry", "bright", "narrow"]
NOUN = ["warehouse", "ledger", "manifest", "shipment", "invoice", "terminal", "depot", "harvest", "container",
        "pallet", "register", "archive", "cargo", "freight", "station", "parcel", "route", "inventory", "consignment"]
VERB = ["arrived at", "departed from", "transferred to", "stored near", "logged inside", "forwarded toward", "inspected at"]


def filler_line(i):
    rng = random.Random(1000003 + i * 7919)
    a1, a2 = rng.choice(ADJ), rng.choice(ADJ)
    n1, n2 = rng.choice(NOUN), rng.choice(NOUN)
    v = rng.choice(VERB)
    city = rng.randint(100, 999)
    num1, num2 = rng.randint(1000, 99999), rng.randint(10, 999)
    return f"The {a1} {n1} {v} the {a2} {n2} near sector {city} on batch {num1} with {num2} sealed units and reference {rng.randint(100, 999)}."


def build_doc(target_tokens, needles):
    # Greedy assembly into target token budget with facts placed by position fraction.
    # Approximate calibration using ~4.3 chars/token, refined once via /tokenize after server start.
    max_pos = max(n["pos_frac"] for n in needles)
    docs = {}
    # We store line lists and place facts once tokenized budget known.
    lines = [filler_line(i) for i in range(int(target_tokens / 10) + 300)]
    return lines


def make_prompt_ids(lines, target_tokens, needles_for_this_len):
    # Assemble lines with facts at fractional line indices, then cut to exact token target by re-inserting.
    total_est = len(lines)
    placed = sorted(needles_for_this_len, key=lambda n: n["pos_frac"])
    out_lines = []
    for n in placed:
        pass
    # Place facts by target token position fraction during assembly using rough char ratio, then trim tail by tokens.
    assembled = ""
    # Distribute lines into buckets
    n_items = 14000
    pool = [filler_line(i) for i in range(n_items)]
    chunks = [[] for _ in range(101)]
    for i in range(n_items):
        chunks[min(100, int(101 * i / n_items))].append(pool[i])
    for n in placed:
        b = min(99, max(1, int(n["pos_frac"] * 100)))
        chunks[b].append("\n" + n["fact"] + "\n")
    # Increase pool density to hit target tokens using measured ratio externally
    return pool, chunks


def build_doc_for_tokens(target_tokens, needles_for_len, tok_fn):
    # Pre-generate many candidate lines, interleave facts at token-fraction targets, trim exact token count.
    line_cache = [filler_line(i) for i in range(4000)]
    # First estimate chars/token from 50 lines
    sample = "\n".join(line_cache[:50])
    sample_toks = len(tok_fn(sample))
    avg_chars_per_tok = len(sample) / max(1, sample_toks)

    # Compose document segments according to needle positions.
    # Segments at positions: 0, f1, f2, f3, 1.0 (fractions of target tokens).
    cuts = [0.0] + [n["pos_frac"] for n in sorted(needles_for_len, key=lambda x: x["pos_frac"])] + [1.0]
    facts_at_cut = {n["pos_frac"]: n["fact"] for n in sorted(needles_for_len, key=lambda x: x["pos_frac"])}
    facts_at_cut[0.0] = None

    parts = []
    li = 0
    prev_cut = 0.0
    # Rebuild cleanly: segments between sorted fractional boundaries
    sorted_fracs = [0.0] + sorted(set(n["pos_frac"] for n in needles_for_len)) + [1.0]
    fact_map = {round(n["pos_frac"], 5): n["fact"] for n in needles_for_len}
    for idx in range(len(sorted_fracs) - 1):
        f0, f1 = sorted_fracs[idx], sorted_fracs[idx + 1]
        seg_tokens = max(1, int(target_tokens * (f1 - f0)))
        seg_chars = int(seg_tokens * avg_chars_per_tok)
        seg_parts = []
        cur = 0
        while cur < seg_chars and li < len(line_cache):
            line = line_cache[li]
            li += 1
            seg_parts.append(line)
            cur += len(line) + 1
        seg_text = "\n".join(seg_parts)
        if round(f1, 5) in fact_map and f1 < 0.999:
            # Place fact at end of this segment (just before next segment boundary)
            seg_text = seg_text + "\n" + fact_map[round(f1, 5)] + "\n"
        parts.append(seg_text)

    doc = "".join(parts)
    ids = tok_fn(doc)
    if len(ids) > target_tokens:
        ids = ids[:target_tokens]
    elif len(ids) < target_tokens:
        extra_ids = []
        j = len(line_cache) - 1
        while len(ids) + len(extra_ids) < target_tokens and j >= 0:
            extra_ids = tok_fn("\n" + line_cache[j]) + extra_ids
            j -= 1
        ids = (ids + extra_ids)[:target_tokens]
    # Rebuild prompt string by detokenizing? Instead work directly with token IDs:
    return ids


def js_divergence(p_map, q_map):
    keys = set(p_map.keys()) | set(q_map.keys())
    sp = sum(p_map.values()) or 1.0
    sq = sum(q_map.values()) or 1.0
    p = {k: p_map.get(k, 0.0) / sp for k in keys}
    q = {k: q_map.get(k, 0.0) / sq for k in keys}
    jsd = 0.0
    for k in keys:
        pk, qk = p[k], q[k]
        m = 0.5 * (pk + qk)
        if pk > 0 and m > 0:
            jsd += 0.5 * pk * math.log(pk / m)
        if qk > 0 and m > 0:
            jsd += 0.5 * qk * math.log(qk / m)
    return jsd


CONFIGS = [
    {"name": "stock_f16", "kv": "f16", "hkv": None},
    {"name": "stock_q4", "kv": "q4_0", "hkv": None},
    {"name": "hkv_fp16", "kv": "f16", "hkv": "fp16"},
    {"name": "hkv_int8", "kv": "f16", "hkv": "int8"},
]

LENGTHS = [8000, 28000]

results_path = os.path.join(SCRATCH, "degradation_results.json")
results = {}


def run_server(cfg):
    log_dir = os.path.join(SCRATCH, f"bench-{cfg['name']}.log")
    lf = open(log_dir, "w")
    args = [
        EXE, "-m", MODEL,
        "-c", str(COLD_CTX),
        "-b", "512", "-ub", "512",
        "-ctk", cfg["kv"], "-ctv", cfg["kv"],
        "--flash-attn", "on",
        "-ngl", "99",
        "--fit", "off",
        "--parallel", "1",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if cfg["hkv"]:
        cold_dir = os.path.join(SCRATCH, f"bench-cold-{cfg['name']}")
        os.makedirs(cold_dir, exist_ok=True)
        args += [
            "--hkv-tiered",
            "--hkv-cold-dtype", cfg["hkv"],
            "--hkv-stage-dtype", "f16",
            "--hkv-hot-window", "512",
            "--hkv-sink", "4",
            "--hkv-dir", cold_dir,
        ]
    log(f"Starting server {cfg['name']} args={args[1:]}")
    proc = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                raise RuntimeError(f"server {cfg['name']} exited early with code {proc.returncode}, see {log_dir}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"server {cfg['name']} failed health check in 300s")

        log(f"{cfg['name']} healthy (pid={proc.pid})")

        # Verify special token IDs for prompt suffix construction
        hdr_ids = tokenize_ids("<|start|>assistant to=user<|message|>", parse_special=True)
        log(f"{cfg['name']} assistant header token ids = {hdr_ids}")

        cfg_res = {}

        # Expected token IDs (using tokenizer on leading space + word)
        needles = build_needles()
        exp_tok_ids = {}
        for n in needles:
            # After "Answer:" model typically outputs space then word, or word directly. Test both.
            ids_plain = tokenize_ids(n["expected_word"], parse_special=False)
            ids_space = tokenize_ids(" " + n["expected_word"], parse_special=False)
            exp_tok_ids[n["key"]] = (ids_plain[0] if ids_plain else -1, ids_space[0] if ids_space else -1, n["expected_word"])

        docs_cache = os.path.join(SCRATCH, "bench_docs.json")
        docs_ids = {}
        if os.path.exists(docs_cache):
            saved = json.load(open(docs_cache, encoding="utf-8"))
            for L in LENGTHS:
                if str(L) in saved:
                    docs_ids[L] = saved[str(L)]

        for L in LENGTHS:
            if L not in docs_ids:
                log(f"Building {L}-token document...")
                doc_ids = build_doc_for_tokens(L, needles, tokenize_ids)
                docs_ids[L] = doc_ids
                log(f"Document built: requested={L}, actual={len(doc_ids)}")
        json.dump({str(k): v for k, v in docs_ids.items()}, open(docs_cache, "w", encoding="utf-8"))

        for L in LENGTHS:
            doc_ids = docs_ids[L]
            log(f"=== {cfg['name']} context length ~{len(doc_ids)} tokens ===")
            cfg_res[str(L)] = {}
            ref_dists = {}

            # Note: doc_ids built without the header; append question per needle.
            # We need question text appended AFTER exact prefix ids so prefix caching can reuse the document.
            # Construct prompt = doc_ids + tokenize(suffix_text).
            for qi, n in enumerate(needles):
                suffix_text = f"\n\n{n['question']}\nAnswer:"
                suf_ids = tokenize_ids(suffix_text, parse_special=False)
                # Use assistant prefill header? Earlier raw QA made model emit <|start|>. Use explicit header tokens:
                prompt_ids = doc_ids + suf_ids + hdr_ids

                cache_prompt = qi > 0  # first query fresh, subsequent reuse doc prefix via KV cache
                body = {
                    "prompt": prompt_ids,
                    "n_predict": 48,
                    "temperature": 0.0,
                    "n_probs": 50,
                    "cache_prompt": cache_prompt,
                    "ignore_eos": True,
                }
                t1 = time.time()
                try:
                    r = post("/completion", body, timeout=900)
                except Exception as e:
                    log(f"Request failed for {cfg['name']} L={L} {n['key']}: {e}")
                    cfg_res[str(L)][n["key"]] = {"error": str(e)}
                    continue
                dt = time.time() - t1

                content = r.get("content", "")
                cp = r.get("completion_probabilities", [])
                dist = {}
                p_expected = 0.0
                if cp:
                    top = cp[0].get("top_logprobs") or cp[0].get("probs") or []
                    for t in top:
                        p = math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0.0)
                        dist[t["id"]] = p
                    ids_p, ids_s, word = exp_tok_ids[n["key"]]
                    p_expected = dist.get(ids_p, 0.0) + dist.get(ids_s, 0.0)
                    # Also sum any top token containing the expected word text
                    for t in top:
                        tok_txt = t.get("token") or ""
                        if word.lower() in tok_txt.lower() and t["id"] not in (ids_p, ids_s):
                            p_expected += math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0.0)

                top1 = cp[0].get("token") if cp and isinstance(cp[0].get("token"), str) else None
                top1_id = cp[0].get("id") if cp else None
                hit = n["expected_substr"].lower() in content.lower()

                entry = {
                    "content": content,
                    "top1_token": top1,
                    "p_expected": round(p_expected, 6),
                    "hit": hit,
                    "wall_s": round(dt, 2),
                    "timings": r.get("timings"),
                    "dist": dist,
                    "cache_prompt": cache_prompt,
                }
                if cfg["name"] == "stock_f16":
                    ref_dists[(L, n["key"])] = dist
                    entry["js_vs_stock_f16"] = 0.0
                    entry["top1_match_stock_f16"] = True
                cfg_res[str(L)][n["key"]] = entry
                log(f"{cfg['name']} L={L} {n['key']}: hit={hit} p_exp={p_expected:.4f} wall={dt:.1f}s content={content!r}")

            # Compute cross-mode metrics after all modes finish
            json.dump(results, open(results_path, "w", encoding="utf-8"), indent=2)

        results[cfg["name"]] = cfg_res
        json.dump(results, open(results_path, "w", encoding="utf-8"), indent=2)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
                proc.wait(timeout=30)
        lf.close()
        log(f"{cfg['name']} server stopped (returncode={proc.returncode})")
        time.sleep(5)


for cfg in CONFIGS:
    try:
        run_server(cfg)
    except Exception as e:
        log(f"CONFIG {cfg['name']} FAILED: {e}")
        results[cfg["name"]] = {"fatal_error": str(e)}
        json.dump(results, open(results_path, "w", encoding="utf-8"), indent=2)

# Fill in cross-mode comparisons and write summary
summary_lines = []
for L in LENGTHS:
    for n in build_needles():
        key = n["key"]
        ref_entry = results.get("stock_f16", {}).get(str(L), {}).get(key, {})
        ref_dist = ref_entry.get("dist", {})
        ref_top1 = ref_entry.get("top1_id")
        summary_lines.append(f"=== L={L} needle={key} ===")
        for cfg in CONFIGS:
            e = results.get(cfg["name"], {}).get(str(L), {}).get(key)
            if not e or "error" in e or e is None:
                summary_lines.append(f"  {cfg['name']}: MISSING/ERROR {e}")
                continue
            dist = e.get("dist", {})
            e["js_vs_stock_f16"] = round(js_divergence(dist, ref_dist), 6) if ref_dist else None
            e["top1_match_stock_f16"] = (e["top1_token"] == ref_entry.get("top1_token")) if ref_entry else None
            summary_lines.append(
                f"  {cfg['name']:10s}: hit={e['hit']} p_exp={e['p_expected']:.4f} JS={e['js_vs_stock_f16']} top1={e['top1_token']!r} wall={e['wall_s']}s"
            )
            summary_lines.append(f"      content={e['content']!r}")

json.dump(results, open(results_path, "w", encoding="utf-8"), indent=2)
with open(os.path.join(SCRATCH, "degradation_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines) + "\n")
for line in summary_lines:
    log(line)
log("BENCHMARK COMPLETE")
