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


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tok(text, parse_special=False):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": parse_special}, timeout=120)["tokens"]


ADJ = ["quiet", "northern", "amber", "rusted", "steady", "coastal", "modular", "granite", "silver", "seasonal",
       "distant", "partial", "clinical", "modest", "frequent", "lunar", "southern", "dry", "bright", "narrow"]
NOUN = ["warehouse", "ledger", "manifest", "shipment", "invoice", "terminal", "depot", "harvest", "container",
        "pallet", "register", "archive", "cargo", "freight", "station", "parcel", "route", "inventory", "consignment"]
VERB = ["arrived at", "departed from", "transferred to", "stored near", "logged inside", "forwarded toward", "inspected at"]


def filler_line(i):
    rng = random.Random(555 + i * 6151)
    return (f"The {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(VERB)} the {rng.choice(ADJ)} {rng.choice(NOUN)} "
            f"near sector {rng.randint(100, 999)} on batch {rng.randint(1000, 99999)} with {rng.randint(10, 999)} sealed units.")


def build_exact_ids(target_len, items, tok_pool):
    # items: list of (pos_frac, text). Insert fact token IDs at exact token positions from tok_pool slices.
    ordered = sorted(items, key=lambda x: x[0])
    out = []
    cur = 0
    for frac, text in ordered:
        p = int(target_len * frac)
        p = max(cur, min(p, target_len))
        out.extend(tok_pool[cur:p])
        out.extend(tok("\n" + text + "\n", parse_special=False))
        cur = p
    out.extend(tok_pool[cur:target_len])
    return out


def start_server(name, hkv_cold=None, slot_dir=None):
    lf = open(os.path.join(SCRATCH, f"s2-{name}.log"), "w")
    args = [
        EXE, "-m", MODEL, "-c", "32768", "-b", "512", "-ub", "512",
        "-ctk", ("f16" if hkv_cold else "f16"), "-ctv", ("f16" if hkv_cold else "f16"),
        "--flash-attn", "on", "-ngl", "99", "--fit", "off", "--parallel", "1",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if name == "stock_q4":
        args[args.index("-ctk") + 1] = "q4_0"
        args[args.index("-ctv") + 1] = "q4_0"
    if hkv_cold:
        cd = os.path.join(SCRATCH, f"s2-cold-{name}")
        os.makedirs(cd, exist_ok=True)
        args += ["--hkv-tiered", "--hkv-cold-dtype", hkv_cold, "--hkv-stage-dtype", "f16",
                 "--hkv-hot-window", "512", "--hkv-sink", "4", "--hkv-dir", cd]
    if slot_dir:
        os.makedirs(slot_dir, exist_ok=True)
        args += ["--slot-save-path", slot_dir]
    log(f"Starting server {name}")
    p = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 300:
        if p.poll() is not None:
            lf.close()
            raise RuntimeError(f"{name} exited early code={p.returncode}")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    log(f"{name} healthy pid={p.pid}")
                    return p, lf
        except Exception:
            pass
        time.sleep(1)
    lf.close()
    p.terminate()
    raise RuntimeError(f"{name} health timeout")


def stop_server(p, lf):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
            p.wait(timeout=30)
    lf.close()
    time.sleep(5)


out_path = os.path.join(SCRATCH, "stress_and_state_results.json")
out = {}

# Part 1: Live slot save/restore on hkv_int8
log("=== PART 1: LIVE STATE SAVE/RESTORE (hkv_int8) ===")
slot_dir = os.path.join(SCRATCH, "slot-save")
p, lf = start_server("state_int8", hkv_cold="int8", slot_dir=slot_dir)
try:
    pool = tok("\n".join(filler_line(i) for i in range(1000)))
    hdr = tok("<|start|>assistant to=user<|message|>", parse_special=True)
    doc = build_exact_ids(8000, [(0.03, "Special memo: the vault access code for project amber is FALCON-8041.")], pool)
    q_suf = tok("\n\nQuestion: What is the vault access code for project amber?\nAnswer:", False) + hdr

    r1 = post("/completion", {"prompt": doc + q_suf, "n_predict": 48, "temperature": 0.0, "n_probs": 20, "cache_prompt": False})
    before_content = r1["content"]
    log(f"Before save content: {before_content!r}")

    t0 = time.time()
    r_save = post("/slots/0?action=save", {"filename": "slot_int8.bin"}, timeout=300)
    save_dt = time.time() - t0
    log(f"Save response: n_saved={r_save.get('n_saved')} n_written={r_save.get('n_written')} wall={save_dt:.2f}s")

    # Dirty the cache: erase slot and run a different 6k prompt that also overwrites cold .kv files
    try:
        post("/slots/0?action=erase", {}, timeout=120)
    except Exception as e:
        log(f"erase warning: {e}")
    other_doc = tok("\n".join("Other unrelated topic number %d about pastries and weather." % i for i in range(500)))
    post("/completion", {"prompt": other_doc + tok("\nSummary:"), "n_predict": 16, "temperature": 0.0, "cache_prompt": False})

    r_rest = post("/slots/0?action=restore", {"filename": "slot_int8.bin"}, timeout=300)
    log(f"Restore response: n_restored={r_rest.get('n_restored')} n_read={r_rest.get('n_read')}")

    # Re-run exact same prompt using restored KV (cache_prompt=True so prefix from restore is reused)
    r2 = post("/completion", {"prompt": doc + q_suf, "n_predict": 48, "temperature": 0.0, "n_probs": 20, "cache_prompt": True})
    after_content = r2["content"]
    log(f"After restore content: {after_content!r}")

    out["state_restore"] = {
        "before_content": before_content,
        "after_restore_content": after_content,
        "identical_greedy": before_content == after_content,
        "n_saved": r_save.get("n_saved"),
        "n_written": r_save.get("n_written"),
        "save_wall_s": round(save_dt, 2),
        "n_restored": r_rest.get("n_restored"),
        "n_read": r_rest.get("n_read"),
    }
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
finally:
    stop_server(p, lf)

# Part 2: Confusable near-identical codes at 28k context
log("=== PART 2: CONFUSABLE CODES STRESS (28k) ===")
targets = [
    ("bay alpha", "KX-4821", 0.04),
    ("bay bravo", "KX-4827", 0.12),
    ("bay charlie", "KX-4812", 0.20),
    ("bay delta", "KX-4871", 0.28),
    ("bay echo", "KX-4129", 0.36),
    ("bay foxtrot", "KX-4219", 0.44),
    ("bay golf", "KX-4811", 0.52),
    ("bay hotel", "KX-4817", 0.60),
]
facts = []
queries = []
for bay, code, frac in targets:
    facts.append((frac, f"Security log: the access passkey for {bay} is {code}."))
    queries.append({"bay": bay, "code": code, "frac": frac,
                    "q": f"Question: What is the exact access passkey for {bay}?"})

configs = [
    ("stock_f16", None),
    ("stock_q4", "q4_mode"),
    ("hkv_fp16", "fp16"),
    ("hkv_int8", "int8"),
]

stress_res = {}
docs_by_len = {}
for cname, mode in configs:
    cold = mode if mode in ("fp16", "int8") else None
    p, lf = start_server(cname, hkv_cold=cold)
    try:
        pool = tok("\n".join(filler_line(i) for i in range(3500)))
        hdr = tok("<|start|>assistant to=user<|message|>", parse_special=True)
        if 28000 not in docs_by_len:
            docs_by_len[28000] = build_exact_ids(28000, facts, pool)
            json.dump(docs_by_len[28000], open(os.path.join(SCRATCH, "confusable_doc_ids.json"), "w"))
        doc = docs_by_len[28000]

        cres = {}
        for qi, q in enumerate(queries):
            suf = tok("\n\n" + q["q"] + "\nAnswer:", False) + hdr
            body = {"prompt": doc + suf, "n_predict": 40, "temperature": 0.0, "n_probs": 50,
                    "cache_prompt": (qi > 0), "ignore_eos": True}
            t0 = time.time()
            r = post("/completion", body, timeout=900)
            dt = time.time() - t0
            content = r.get("content", "")
            cp = r.get("completion_probabilities", [])
            top = (cp[0].get("top_logprobs") or []) if cp else []
            dist = {}
            for t in top:
                dist[str(t["id"])] = math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0.0)

            # Extract KX-XXXX token ids probability mass (look for KX or first chunk)
            first_code_piece = q["code"].split("-")[0]  # KX
            id_kx1 = tok(first_code_piece, False)
            id_kx2 = tok(" " + first_code_piece, False)
            p_first_piece = dist.get(str(id_kx1[0]), 0.0) + (dist.get(str(id_kx2[0]), 0.0) if id_kx2 else 0.0)

            # Exact first line match (model usually answers code on first line)
            first_line = content.strip().splitlines()[0] if content.strip() else ""
            exact_hit = q["code"] in first_line
            anywhere_hit = q["code"] in content

            cres[q["bay"]] = {
                "expected_code": q["code"],
                "content": content,
                "first_line": first_line,
                "exact_first_line_hit": exact_hit,
                "anywhere_hit": anywhere_hit,
                "p_kx_prefix": round(p_first_piece, 6),
                "wall_s": round(dt, 2),
                "dist": dist,
            }
            log(f"{cname} {q['bay']} (exp {q['code']}): first_line={first_line!r} hit={exact_hit} wall={dt:.1f}s")
        stress_res[cname] = cres
        out["confusable_28k"] = stress_res
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        stop_server(p, lf)

# Summary printout
lines = []
for q in queries:
    bay = q["bay"]
    lines.append(f"{bay} (expected {q['code']}):")
    ref_top = (stress_res["stock_f16"][bay]["dist"])
    for cname, _ in configs:
        e = stress_res[cname][bay]
        lines.append(f"  {cname:10s} hit={e['exact_first_line_hit']} p_kx={e['p_kx_prefix']:.4f} first_line={e['first_line']!r}")
txt = "\n".join(lines)
open(os.path.join(SCRATCH, "confusable_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
for l in lines:
    log(l)
log("STRESS AND STATE COMPLETE")
