import json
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


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def tok(text):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": False}, timeout=300)["tokens"]


# 12 distinct exact facts per segment = 48 verbatim facts total, high density.
WORDS = ["amber", "bravo", "cobalt", "delta", "ember", "falcon", "garnet", "harbor", "indigo", "jade", "kestrel", "lunar",
         "mango", "nitro", "onyx", "prism", "quartz", "raven", "solar", "topaz", "umber", "vortex", "willow", "xenon"]
PREFIX = ["TKN", "KEY", "ID", "REF", "SIG", "CHK", "COD", "VAL"]

FACTS = {}
ALL_Q = []
rng = random.Random(777)
for s in range(1, 5):
    FACTS[s] = []
    used_idx = set()
    for j in range(12):
        # unique word + unique number code
        wi = (s * 13 + j * 7) % len(WORDS)
        w = WORDS[wi]
        pre = PREFIX[j % len(PREFIX)]
        num = 1000 + ((s * 97 + j * 211) % 8999)
        code = f"{pre}-{w[:4].upper()}-{num}"
        label = f"case-{w}-{j} of shard {s}{j}"
        fact = f"Debug note [{s}-{j}]: for {label} the exact token is {code}."
        q = f"What is the exact token for {label}?"
        FACTS[s].append((f"s{s}f{j}", fact, q, code))
        ALL_Q.append({"kind": "verbatim", "seg": s, "key": f"s{s}f{j}", "q": q, "expect": code})

GIST = {
    1: ("Decision: we switched primary storage from MySQL to PostgreSQL logical replication.", "What did we switch primary storage to?", "PostgreSQL"),
    2: ("Decision: background workers now use bounded queues of 512 items instead of unbounded queues.", "What queue size was chosen for background workers?", "512"),
    3: ("Decision: authentication tokens are now rotated every 15 minutes instead of hourly.", "How often are auth tokens now rotated?", "15 minutes"),
    4: ("Decision: deploys are rolled out by region in batches of three regions per wave.", "How many regions per deploy wave were chosen?", "three"),
}
for s in range(1, 5):
    ALL_Q.append({"kind": "gist", "seg": s, "key": f"g{s}", "q": GIST[s][1], "expect": GIST[s][2]})


def filler(seg, idx):
    r = random.Random(seg * 99991 + idx * 4127)
    fn = r.choice(["handleRequest", "parseConfig", "syncTable", "rotateKeys", "validateBatch", "mergeDelta", "flushBuffer", "rebuildIndex"])
    fl = r.choice(["src/server/api.cc", "src/db/replica.rs", "src/auth/session.py", "tools/worker/jobs.go", "lib/codec/pack.cc"])
    return f"[log {seg}:{idx}] {fl}:{r.randint(10,900)} {fn}() returned code {r.randint(0,9)} in {r.randint(1,200)}ms args=({r.randint(1,999)},{r.randint(1,99)}) thread={r.randint(1,32)}"


def build_seg(s):
    parts = []
    fact_positions = [20, 60, 100, 140, 180, 220, 260, 300, 340, 380, 420, 460]
    for i in range(500):
        if i in fact_positions:
            parts.append(FACTS[s][fact_positions.index(i)][1])
        if i == 250:
            parts.append(GIST[s][0])
        parts.append(filler(s, i))
    return "\n".join(parts)


# Generic, realistic agent compaction prompt: NO list of fact categories and tight word budget.
GENERIC_COMPACT = (
    "Summarize the coding agent session so far for continuation. Be concise (strictly under 220 words). "
    "Focus on the current goal, main decisions, what was done, and next steps.\n\nCONVERSATION:\n"
)
ANSWER_TAIL = "\nAnswer concisely with the exact token/value if known.\n"

COMMON_SRV = [EXE, "-m", MODEL, "-c", "131072", "-b", "512", "-ub", "256", "-ctk", "q4_0", "-ctv", "q4_0",
              "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16", "--flash-attn", "on", "-ngl", "99",
              "--fit", "off", "--parallel", "1", "--load-mode", "none", "--no-warmup", "-t", "20", "-tb", "20",
              "--host", "127.0.0.1", "--port", str(PORT)]

out = {}
out_path = os.path.join(SCRATCH, "compaction_hard_results.json")


def start_and_wait(name, extra):
    lf = open(os.path.join(SCRATCH, f"{name}.log"), "w")
    p = subprocess.Popen(COMMON_SRV + extra, env=env, stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 180:
        if p.poll() is not None:
            lf.close()
            raise RuntimeError(f"{name} exited code={p.returncode}")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    log(f"{name} healthy pid={p.pid}")
                    return p, lf
        except Exception:
            pass
        time.sleep(1)
    p.terminate()
    raise RuntimeError(f"{name} timeout")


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


seg_texts = {s: build_seg(s) for s in range(1, 5)}

# Prepare segment token IDs + full stock baseline on stock server
log("=== ROUND 2 PREP + FULL STOCK ARM ===")
p, lf = start_and_wait("c2_stock_a", [])
try:
    seg_ids = {s: tok("\n\n---\n") + tok(seg_texts[s]) for s in range(1, 5)}
    full_ids = []
    for s in range(1, 5):
        full_ids.extend(seg_ids[s])
    hdr = [200022] + tok("assistant to=user") + [200023]
    raw_len = len(full_ids)
    log(f"Round 2 raw session tokens = {raw_len}")

    fs_ans = []
    for qi, q in enumerate(ALL_Q):
        qtext = "\n\nQuestion: " + q["q"] + "\n" + ANSWER_TAIL
        p_ids = full_ids + tok(qtext) + hdr
        r = post("/completion", {"prompt": p_ids, "n_predict": 32, "temperature": 0.0, "cache_prompt": (qi > 0)}, timeout=900)
        c = r.get("content", "")
        pn = (r.get("timings") or {}).get("prompt_n") or 0
        hit = q["expect"].lower() in c.lower()
        fs_ans.append({"kind": q["kind"], "seg": q["seg"], "expected": q["expect"], "content": c, "hit": hit, "prompt_n": pn})
    out["full_stock"] = {"answers": fs_ans, "raw_len": raw_len}
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
finally:
    stop(p, lf)

# Compacted arm: 4 rounds of iterative generic summary-of-summary
log("=== ROUND 2 COMPACTED ARM (generic prompt, <=220 words, iterative summary of summary) ===")
p, lf = start_and_wait("c2_stock_b", [])
try:
    hdr = [200022] + tok("assistant to=user") + [200023]
    running = ""
    comp_log = []
    for s in range(1, 5):
        txt = ""
        if running:
            txt += "Previous session summary:\n" + running + "\n\n"
        txt += f"New session segment {s}:\n" + seg_texts[s]
        p_ids = tok(GENERIC_COMPACT + txt + "\n\nSUMMARY:") + hdr
        t0 = time.time()
        r = post("/completion", {"prompt": p_ids, "n_predict": 1200, "temperature": 0.0}, timeout=1200)
        dt = time.time() - t0
        raw = r.get("content", "").replace("<|start|>", "").replace("<|message|>", "").replace("<|end|>", "").strip()
        running = raw
        stoks = len(tok(running))
        pn = (r.get("timings") or {}).get("prompt_n") or 0
        comp_log.append({"seg": s, "tokens": stoks, "prompt_n": pn, "wall_s": round(dt, 2), "summary": running})
        log(f"Iterative compaction {s}: tokens={stoks} wall={dt:.1f}s sample={running[:160]!r}")
        json.dump(out | {"comp_log_partial": comp_log}, open(out_path, "w", encoding="utf-8"), indent=2)

    base_ids = tok("Summary of earlier session:\n" + running + "\n")
    c_ans = []
    for q in ALL_Q:
        p_ids = base_ids + tok("\n\nQuestion: " + q["q"] + "\n" + ANSWER_TAIL) + hdr
        r = post("/completion", {"prompt": p_ids, "n_predict": 32, "temperature": 0.0, "cache_prompt": False}, timeout=900)
        c = r.get("content", "")
        pn = (r.get("timings") or {}).get("prompt_n") or 0
        hit = q["expect"].lower() in c.lower()
        c_ans.append({"kind": q["kind"], "seg": q["seg"], "expected": q["expect"], "content": c, "hit": hit, "prompt_n": pn})
    out["compacted_iterative"] = {"answers": c_ans, "final_context_tokens": len(base_ids), "comp_log": comp_log}
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
finally:
    stop(p, lf)

# Tiered arm: full uncompacted session on HKV int8 cold
log("=== ROUND 2 TIERED ARM (HKV int8 cold, no compaction) ===")
cdir = os.path.join(SCRATCH, "cold-comp-hard")
os.makedirs(cdir, exist_ok=True)
p, lf = start_and_wait("c2_hkv", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache",
                                  "--hkv-hot-window", "512", "--hkv-sink", "4", "--hkv-dir", cdir])
try:
    hdr = [200022] + tok("assistant to=user") + [200023]
    seg_ids = {s: tok("\n\n---\n") + tok(seg_texts[s]) for s in range(1, 5)}
    cum = []
    for s in range(1, 5):
        cum = cum + seg_ids[s]
        # Push incremental segment into tiered cache with a tiny probe; full_ids token sequence differs at tail so
        # later questions reuse prefix up to len(seg_ids[0]+...+seg_ids[s]) via cache_prompt.
        p_ids = cum + tok("\n\nAcknowledge briefly.\n") + hdr
        r = post("/completion", {"prompt": p_ids, "n_predict": 4, "temperature": 0.0, "cache_prompt": (s > 1)}, timeout=1200)
        log(f"Tiered ingest seg {s}: cum={len(cum)} prompt_n={(r.get('timings') or {}).get('prompt_n')}")
    full_ids = cum
    t_ans = []
    for qi, q in enumerate(ALL_Q):
        qtext = "\n\nQuestion: " + q["q"] + "\n" + ANSWER_TAIL
        p_ids = full_ids + tok(qtext) + hdr
        r = post("/completion", {"prompt": p_ids, "n_predict": 32, "temperature": 0.0, "cache_prompt": True}, timeout=900)
        c = r.get("content", "")
        pn = (r.get("timings") or {}).get("prompt_n") or 0
        hit = q["expect"].lower() in c.lower()
        t_ans.append({"kind": q["kind"], "seg": q["seg"], "expected": q["expect"], "content": c, "hit": hit, "prompt_n": pn})
        if qi < 5 or not hit:
            log(f"  [tiered] seg{q['seg']} exp={q['expect']} hit={hit} content={c!r}")
    out["tiered_full"] = {"answers": t_ans, "raw_len": len(full_ids)}
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
finally:
    stop(p, lf)

lines = []
for arm in ("full_stock", "compacted_iterative", "tiered_full"):
    ans = out.get(arm, {}).get("answers", [])
    v = [a for a in ans if a["kind"] == "verbatim"]
    g = [a for a in ans if a["kind"] == "gist"]
    vh = sum(1 for a in v if a["hit"])
    gh = sum(1 for a in g if a["hit"])
    lines.append(f"=== {arm}: verbatim {vh}/{len(v)} ({100.0*vh/max(1,len(v)):.1f}%), gist {gh}/{len(g)} ===")
    if arm == "compacted_iterative":
        lines.append(f"  final context tokens={out[arm]['final_context_tokens']} per-summary tokens={[c['tokens'] for c in out[arm]['comp_log']]}")
    for seg in range(1, 5):
        sv = [a for a in v if a["seg"] == seg]
        sh = sum(1 for a in sv if a["hit"])
        lines.append(f"  seg {seg} verbatim (compacted {5-seg}x for compacted arm): {sh}/{len(sv)}")
        if arm == "compacted_iterative":
            for a in sv:
                if not a["hit"]:
                    lines.append(f"      MISS expected={a['expected']!r} got={a['content']!r}")

txt = "\n".join(lines)
open(os.path.join(SCRATCH, "compaction_hard_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
log(txt)
log("ROUND 2 COMPACTION COMPLETE")
