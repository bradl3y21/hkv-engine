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


# Verbatim facts per segment (4 each = 16 total)
FACTS_BY_SEG = {
    1: [
        ("gateway_token", "Ops note: the staging gateway API key is ZT-8QW2ER-9917.", "What is the staging gateway API key?", "ZT-8QW2ER-9917"),
        ("manifest_path", "Ops note: the worker manifest file lives at path worker_manifest_4193.json in release 7.", "What is the exact worker manifest filename mentioned in the notes?", "worker_manifest_4193.json"),
        ("err_code", "Ops note: the importer raised error code ZX-40917-PLUM twice yesterday.", "What was the exact importer error code?", "ZX-40917-PLUM"),
        ("shard_key", "Ops note: for shard nine the partition key is 639-ABC-77.", "What is the partition key for shard nine?", "639-ABC-77"),
    ],
    2: [
        ("build_tag", "Build log note: the release signing tag is SIG-44BN7Q-2210.", "What is the exact release signing tag?", "SIG-44BN7Q-2210"),
        ("cfg_flag", "Build log note: enable flag --strict-page-quota-928 for the scheduler test.", "What is the exact scheduler test flag mentioned?", "--strict-page-quota-928"),
        ("db_conn", "Build log note: the read replica pool listens on TCP port 16483 with pool size 73.", "Which TCP port does the read replica pool listen on?", "16483"),
        ("nonce", "Build log note: test fixture nonce is NONCE-P8M3V6-5521.", "What is the exact test fixture nonce?", "NONCE-P8M3V6-5521"),
    ],
    3: [
        ("crate_hash", "Checksum sheet: package alpine-bundle sha256 prefix is a91f0c7e44b2.", "What is the exact sha256 prefix for package alpine-bundle?", "a91f0c7e44b2"),
        ("queue_name", "Queue config: priority lane name is lane_pulsar_north_07.", "What is the exact priority lane name?", "lane_pulsar_north_07"),
        ("timeout", "Timeout config: watchdog timeout is set to 38417 ms.", "What is the exact watchdog timeout in milliseconds?", "38417"),
        ("probe_id", "Probe config: synthetic probe ID is PRB-7731-KIT-06.", "What is the exact synthetic probe ID?", "PRB-7731-KIT-06"),
    ],
    4: [
        ("vault_pin", "Handoff note: temporary audit locker pin is LP-5029-QQZ.", "What is the exact temporary audit locker pin?", "LP-5029-QQZ"),
        ("env_var", "Handoff note: override environment variable HKV_SPILL_MODE_441 to strict.", "Which exact environment variable was noted for strict override?", "HKV_SPILL_MODE_441"),
        ("cert_fp", "Handoff note: leaf certificate fingerprint suffix is 9E:41:BB:77:C3.", "What is the exact certificate fingerprint suffix?", "9E:41:BB:77:C3"),
        ("ticket", "Handoff note: incident ticket to close after patch is INC-884120.", "Which exact incident ticket should be closed after patch?", "INC-884120"),
    ],
}

GIST_BY_SEG = {
    1: ("Decision: for the billing rewrite we chose event-sourcing with PostgreSQL outbox.", "What approach was chosen for the billing rewrite?", "outbox"),
    2: ("Decision: we decided to replace the custom RPC layer with gRPC over HTTP/2.", "What did we decide to use instead of the custom RPC layer?", "gRPC"),
    3: ("Decision: for session state failover we selected Redis Sentinel quorum.", "What was chosen for session state failover?", "Sentinel"),
    4: ("Decision: the rollout strategy is a blue-green cutover with 15-minute canary checks.", "What is the rollout strategy?", "blue-green"),
}


def filler_code_line(seg, idx):
    rng = random.Random(seg * 100000 + idx * 3571)
    verbs = ["compiled", "linked", "parsed", "uploaded", "validated", "scanned", "patched", "reloaded", "indexed"]
    files = ["src/net/session_pool.cpp", "tools/worker/pipeline.rs", "src/kv/arena.cc", "scripts/migrate.py", "internal/auth/token.go", "libs/compress/lz4.rs"]
    mods = ["router", "scheduler", "allocator", "codec", "watcher", "broker", "resolver", "executor"]
    paths = rng.choice(files)
    v = rng.choice(verbs)
    mod = rng.choice(mods)
    ln = rng.randint(10, 2500)
    ms = rng.randint(1, 480)
    return f"[trace seg{seg} #{idx}] module {mod} {v} {paths} at line {ln} in {ms} ms (status ok, worker {rng.randint(1, 48)}, heap {rng.randint(100, 4096)} KiB)"


def build_segments_raw():
    seg_texts = {}
    for s in range(1, 5):
        lines = []
        n_lines = 520
        fact_line_idx = [50, 170, 290, 410]
        facts = FACTS_BY_SEG[s]
        for i in range(n_lines):
            if i in fact_line_idx:
                f_idx = fact_line_idx.index(i)
                lines.append(facts[f_idx][1])
            if i == 350:
                lines.append(GIST_BY_SEG[s][0])
            lines.append(filler_code_line(s, i))
        seg_texts[s] = "\n".join(lines)
    return seg_texts


SEG_PATH = os.path.join(SCRATCH, "compaction_segments.json")

COMPACT_INSTR = (
    "You are compacting a coding agent's conversation context to save space for future turns. "
    "Write a dense summary (at most 450 words) of the session history below. Preserve all concrete technical details that may be needed later: "
    "exact API keys, filenames and paths, error codes, port numbers, flags, environment variable names, hashes, timeouts, ticket IDs, and architectural decisions. "
    "Keep the summary factual and concise.\n\nSESSION HISTORY:\n"
)

ANSWER_INSTR_TAIL = "\nAnswer concisely and accurately using the exact values from the notes if present."

out = {}
out_path = os.path.join(SCRATCH, "compaction_results.json")


def run_questions(prompt_base_ids, questions, tok_fn, hdr, label):
    # Use fresh prefill per question (cache_prompt False) for deterministic identical baseline or cache_prompt True?
    # Use cache_prompt=True with base prefix so prefix KV reused; measure prompt_n and recall.
    res = []
    total_prompt_n = 0
    for qi, q in enumerate(questions):
        qtext = "\n\nQuestion: " + q["q"] + ANSWER_INSTR_TAIL + "\n"
        p_ids = prompt_base_ids + tok_fn(qtext) + hdr
        body = {"prompt": p_ids, "n_predict": 40, "temperature": 0.0, "cache_prompt": (qi > 0)}
        t0 = time.time()
        r = post("/completion", body)
        dt = time.time() - t0
        content = r.get("content", "")
        pn = (r.get("timings") or {}).get("prompt_n") or 0
        total_prompt_n += pn
        hit = q["expect"].lower() in content.lower()
        res.append({"kind": q["kind"], "seg": q["seg"], "key": q["key"], "expected": q["expect"], "content": content, "hit": hit, "wall_s": round(dt, 2), "prompt_n": pn})
        log(f"  [{label}] seg{q['seg']} {q['kind']} {q['key']}: hit={hit} content={content!r}")
    return res, total_prompt_n


ALL_QUESTIONS = []
for s in range(1, 5):
    for key, fact, q, expect in FACTS_BY_SEG[s]:
        ALL_QUESTIONS.append({"kind": "verbatim", "seg": s, "key": key, "q": q, "expect": expect})
    gq = GIST_BY_SEG[s]
    ALL_QUESTIONS.append({"kind": "gist", "seg": s, "key": f"gist_{s}", "q": gq[1], "expect": gq[2]})

COMMON_SRV = [EXE, "-m", MODEL, "-c", "131072", "-b", "512", "-ub", "256", "-ctk", "q4_0", "-ctv", "q4_0",
              "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16", "--flash-attn", "on", "-ngl", "99",
              "--fit", "off", "--parallel", "1", "--load-mode", "none", "--no-warmup", "-t", "20", "-tb", "20",
              "--host", "127.0.0.1", "--port", str(PORT)]


def start_and_wait(name, extra_args):
    logp = os.path.join(SCRATCH, f"{name}.server.log")
    lf = open(logp, "w")
    p = subprocess.Popen(COMMON_SRV + extra_args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 180:
        if p.poll() is not None:
            lf.close()
            raise RuntimeError(f"{name} exited early code={p.returncode}")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    log(f"{name} healthy pid={p.pid}")
                    return p, lf
        except Exception:
            pass
        time.sleep(1)
    p.terminate()
    lf.close()
    raise RuntimeError(f"{name} health timeout")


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


# Prepare segment texts and segment token IDs once via stock_fresh server (also used as full_stock arm)
seg_texts = build_segments_raw()
if os.path.exists(SEG_PATH):
    seg_ids = {int(k): v for k, v in json.load(open(SEG_PATH)).items()}
else:
    seg_ids = None

# Run 1: full_stock (uncompacted 68k session on stock KV) AND compaction via Glimmer itself on separate server
log("=== ARM 1+2: stock server for full_stock uncompacted reference and compaction arm ===")
p, lf = start_and_wait("comp_stock_srv", [])
try:
    hdr = [200022] + tok("assistant to=user") + [200023]
    if seg_ids is None:
        seg_ids = {}
        for s in range(1, 5):
            sep_ids = tok("\n\n=== Session part %d ===\n" % s)
            seg_ids[s] = sep_ids + tok(seg_texts[s])
        json.dump({str(k): v for k, v in seg_ids.items()}, open(SEG_PATH, "w"))

    full_ids = []
    for s in range(1, 5):
        full_ids.extend(seg_ids[s])
    raw_len = len(full_ids)
    log(f"Full uncompacted session token count: {raw_len}")

    log("Running full_stock (uncompacted full context) ...")
    fs_res, fs_prompt_n = run_questions(full_ids, ALL_QUESTIONS, tok, hdr, "full_stock")
    out["full_stock"] = {"answers": fs_res, "qa_total_prompt_n": fs_prompt_n, "context_tokens": raw_len}
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
finally:
    stop(p, lf)

# Run 2: compaction arm on its own stock server (also generates summaries)
log("=== ARM 2: compaction arm (Glimmer summarizes after each segment, stock KV) ===")
p, lf = start_and_wait("comp_loop_srv", [])
try:
    hdr = [200022] + tok("assistant to=user") + [200023]
    running_summary = ""
    compaction_details = []
    total_comp_prompt_n = 0
    total_comp_gen_n = 0
    for s in range(1, 5):
        hist_text = ""
        if running_summary:
            hist_text += "Previous compacted summary of earlier session:\n" + running_summary + "\n\n"
        hist_text += f"Latest session segment {s}:\n" + seg_texts[s]
        c_prompt = tok(COMPACT_INSTR + hist_text + "\n\nSUMMARY:") + hdr
        t0 = time.time()
        r = post("/completion", {"prompt": c_prompt, "n_predict": 1400, "temperature": 0.0}, timeout=1200)
        dt = time.time() - t0
        tm = r.get("timings") or {}
        raw_sum = r.get("content", "")
        # Clean possible special token echoes from string
        running_summary = raw_sum.replace("<|start|>", "").replace("<|message|>", "").replace("<|end|>", "").strip()
        comp_prompt_n = tm.get("prompt_n") or 0
        comp_gen_n = tm.get("predicted_n") or 0
        total_comp_prompt_n += comp_prompt_n
        total_comp_gen_n += comp_gen_n
        comp_len_ids = len(tok(running_summary))
        compaction_details.append({"seg": s, "summary_chars": len(running_summary), "summary_tokens": comp_len_ids, "summary_text": running_summary, "wall_s": round(dt, 2)})
        log(f"Compaction after seg {s}: summary tokens={comp_len_ids} wall={dt:.1f}s sample={running_summary[:200]!r}")
        json.dump(out | {"compaction_details_partial": compaction_details}, open(out_path, "w", encoding="utf-8"), indent=2)

    # Questions asked on compacted context only (fresh prefill per question since summary is small)
    comp_base_ids = tok("Summary of the coding session so far:\n" + running_summary + "\n") + tok(ANSWER_INSTR_TAIL)
    comp_ctx_len = len(comp_base_ids)
    # Run each question on fresh context (cache_prompt False) so compacted summary is identical clean prefix
    c_res = []
    total_qa_prompt_n = 0
    for q in ALL_QUESTIONS:
        qtext = "\n\nQuestion: " + q["q"] + ANSWER_INSTR_TAIL + "\n"
        p_ids = comp_base_ids + tok(qtext) + hdr
        t0 = time.time()
        r = post("/completion", {"prompt": p_ids, "n_predict": 40, "temperature": 0.0, "cache_prompt": False})
        dt = time.time() - t0
        content = r.get("content", "")
        pn = (r.get("timings") or {}).get("prompt_n") or 0
        total_qa_prompt_n += pn
        hit = q["expect"].lower() in content.lower()
        c_res.append({"kind": q["kind"], "seg": q["seg"], "key": q["key"], "expected": q["expect"], "content": content, "hit": hit, "wall_s": round(dt, 2), "prompt_n": pn})
        log(f"  [compacted] seg{q['seg']} {q['kind']} {q['key']}: hit={hit} content={content!r}")

    out["compaction_details"] = compaction_details
    out["compacted"] = {
        "answers": c_res,
        "context_tokens_after_4_compactions": comp_ctx_len,
        "compaction_total_prompt_n": total_comp_prompt_n,
        "compaction_total_gen_n": total_comp_gen_n,
        "qa_total_prompt_n": total_qa_prompt_n,
        "raw_session_tokens": raw_len,
    }
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
finally:
    stop(p, lf)

# Run 3: tiered_full arm (HKV int8 cold, full uncompacted history fed turn by turn without compaction)
log("=== ARM 3: tiered_full (HKV int8 cold, no summarization, incremental turns) ===")
cdir = os.path.join(SCRATCH, "cold-comp-tiered")
os.makedirs(cdir, exist_ok=True)
p, lf = start_and_wait("comp_hkv_srv", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache", "--hkv-hot-window", "512", "--hkv-sink", "4", "--hkv-dir", cdir])
try:
    hdr = [200022] + tok("assistant to=user") + [200023]
    # Build turn prefixes incrementally
    turn_prefix_ids = []
    cumulative_ids = []
    t_prefill_total = 0.0
    total_prefill_n = 0
    for s in range(1, 5):
        cumulative_ids = cumulative_ids + seg_ids[s]
        # Short dummy suffix to push segment s into memory
        probe_q = "\n\nAcknowledge with OK." + ANSWER_INSTR_TAIL + "\n"
        p_ids = cumulative_ids + tok(probe_q) + hdr
        t0 = time.time()
        r = post("/completion", {"prompt": p_ids, "n_predict": 8, "temperature": 0.0, "cache_prompt": (s > 1)}, timeout=1200)
        dt = time.time() - t0
        pn = (r.get("timings") or {}).get("prompt_n") or 0
        t_prefill_total += dt
        total_prefill_n += pn
        log(f"Tiered ingest seg {s}: cumulative_tokens={len(cumulative_ids)} prompt_n_processed={pn} wall={dt:.1f}s")
        turn_prefix_ids.append(pn)

    t_res, t_qa_prompt_n = run_questions(cumulative_ids, ALL_QUESTIONS, tok, hdr, "tiered_full")
    out["tiered_full"] = {
        "answers": t_res,
        "ingest_wall_total_s": round(t_prefill_total, 2),
        "ingest_prompt_n_total": total_prefill_n,
        "ingest_prompt_n_per_turn": turn_prefix_ids,
        "qa_total_prompt_n": t_qa_prompt_n,
        "raw_session_tokens": len(cumulative_ids),
    }
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
finally:
    stop(p, lf)

# Summary
lines = []
for arm in ("full_stock", "compacted", "tiered_full"):
    ans = out.get(arm, {}).get("answers", [])
    v = [a for a in ans if a["kind"] == "verbatim"]
    g = [a for a in ans if a["kind"] == "gist"]
    vh = sum(1 for a in v if a["hit"])
    gh = sum(1 for a in g if a["hit"])
    lines.append(f"=== {arm}: verbatim recall {vh}/{len(v)} ({100.0*vh/max(1,len(v)):.1f}%), gist {gh}/{len(g)} ===")
    if arm == "compacted":
        lines.append(f"  context tokens after 4 compactions: {out[arm]['context_tokens_after_4_compactions']} (raw {out[arm]['raw_session_tokens']}), compaction prompt_n={out[arm]['compaction_total_prompt_n']}, gen_n={out[arm]['compaction_total_gen_n']}")
    elif arm == "tiered_full":
        lines.append(f"  tiered ingest prompt_n total={out[arm]['ingest_prompt_n_total']}, wall={out[arm]['ingest_wall_total_s']}s per turn={out[arm]['ingest_prompt_n_per_turn']}")
    for seg in range(1, 5):
        sv = [a for a in v if a["seg"] == seg]
        sh = sum(1 for a in sv if a["hit"])
        lines.append(f"  seg {seg} verbatim (compacted {5-seg}x / cold-aged): {sh}/{len(sv)}")

txt = "\n".join(lines)
open(os.path.join(SCRATCH, "compaction_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
log(txt)
log("COMPACTION VS TIERED TEST COMPLETE")
