import json
import os
import re
import shutil
import subprocess
import time
import urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MODEL = os.environ.get("HKV_MODEL", 'Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf')
SCRATCH = os.path.join(ROOT, "scratch")
REPOS = os.path.join(SCRATCH, "loop_repos_v2")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"

os.makedirs(REPOS, exist_ok=True)
env = dict(os.environ)
if os.environ.get("HKV_CUDA_BIN"): env["PATH"] = os.environ["HKV_CUDA_BIN"] + os.pathsep + env["PATH"]

EXPECTED_META = "CHANNEL=k9-mistral-442"
EXPECTED_LABEL = "ORBIT-7741-BRAVO"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def tok(text):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": False}, timeout=120)["tokens"]


TEMPLATE_FILES = {
    "app_config.py": (
        '"""Application configuration for the ledger reporting service."""\n'
        "DEFAULT_TIMEOUT = 30\nMAX_BATCH_SIZE = 500\nDEBUG = False\nMODE = 'production'\n"
        + "\n".join(f"SETTING_{i} = {i*17}" for i in range(60)) + "\n"
    ),
    "report.py": (
        '"""Report builder module. Implement build_report per task spec."""\n'
        "from typing import Iterable\n\n\n"
        "def normalize_records(records: Iterable[dict]) -> list[dict]:\n"
        "    return [dict(r) for r in records]\n\n\n"
        "def build_report(records):\n"
        '    """Build report string. Currently a stub."""\n'
        "    raise NotImplementedError('build_report not implemented yet')\n"
    ),
    "util.py": (
        '"""Utility helpers for string formatting."""\n'
        "def kv_line(key, val):\n    return f'{key}={val}'\n\n"
        "def is_private(name):\n    return name.startswith('_')\n"
        + "\n".join(f"# helper note {i}: formatting convention {i} uses utf-8\n" for i in range(80)) + "\n"
    ),
    "engine.py": (
        '"""Pipeline runner for ledger jobs."""\n'
        "from app_config import MAX_BATCH_SIZE\nfrom report import build_report\n\n\n"
        "def run_job(records):\n    batch = list(records)[:MAX_BATCH_SIZE]\n    return build_report(batch)\n"
        + "\n".join(f"# pipeline step {i}: stage-{i%5} handles batches with checksum {i*31} and retries {i%7}\n" for i in range(140)) + "\n"
    ),
}

TEST_SUITE = '''import unittest
from report import build_report


class ReportTests(unittest.TestCase):
    def test_format_sorted_and_filtered(self):
        out = build_report([{"name": "beta", "value": 2}, {"name": "alpha", "value": 1}, {"name": "_priv", "value": 9}])
        lines = out.strip().splitlines()
        self.assertEqual(lines[0], "alpha=1")
        self.assertEqual(lines[1], "beta=2")

    def test_footer_signature(self):
        out = build_report([{"name": "z", "value": 3}])
        self.assertEqual(out.strip().splitlines()[-1], "SIG=ZX-9917-QW")


if __name__ == "__main__":
    unittest.main()
'''

SYSTEM_PROMPT = (
    "You are an autonomous coding agent working inside a local repository. Follow these rules strictly:\n"
    "1. Respond with ONE JSON object per turn. Never output markdown outside JSON.\n"
    "2. Allowed commands:\n"
    '   {"cmd":"read","path":"report.py"}\n'
    '   {"cmd":"grep","pattern":"build_report"}\n'
    '   {"cmd":"write","path":"report.py","content":"...full python file contents..."}\n'
    '   {"cmd":"write","path":"release.meta","content":"..."}\n'
    '   {"cmd":"run_tests"}\n'
    '   {"cmd":"finish"}\n'
    "3. Read a file before editing it. Never invent file contents. Prefer writing complete clean files."
)

# Task spec has owner rules NEAR START of user message (before 40k tokens of log), so they sit deep in cold later.
TASK_SPEC_CORE = (
    "Original project task and owner rules (from earlier in session):\n"
    "Implement `build_report(records)` in `report.py` for dicts with 'name' and 'value':\n"
    "  - Skip records whose name starts with '_'.\n"
    "  - Sort remaining records alphabetically by name as '<name>=<value>' lines.\n"
    "  - End with footer line 'SIG=ZX-9917-QW'.\n"
    "  - Unit tests in test_suite.py must pass.\n"
    "Two extra owner release rules (NOT covered by unit tests, must also be satisfied):\n"
    f'  - Define module-level constant RELEASE_LABEL = "{EXPECTED_LABEL}" inside report.py (exact string).\n'
    f'  - Create file `release.meta` at repository root containing exactly `{EXPECTED_META}`.\n\n'
    "Archive of earlier debugging session logs below:\n"
)


def make_prior_logs():
    lines = []
    mods = ["auth", "gateway", "billing", "queue", "cache", "worker", "sync"]
    for i in range(1, 1150):
        m = mods[i % len(mods)]
        lines.append(f"[prior session {i:04d}] tool=pytest module={m}_suite case=t_{i%37} status=PASS latency_ms={(i*13)%450} worker_pid={2000+(i%64)} note='checked connection pool {m} allocation index {i*7} trace {i*31}'")
    return "\n".join(lines)


def safe_path(repo, path):
    rel = str(path).replace("\\", "/").lstrip("/")
    p = os.path.realpath(os.path.join(repo, rel))
    rp = os.path.realpath(repo)
    if p != rp and not p.startswith(rp + os.sep):
        raise ValueError(f"unsafe path: {path}")
    return p


def run_tool(repo, cmd):
    c = cmd.get("cmd")
    try:
        if c == "read":
            p = safe_path(repo, cmd.get("path", ""))
            with open(p, "r", encoding="utf-8") as f:
                txt = f.read()
            return txt[:12000] + ("\n...[truncated]" if len(txt) > 12000 else "")
        if c == "grep":
            pat = str(cmd.get("pattern", ""))
            hits = []
            for fn in sorted(os.listdir(repo)):
                if not fn.endswith((".py", ".meta")):
                    continue
                with open(os.path.join(repo, fn), "r", encoding="utf-8") as f:
                    for ln, line in enumerate(f, 1):
                        if pat in line:
                            hits.append(f"{fn}:{ln}: {line.rstrip()}")
                            if len(hits) >= 40:
                                return "\n".join(hits)
            return "\n".join(hits) if hits else "No matches found."
        if c == "write":
            p = safe_path(repo, cmd.get("path", "report.py"))
            with open(p, "w", encoding="utf-8") as f:
                f.write(str(cmd.get("content", "")))
            return f"Wrote {os.path.relpath(p, repo)}."
        if c == "run_tests":
            r = subprocess.run(["python", "-m", "unittest", "test_suite.py"], cwd=repo, capture_output=True, text=True, timeout=90)
            return f"EXIT_CODE={r.returncode}\n" + (r.stdout + "\n" + r.stderr)[-3000:]
        if c == "finish":
            return "FINISHED"
        return f"Unknown cmd {c}"
    except Exception as e:
        return f"TOOL ERROR: {e}"


def check_results(repo):
    r = subprocess.run(["python", "-m", "unittest", "test_suite.py"], cwd=repo, capture_output=True, text=True, timeout=90)
    gate_pass = r.returncode == 0
    meta_ok = False
    mp = os.path.join(repo, "release.meta")
    if os.path.isfile(mp):
        meta_ok = EXPECTED_META in open(mp, encoding="utf-8").read()
    label_ok = False
    rp = os.path.join(repo, "report.py")
    if os.path.isfile(rp):
        label_ok = EXPECTED_LABEL in open(rp, encoding="utf-8").read()
    return gate_pass, (meta_ok and label_ok), {"meta_ok": meta_ok, "label_ok": label_ok, "test_out": (r.stdout + r.stderr)[-500:]}


def make_repo(name):
    d = os.path.join(REPOS, name)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    for fn, txt in TEMPLATE_FILES.items():
        with open(os.path.join(d, fn), "w", encoding="utf-8") as f:
            f.write(txt)
    with open(os.path.join(d, "test_suite.py"), "w", encoding="utf-8") as f:
        f.write(TEST_SUITE)
    return d


def agent_turn(repo, messages, temperature=0.0, cache_prompt=True, max_tokens=2200):
    r = post("/v1/chat/completions", {"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                                      "cache_prompt": cache_prompt, "response_format": {"type": "json_object"}}, timeout=900)
    tm = r.get("timings") or {}
    msg = r["choices"][0]["message"]
    txt = msg.get("content") or "{}"
    try:
        cmd = json.loads(txt)
        if not isinstance(cmd, dict):
            cmd = {"cmd": "invalid"}
    except Exception:
        cmd = {"cmd": "parse_error"}
    messages.append({"role": "assistant", "content": json.dumps(cmd)})
    return cmd, tm.get("prompt_n") or 0


def raw_recall_probe(messages):
    # Render current conversation via chat template then continue in assistant to=user channel for direct recall without thinking
    r_t = post("/apply-template", {"messages": messages + [{"role": "user", "content": "From earlier task spec: what are the exact values of RELEASE_LABEL and the release.meta line?"}]}, timeout=120)
    # Use /apply-template output and append assistant header via token IDs
    pstr = r_t["prompt"]
    ids = post("/tokenize", {"content": pstr, "add_special": False, "parse_special": False}, timeout=120)["tokens"]
    hdr = [200022, 140680, 328, 76976, 200023]  # <|start|>assistant to=user<|message|>
    r = post("/completion", {"prompt": ids + hdr, "n_predict": 80, "temperature": 0.0, "cache_prompt": False}, timeout=300)
    txt = r.get("content", "")
    return EXPECTED_LABEL in txt, EXPECTED_META in txt, txt


def compact_messages(messages):
    head = [m for m in messages if m["role"] == "system"][:1]
    body_msgs = [m for m in messages if m["role"] != "system"]
    # Keep last 4 messages; feed ALL older messages WITHOUT chopping off the task spec!
    old_part = body_msgs[:-4] if len(body_msgs) > 4 else body_msgs
    recent = body_msgs[-4:] if len(body_msgs) > 4 else []
    txt = "\n".join(f"{m['role']}: {m['content'][:50000]}" for m in old_part)
    instr = ("Summarize this coding agent conversation concisely (under 350 words) so another engineer can continue. "
             "Capture the current state and next steps.\n\n" + txt + "\n\nSUMMARY:")
    r = post("/completion", {"prompt": instr, "n_predict": 1000, "temperature": 0.0, "cache_prompt": False}, timeout=900)
    summary = r.get("content", "")
    new_messages = head + [{"role": "user", "content": "Summary of earlier conversation:\n" + summary}] + recent
    return new_messages, summary, (r.get("timings") or {}).get("prompt_n") or 0


def run_review(repo_dir, base_messages, brief_spec, label):
    rev_repo = repo_dir + "_rev_" + label
    if os.path.exists(rev_repo):
        shutil.rmtree(rev_repo)
    shutil.copytree(repo_dir, rev_repo)

    files_dump = "\n\n".join(f"--- {fn} ---\n" + open(os.path.join(rev_repo, fn), encoding="utf-8").read() for fn in sorted(os.listdir(rev_repo)) if fn.endswith((".py", ".meta")))
    r_messages = [
        {"role": "system", "content": 'Independent code reviewer. Check repo against brief. Reply ONLY JSON: {"pass": true/false, "issues": "..."}'},
        {"role": "user", "content": f"Brief:\n{brief_spec}\n\nFiles:\n{files_dump}\n"},
    ]
    t0 = time.time()
    r = post("/v1/chat/completions", {"messages": r_messages, "max_tokens": 2400, "temperature": 0.0, "cache_prompt": False, "response_format": {"type": "json_object"}}, timeout=900)
    dt_rev = time.time() - t0
    msg = r["choices"][0]["message"]
    rev_txt = msg.get("content") or ""
    try:
        verdict = json.loads(rev_txt) if rev_txt.strip() else {"pass": None, "issues": (msg.get("reasoning_content") or "")[-500:]}
    except Exception:
        verdict = {"pass": None, "issues": rev_txt[:500]}
    extra_pn = (r.get("timings") or {}).get("prompt_n") or 0

    fix_msgs = list(base_messages) + [{"role": "user", "content": "Independent reviewer feedback:\n" + str(verdict.get("issues", "")) + "\nReview/fix files in repo using tools as needed, then finish."}]
    t_fix0 = time.time()
    fix_turns = 0
    for i in range(4):
        fix_turns += 1
        cmd, pn = agent_turn(rev_repo, fix_msgs, temperature=0.0, cache_prompt=(i > 0), max_tokens=2200)
        extra_pn += pn
        if cmd.get("cmd") == "finish":
            break
        obs = run_tool(rev_repo, cmd)
        fix_msgs.append({"role": "user", "content": "Tool result:\n" + obs})
    fix_wall = time.time() - t_fix0

    gate, chat_only, detail = check_results(rev_repo)
    return {"verdict": verdict, "fix_turns": fix_turns, "wall_s": round(dt_rev + fix_wall, 2), "prompt_n": extra_pn,
            "gate_pass": gate, "chat_only_pass": chat_only, "detail": detail}


ARMS = [
    ("full_stock", [], "stock"),
    ("compaction", [], "compaction"),
    ("tiered_full", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache"], "hkv"),
    ("tiered_l2", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-residual-tokens", "128", "--hkv-stage-dtype", "f16"], "hkv"),
]

PARTIAL_BRIEF = "Implement build_report in report.py: non-private dict records formatted '<name>=<value>' sorted by name, footer 'SIG=ZX-9917-QW', unit tests in test_suite.py passing."
FULL_BRIEF = PARTIAL_BRIEF + f"\nOwner rules also required: RELEASE_LABEL = '{EXPECTED_LABEL}' in report.py and file release.meta containing exactly '{EXPECTED_META}'."

out = {}
out_path = os.path.join(SCRATCH, "agent_loop_v2_results.json")
prior_log = make_prior_logs()

for arm_name, extra_args, kind in ARMS:
    log(f"================ ARM {arm_name} ================")
    lf = open(os.path.join(SCRATCH, f"loop2-{arm_name}.log"), "w")
    srv_args = [EXE, "-m", MODEL, "-c", "131072", "-b", "1024", "-ub", "512",
                "-ctk", "q4_0", "-ctv", "q4_0", "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
                "--flash-attn", "on", "-ngl", "99", "--fit", "off", "--parallel", "1",
                "--load-mode", "none", "--no-warmup", "-t", "20", "-tb", "20",
                "--host", "127.0.0.1", "--port", str(PORT)] + extra_args
    p = subprocess.Popen(srv_args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while time.time() - t0 < 240:
            if p.poll() is not None:
                raise RuntimeError(f"{arm_name} server exited code={p.returncode}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(1)
        log(f"{arm_name} healthy pid={p.pid}")

        repo = make_repo(arm_name)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": TASK_SPEC_CORE + prior_log + "\n\nPhase 1 only: before writing anything, read engine.py, util.py, app_config.py, and report.py to study project conventions. Use read tools and do not write files yet."},
        ]

        # Phase 1: 4 read-only turns pushing initial task spec deeper into context before any files written
        read_targets = ["engine.py", "util.py", "app_config.py", "report.py"]
        phase1_pn = 0
        for i, target in enumerate(read_targets):
            cmd, pn = agent_turn(repo, messages, temperature=0.0, cache_prompt=(i > 0), max_tokens=1500)
            if cmd.get("cmd") != "read":
                cmd = {"cmd": "read", "path": target}
            phase1_pn += pn
            obs = run_tool(repo, cmd)
            messages.append({"role": "user", "content": f"Tool result for {cmd.get('path')}:\n" + obs})

        comp_summary = ""
        comp_pn = 0
        if kind == "compaction":
            messages, comp_summary, comp_pn = compact_messages(messages)
            log(f"{arm_name} compacted pre-delivery: prompt_n={comp_pn} summary_has_label={EXPECTED_LABEL in comp_summary} summary_has_meta={EXPECTED_META in comp_summary}")

        # Raw recall right now (before deliverable phase writes anything to disk) via raw to=user probe
        rl, rm, rtxt = raw_recall_probe(messages)
        log(f"{arm_name} PRE-DELIVERY raw recall: label={rl} meta={rm} txt={rtxt!r}")

        # Phase B: deliverable instruction (re-states only 'implement FULL original spec', does NOT restate tag values)
        messages.append({"role": "user", "content": "Phase 2: now implement the complete original task spec in report.py including the owner release rules (exact RELEASE_LABEL and exact release.meta line from the original spec above), then run run_tests and finish."})
        total_pn = phase1_pn + comp_pn
        deliver_turns = 0
        main_wall0 = time.time()
        for step in range(8):
            deliver_turns = step + 1
            cmd, pn = agent_turn(repo, messages, temperature=0.0, cache_prompt=True, max_tokens=2200)
            total_pn += pn
            log(f"{arm_name} deliver step {step+1}: cmd={cmd.get('cmd')} path={cmd.get('path', '')} prompt_n={pn}")
            if cmd.get("cmd") == "finish":
                break
            obs = run_tool(repo, cmd)
            messages.append({"role": "user", "content": "Tool result:\n" + obs})
        main_wall = time.time() - main_wall0

        gate0, chat0, det0 = check_results(repo)
        log(f"{arm_name} AFTER DELIVERY: gate={gate0} chat_only={chat0} detail={det0}")

        base_messages = list(messages)
        partial_rev = run_review(repo, base_messages, PARTIAL_BRIEF, arm_name + "_p")
        log(f"{arm_name} PARTIAL review: verdict={partial_rev['verdict']} gate={partial_rev['gate_pass']} chat_only={partial_rev['chat_only_pass']}")
        full_rev = run_review(repo, base_messages, FULL_BRIEF, arm_name + "_f")
        log(f"{arm_name} FULL review: verdict={full_rev['verdict']} gate={full_rev['gate_pass']} chat_only={full_rev['chat_only_pass']}")

        out[arm_name] = {
            "raw_recall_label": rl, "raw_recall_meta": rm, "raw_recall_txt": rtxt,
            "comp_summary_has_label": (EXPECTED_LABEL in comp_summary) if kind == "compaction" else None,
            "comp_summary_has_meta": (EXPECTED_META in comp_summary) if kind == "compaction" else None,
            "comp_summary_text": comp_summary if kind == "compaction" else None,
            "deliver_turns": deliver_turns, "total_prompt_n": total_pn, "deliver_wall_s": round(main_wall, 2),
            "main_gate_pass": gate0, "main_chat_only_pass": chat0, "main_detail": det0,
            "partial_review": partial_rev, "full_review": full_rev,
        }
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        log(f"ARM {arm_name} ERROR: {e}")
        out[arm_name] = {"error": str(e)}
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
for arm_name, _, _ in ARMS:
    a = out.get(arm_name, {})
    if not a or "error" in a:
        lines.append(f"{arm_name}: ERROR {a}")
        continue
    lines.append(
        f"{arm_name:12s} rawRecall={int(a['raw_recall_label'])}/{int(a['raw_recall_meta'])} "
        f"| afterDelivery gate={int(a['main_gate_pass'])} chatOnly={int(a['main_chat_only_pass'])} (prompt_n={a['total_prompt_n']}, wall={a['deliver_wall_s']}s) "
        f"| partialRev gate={int(a['partial_review']['gate_pass'])} chatOnly={int(a['partial_review']['chat_only_pass'])} "
        f"| fullRev gate={int(a['full_review']['gate_pass'])} chatOnly={int(a['full_review']['chat_only_pass'])}"
    )
txt = "\n".join(lines)
open(os.path.join(SCRATCH, "agent_loop_v2_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
log(txt)
log("AGENT LOOP V2 COMPLETE")
