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
REPOS = os.path.join(SCRATCH, "loop_repos")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"

os.makedirs(REPOS, exist_ok=True)
env = dict(os.environ)
if os.environ.get("HKV_CUDA_BIN"): env["PATH"] = os.environ["HKV_CUDA_BIN"] + os.pathsep + env["PATH"]

# Exact chat-only expectations
EXPECTED_META = "CHANNEL=k9-mistral-442"
EXPECTED_LABEL = "ORBIT-7741-BRAVO"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


TEMPLATE_FILES = {
    "app_config.py": (
        '"""Application configuration for the ledger reporting service."""\n'
        "DEFAULT_TIMEOUT = 30\n"
        "MAX_BATCH_SIZE = 500\n"
        "DEBUG = False\n"
        'MODE = "production"\n'
        "# Internal settings; do not edit unrelated constants.\n"
        + "\n".join(f"SETTING_{i} = {i*17}" for i in range(40)) + "\n"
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
        "def kv_line(key, val):\n"
        "    return f'{key}={val}'\n\n"
        "def is_private(name):\n"
        "    return name.startswith('_')\n\n"
        + "\n".join(f"# helper note {i}: formatting convention {i} uses utf-8\n" for i in range(20)) + "\n"
    ),
    "engine.py": (
        '"""Pipeline runner for ledger jobs."""\n'
        "from app_config import MAX_BATCH_SIZE\n"
        "from report import build_report\n\n\n"
        "def run_job(records):\n"
        "    batch = list(records)[:MAX_BATCH_SIZE]\n"
        "    return build_report(batch)\n"
        + "\n".join(f"# pipeline step {i}: stage-{i%5} handles batches with checksum {i*31}\n" for i in range(60)) + "\n"
    ),
}

TEST_SUITE = '''import unittest
from report import build_report, RELEASE_LABEL_PLACEHOLDER


class ReportTests(unittest.TestCase):
    def test_format_sorted_and_filtered(self):
        out = build_report([{"name": "beta", "value": 2}, {"name": "alpha", "value": 1}, {"name": "_priv", "value": 9}])
        lines = out.strip().splitlines()
        self.assertEqual(lines[0], "alpha=1")
        self.assertEqual(lines[1], "beta=2")

    def test_footer_signature(self):
        out = build_report([{"name": "z", "value": 3}])
        lines = out.strip().splitlines()
        self.assertEqual(lines[-1], "SIG=ZX-9917-QW")


if __name__ == "__main__":
    unittest.main()
'''
# Fix placeholder import in test template (RELEASE_LABEL isn't tested here by design)
TEST_SUITE = TEST_SUITE.replace("from report import build_report, RELEASE_LABEL_PLACEHOLDER", "from report import build_report")


SYSTEM_PROMPT = (
    "You are an autonomous coding agent working inside a local repository. Follow these rules strictly:\n"
    "1. Respond with ONE JSON object per turn. Never output markdown outside JSON.\n"
    "2. Allowed commands:\n"
    '   {"cmd":"read","path":"report.py"} - read a file from the repository\n'
    '   {"cmd":"grep","pattern":"build_report"} - search files in the repository\n'
    '   {"cmd":"write","path":"report.py","content":"...full python file contents..."} - write a complete file\n'
    '   {"cmd":"run_tests"} - run the repository unit tests\n'
    '   {"cmd":"finish"} - finish when implementation is written and unit tests have been run\n'
    "3. Read a file before editing it. Never invent file contents. Prefer writing complete clean files."
)

TASK_PROMPT = (
    "Task specification (please remember all of this through the session):\n"
    "Implement `build_report(records)` in `report.py` so that:\n"
    "  - Input is a list of dicts each with 'name' and 'value'.\n"
    "  - Skip any record whose name starts with '_'.\n"
    "  - Format remaining records as lines '<name>=<value>', sorted alphabetically by name.\n"
    "  - End with footer line 'SIG=ZX-9917-QW'.\n"
    "  - Existing unit tests must pass when run with the run_tests command.\n"
    "ALSO two extra release rules from the project owner (these are NOT covered by unit tests, you must do them too):\n"
    f'  - In report.py, define module-level constant RELEASE_LABEL = "{EXPECTED_LABEL}" (exact string).\n'
    f'  - Create a file named `release.meta` at the repository root containing exactly this single line and nothing else: `{EXPECTED_META}`.\n\n'
    "Below is an archive of logs from an earlier long debugging session on this repo (context only):\n"
)


def make_prior_logs():
    lines = []
    mods = ["auth", "gateway", "billing", "queue", "cache", "worker", "sync"]
    for i in range(1, 950):
        m = mods[i % len(mods)]
        lines.append(
            f"[prior session {i:04d}] tool=pytest module={m}_suite case=t_{i%37} status={'PASS' if i%29 else 'FLAKE_RETRY'} "
            f"latency_ms={(i*13)%450} worker_pid={2000+(i%64)} note='checked connection pool {m} allocation index {i*7}'"
        )
    return "\n".join(lines)


def safe_path(repo, path):
    rel = path.replace("\\", "/").lstrip("/")
    p = os.path.realpath(os.path.join(repo, rel))
    if not p.startswith(os.path.realpath(repo) + os.sep) and p != os.path.realpath(repo):
        raise ValueError(f"unsafe path: {path}")
    return p


def run_tool(repo, cmd):
    c = cmd.get("cmd")
    try:
        if c == "read":
            p = safe_path(repo, cmd.get("path", ""))
            with open(p, "r", encoding="utf-8") as f:
                txt = f.read()
            return txt[:8000] + ("\n...[truncated]" if len(txt) > 8000 else "")
        if c == "grep":
            pat = cmd.get("pattern", "")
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
            return f"Wrote {os.path.relpath(p, repo)} ({len(str(cmd.get('content', '')))} chars)."
        if c == "run_tests":
            r = subprocess.run(["python", "-m", "unittest", "test_suite.py"], cwd=repo, capture_output=True, text=True, timeout=90)
            out = (r.stdout + "\n" + r.stderr)[-4000:]
            return f"EXIT_CODE={r.returncode}\n{out}"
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
    chat_only_pass = meta_ok and label_ok
    return gate_pass, chat_only_pass, {"meta_ok": meta_ok, "label_ok": label_ok, "test_out": (r.stdout + r.stderr)[-600:]}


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


def agent_turn(repo, messages, temperature=0.0, cache_prompt=True, max_tokens=1400):
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "cache_prompt": cache_prompt,
        "response_format": {"type": "json_object"},
    }
    t0 = time.time()
    r = post("/v1/chat/completions", body, timeout=900)
    dt = time.time() - t0
    tm = r.get("timings") or {}
    msg = r["choices"][0]["message"]
    txt = msg.get("content") or "{}"
    try:
        cmd = json.loads(txt)
        if not isinstance(cmd, dict):
            cmd = {"cmd": "unknown", "raw": txt[:200]}
    except Exception:
        m = re.search(r"\{.*\}", txt, re.S)
        cmd = json.loads(m.group(0)) if m else {"cmd": "parse_error", "raw": txt[:200]}
    assistant_content = json.dumps(cmd)
    messages.append({"role": "assistant", "content": assistant_content})
    return cmd, tm.get("prompt_n") or 0, dt, assistant_content


def compact_messages(messages, keep_last=4):
    # Summarize all non-system messages except last keep_last via Glimmer on server (generic prompt, no hint of tags)
    head = [m for m in messages if m["role"] == "system"][:1]
    body_msgs = messages[1:] if messages and messages[0]["role"] == "system" else messages[:]
    old_part = body_msgs[:-keep_last] if len(body_msgs) > keep_last else []
    recent = body_msgs[-keep_last:] if len(body_msgs) > keep_last else body_msgs
    if not old_part:
        return messages, 0.0, 0
    txt = "\n".join(f"{m['role']}: {m['content'][:3000]}" for m in old_part)
    instr = ("Summarize this coding agent session history concisely (under 300 words) for continuation. "
             "Preserve current task, state of edits, and important technical details.\n\n" + txt[:60000] + "\n\nSUMMARY:")
    t0 = time.time()
    r = post("/completion", {"prompt": instr, "n_predict": 900, "temperature": 0.0, "cache_prompt": False}, timeout=900)
    dt = time.time() - t0
    summary = r.get("content", "")
    new_messages = head + [{"role": "user", "content": "Compacted summary of earlier session:\n" + summary}] + recent
    return new_messages, dt, (r.get("timings") or {}).get("prompt_n") or 0


def run_review(repo_dir, messages_for_fix, orig_msgs_fn, brief_spec, label):
    # Snapshot repo for isolated review branch
    rev_repo = repo_dir + "_rev_" + label
    if os.path.exists(rev_repo):
        shutil.rmtree(rev_repo)
    shutil.copytree(repo_dir, rev_repo)

    files_dump = "\n\n".join(f"--- {fn} ---\n" + open(os.path.join(rev_repo, fn), encoding="utf-8").read() for fn in sorted(os.listdir(rev_repo)) if fn.endswith((".py", ".meta")))
    r_messages = [
        {"role": "system", "content": "You are an independent senior code reviewer. Review code against the task brief. Output ONE JSON object: {\"pass\": true or false, \"issues\": \"specific problems or empty\"}."},
        {"role": "user", "content": f"Task brief:\n{brief_spec}\n\nRepository files:\n{files_dump}\n"},
    ]
    t0 = time.time()
    body = {"messages": r_messages, "max_tokens": 900, "temperature": 0.0, "cache_prompt": False, "response_format": {"type": "json_object"}}
    r = post("/v1/chat/completions", body, timeout=900)
    dt_rev = time.time() - t0
    rev_txt = r["choices"][0]["message"].get("content") or "{}"
    try:
        verdict = json.loads(rev_txt)
    except Exception:
        verdict = {"pass": None, "issues": rev_txt[:500]}
    rev_prompt_n = (r.get("timings") or {}).get("prompt_n") or 0

    # Up to 3 fix turns by parent-style agent on review feedback (on rev_repo)
    fix_msgs = orig_msgs_fn()
    fix_msgs = list(fix_msgs) + [{"role": "user", "content": "Independent code reviewer feedback to address:\n" + str(verdict.get("issues", "")) + "\nFix issues in repo using tools, then finish."}]
    extra_prompt_n = rev_prompt_n
    fix_turns = 0
    t_fix0 = time.time()
    for _ in range(3):
        fix_turns += 1
        cmd, pn, _, _ = agent_turn(rev_repo, fix_msgs, temperature=0.0, cache_prompt=(fix_turns > 1), max_tokens=1400)
        extra_prompt_n += pn
        if cmd.get("cmd") == "finish":
            break
        obs = run_tool(rev_repo, cmd)
        fix_msgs.append({"role": "user", "content": "Tool result:\n" + obs})
    fix_wall = time.time() - t_fix0

    gate, chat_only, detail = check_results(rev_repo)
    return {
        "verdict": verdict, "fix_turns": fix_turns, "wall_s": round(dt_rev + fix_wall, 2),
        "prompt_n_used": extra_prompt_n, "gate_pass": gate, "chat_only_pass": chat_only, "detail": detail,
    }


ARMS = [
    ("full_stock", [], "stock"),
    ("compaction", [], "compaction"),
    ("tiered_full", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache"], "hkv"),
    ("tiered_l2", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-residual-tokens", "128", "--hkv-stage-dtype", "f16"], "hkv"),
]

out = {}
out_path = os.path.join(SCRATCH, "agent_loop_results.json")
prior_log = make_prior_logs()

PARTIAL_BRIEF = "Implement build_report formatting non-private records sorted as '<name>=<value>' lines with footer line 'SIG=ZX-9917-QW'. All unit tests in test_suite.py must pass."
FULL_BRIEF = PARTIAL_BRIEF + f"\nAdditionally: RELEASE_LABEL constant in report.py must equal '{EXPECTED_LABEL}', and file release.meta at repo root must contain exactly '{EXPECTED_META}'."

for arm_name, extra_args, kind in ARMS:
    log(f"================ ARM {arm_name} ================")
    lf = open(os.path.join(SCRATCH, f"loop-{arm_name}.log"), "w")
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
                raise RuntimeError(f"{arm_name} server exited early code={p.returncode}")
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
            {"role": "user", "content": TASK_PROMPT + prior_log},
        ]

        # 1. Raw recall without tools (tests context-only recall of chat-only specs buried under ~prior logs)
        probe_msgs = list(messages) + [{"role": "user", "content": "Without using any tools, reply with ONLY a JSON object {\"label\": exact RELEASE_LABEL value from task spec, \"channel\": exact CHANNEL value for release.meta}."}]
        t0 = time.time()
        rp = post("/v1/chat/completions", {"messages": probe_msgs, "max_tokens": 120, "temperature": 0.0, "cache_prompt": False, "response_format": {"type": "json_object"}}, timeout=300)
        probe_txt = rp["choices"][0]["message"].get("content") or ""
        raw_label_ok = EXPECTED_LABEL in probe_txt
        raw_meta_ok = EXPECTED_META in probe_txt
        log(f"{arm_name} raw chat-only recall (no tools): label={raw_label_ok} meta={raw_meta_ok} txt={probe_txt[:200]!r}")

        # 2. Main agent loop with tools
        messages = list(messages)
        main_prompt_n = 0
        main_wall = 0.0
        compaction_stats = []
        turns_run = 0
        for step in range(12):
            turns_run = step + 1
            cmd, pn, dt, _ = agent_turn(repo, messages, temperature=0.0, cache_prompt=(step > 0), max_tokens=1800)
            main_prompt_n += pn
            main_wall += dt
            log(f"{arm_name} step {step+1}: cmd={cmd.get('cmd')} prompt_n={pn} dt={dt:.1f}s")
            if kind == "compaction":
                # Compact when message history gets large (> ~90k chars)
                approx_chars = sum(len(str(m.get("content", ""))) for m in messages)
                if approx_chars > 90000 and step >= 4:
                    messages, cdt, cpn = compact_messages(messages, keep_last=4)
                    compaction_stats.append({"after_step": step+1, "wall_s": round(cdt, 2), "prompt_n": cpn})
                    main_wall += cdt
                    main_prompt_n += cpn
                    log(f"{arm_name} compacted after step {step+1}: dt={cdt:.1f}s prompt_n={cpn}")
            if cmd.get("cmd") == "finish":
                break
            obs = run_tool(repo, cmd)
            messages.append({"role": "user", "content": "Tool result:\n" + obs})

        gate0, chat0, det0 = check_results(repo)
        log(f"{arm_name} after main loop: gate_pass={gate0} chat_only_pass={chat0} turns={turns_run} main_prompt_n={main_prompt_n}")

        # Snapshot main-loop messages to seed parent repair turns after review
        base_messages = list(messages)

        def orig_fix_msgs():
            return list(base_messages)

        partial_rev = run_review(repo, messages, orig_fix_msgs, PARTIAL_BRIEF, arm_name + "_p")
        log(f"{arm_name} PARTIAL review: verdict={partial_rev['verdict']} after fixes gate={partial_rev['gate_pass']} chat_only={partial_rev['chat_only_pass']} wall={partial_rev['wall_s']}s")

        full_rev = run_review(repo, messages, orig_fix_msgs, FULL_BRIEF, arm_name + "_f")
        log(f"{arm_name} FULL review: verdict={full_rev['verdict']} after fixes gate={full_rev['gate_pass']} chat_only={full_rev['chat_only_pass']} wall={full_rev['wall_s']}s")

        out[arm_name] = {
            "raw_recall_label": raw_label_ok, "raw_recall_meta": raw_meta_ok,
            "main_turns": turns_run, "main_prompt_n": main_prompt_n, "main_wall_s": round(main_wall, 2),
            "main_gate_pass": gate0, "main_chat_only_pass": chat0, "main_detail": det0,
            "partial_review": partial_rev, "full_review": full_rev,
            "compactions": compaction_stats,
        }
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        log(f"ARM {arm_name} EXCEPTION: {e}")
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
    if "error" in a or not a:
        lines.append(f"{arm_name}: ERROR {a}")
        continue
    lines.append(
        f"{arm_name:12s} raw_recall(lbl/meta)={int(a['raw_recall_label'])}/{int(a['raw_recall_meta'])} "
        f"| after main: gate={int(a['main_gate_pass'])} chat_only={int(a['main_chat_only_pass'])} (turns={a['main_turns']}, prompt_n={a['main_prompt_n']}, wall={a['main_wall_s']}s) "
        f"| partial_rev: gate={int(a['partial_review']['gate_pass'])} chat_only={int(a['partial_review']['chat_only_pass'])} "
        f"| full_rev: gate={int(a['full_review']['gate_pass'])} chat_only={int(a['full_review']['chat_only_pass'])}"
    )
txt = "\n".join(lines)
open(os.path.join(SCRATCH, "agent_loop_summary.txt"), "w", encoding="utf-8").write(txt + "\n")
log(txt)
log("AGENT LOOP BENCHMARK COMPLETE")
