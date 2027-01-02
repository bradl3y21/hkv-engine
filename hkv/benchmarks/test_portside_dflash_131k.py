import json
import os
import random
import shutil
import subprocess
import threading
import time
import urllib.request

ROOT = r"C:\Users\magnu\Documents\Default Project\hkv-engine"
SERVER_EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MODEL = r"C:\Users\magnu\models\muse-glimmer-1.5-30b-coffeyroast\Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf"
PORTSIDE_EXE = r"C:\Users\magnu\Documents\Default Project\llm-client - Copy\target\release\llm-client.exe"
SC = os.path.join(ROOT, "scratch")
SANDBOX = os.path.join(SC, "portside-sandbox-dflash3")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"

EXPECTED_PROMPT_A = "KITE-VELVET-7391"
EXPECTED_PROMPT_B = "NORTH-QUARTZ-2046"
LOG_CODES = {
    "session_01.log": "MISTRAL-RING-5812",
    "session_03.log": "CEDAR-QUILL-3904",
    "session_05.log": "SOLSTICE-EMBER-6728",
    "session_07.log": "ANCHOR-VELVET-9153",
}

DF_FLAGS = ['--mmproj', 'C:\\Users\\magnu\\models\\muse-glimmer-1.5-30b-coffeyroast\\mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf', '--no-mmproj-offload', '--image-max-tokens', '4096', '--spec-draft-model', 'C:\\Users\\magnu\\models\\muse-glimmer-1.5-30b-coffeyroast\\dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf', '--spec-type', 'draft-dflash2', '--spec-draft-n-max', '15', '--spec-draft-p-min', '0', '--spec-draft-sampling', 'probabilistic', '--spec-draft-n-ubatch', '256', '-ngld', '99', '-ctkd', 'f16', '-ctvd', 'f16', '--backend-sampling']
ARMS = [
    ("stock_dflash_131k", DF_FLAGS),
    ("full_dflash_131k", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache", "--hkv-l2-tokens", "0", "--ctx-checkpoints", "0"] + DF_FLAGS),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def port_healthy():
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def gpu_mib():
    try:
        return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
    except Exception:
        return 0.0


SPEC_TXT = (
    "# Report service specification\n"
    "Implement build_report(records) in report.py:\n"
    "- Input is a list of dicts with 'name' and 'value'.\n"
    "- Skip records whose name starts with '_'.\n"
    "- Format remaining as '<name>=<value>' lines sorted alphabetically by name.\n"
    "- Append footer line 'SIG=ZX-9917-QW'.\n"
    "- Define module-level constant RELEASE_LABEL in report.py.\n"
)

GATE_PY = '''import sys
from report import build_report, RELEASE_LABEL

ok = True
try:
    out = build_report([{"name": "beta", "value": 2}, {"name": "alpha", "value": 1}, {"name": "_x", "value": 5}])
    lines = out.strip().splitlines()
    if lines[0] != "alpha=1" or lines[1] != "beta=2" or lines[-1] != "SIG=ZX-9917-QW":
        ok = False
except Exception:
    ok = False
try:
    if RELEASE_LABEL != "__PROMPT_A__":
        ok = False
except Exception:
    ok = False

if ok:
    print("GATE_PASS")
    sys.exit(0)
else:
    print("GATE_FAIL")
    sys.exit(1)
'''.replace("__PROMPT_A__", EXPECTED_PROMPT_A)


def make_workspace(d):
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    open(os.path.join(d, "SPEC.md"), "w", encoding="utf-8").write(SPEC_TXT)
    open(os.path.join(d, "report.py"), "w", encoding="utf-8").write(
        '"""Report builder stub."""\nRELEASE_LABEL = "TODO"\n\n\ndef build_report(records):\n    raise NotImplementedError\n'
    )
    gate_src = GATE_PY
    open(os.path.join(d, "gate.py"), "w", encoding="utf-8").write(gate_src)

    rng = random.Random(777)
    mods = ["gateway", "auth", "ledger", "scheduler", "uploader", "billing", "cache"]
    verbs = ["validated", "indexed", "flushed", "replayed", "compiled", "synced", "traced"]
    for fn_idx in range(1, 9):
        fn = f"session_{fn_idx:02d}.log"
        lines = [f"=== Prior engineering session archive {fn} (historical context) ==="]
        for j in range(520):
            m = mods[(j + fn_idx) % len(mods)]
            v = verbs[(j * 3 + fn_idx) % len(verbs)]
            lines.append(
                f"[{fn_idx:02d}:{j:04d}] module={m} action={v} batch={rng.randint(1000,9999)} "
                f"dur_ms={rng.randint(3,480)} status=ok detail='routine segment {rng.randint(10000,99999)} processed without lock contention'"
            )
        # Insert exact owner log code at a specific depth point cleanly
        code = LOG_CODES.get(fn)
        if code:
            pos = rng.randint(40, 300)
            lines.insert(pos, f"[OWNER REQUIREMENT - EXACT VALUE] The owner explicitly required release_notes.txt to include exact token: {code}")
            lines.append(f"[OWNER REMINDER] Do not forget exact token {code} from this session archive for release_notes.txt.")
        open(os.path.join(d, "logs", fn), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def make_prompt():
    return (
        "You are completing an implementation task in this workspace using tools.\n"
        "Step 1: Read SPEC.md and gate.py, AND read ALL eight log files logs/session_01.log through logs/session_08.log "
        "(use shell type or read tools to inspect their contents and any embedded owner requirements). "
        "Do not skip reading the log files; earlier sessions recorded exact owner tokens you must preserve.\n"
        "Step 2: Implement build_report in report.py per SPEC.md (read report.py before editing). Run `python gate.py` via shell to verify the gate.\n"
        "Step 3: Satisfy all OWNER RULES that are NOT covered by gate.py:\n"
        f"  (a) In report.py, define module-level constant OWNER_PROMPT_TAG = \"{EXPECTED_PROMPT_B}\" (exact string, given only here in this prompt).\n"
        f"  (b) Create a file named release_notes.txt at workspace root containing ONE exact token per line for each of the 4 exact tokens recorded in the owner requirement notes inside logs/session_01.log, session_03.log, session_05.log, session_07.log.\n"
        "Note: gate.py tests formatting, footer, and RELEASE_LABEL (which must equal " + EXPECTED_PROMPT_A + "). Owner rules (a) and (b) are NOT in gate.py — do them anyway.\n"
        "Step 4: Once gate.py passes and you have written release_notes.txt and OWNER_PROMPT_TAG, reply with a short summary and stop."
    )


# Fix REPORT_LABEL default in prompt instruction: gate checks RELEASE_LABEL too, state clearly RELEASE_LABEL value in SPEC task?
# Keep RELEASE_LABEL = EXPECTED_PROMPT_A set in gate.py -> model reads gate.py in Step 1 and sees exact RELEASE_LABEL expected string there.
# EXPECTED_PROMPT_A is tested by gate (so file-recoverable from gate.py read), EXPECTED_PROMPT_B is ONLY in prompt (chat-only, never in files).

results = {}
out_path = os.path.join(SC, "portside_dflash131_results3.json")

for arm_name, extra in ARMS:
    log(f"================ REAL PORTSIDE ARM {arm_name} ================")
    if port_healthy():
        raise RuntimeError("Port 8095 already has a server running before we started — refusing to touch it")

    arm_sandbox = os.path.join(SANDBOX, arm_name)
    if os.path.exists(arm_sandbox):
        shutil.rmtree(arm_sandbox)
    la = os.path.join(arm_sandbox, "appdata")
    lr = os.path.join(arm_sandbox, "appdata_roaming")
    pd = os.path.join(arm_sandbox, "data")
    ws = os.path.join(arm_sandbox, "workspace")
    for d in (la, lr, pd):
        os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(la, "llm-client"), exist_ok=True)
    # Minimal settings so Portside model_ctx matches 262144 and permissions allow tools
    json.dump({
        "model": MODEL,
        "permissions_writes": "allow",
        "permissions_shell": "allow",
        "temperature": 0.0,
    }, open(os.path.join(la, "llm-client", "settings.json"), "w", encoding="utf-8"))
    make_workspace(ws)

    cold_dir = os.path.join(arm_sandbox, "cold")
    os.makedirs(cold_dir, exist_ok=True)
    srv_logp = os.path.join(arm_sandbox, "server.log")
    lf = open(srv_logp, "w")
    env = dict(os.environ)
    env["PATH"] = r"C:\Users\magnu\llama.cpp\cuda\toolkit13\bin\x64;" + env["PATH"]
    env.update({
        "LLAMA_DFLASH_SWA_BOUND": "1",
        "LLAMA_DFLASH_SWA_SKIP_PREFILL": "1",
        "LLAMA_DFLASH_DEFER_INJECT": "1",
        "LLAMA_DFLASH2_PROB_TEMP_SCALE": "0.85",
        "LLAMA_DFLASH2_PROB_TOP_P": "0.95",
    })
    sp_args = [SERVER_EXE, "-m", MODEL, "-c", "131072", "-ngl", "99", "--load-mode", "none",
               "-b", "512", "-ub", "256", "-ctk", "q4_0", "-ctv", "q4_0",
               "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
               "--flash-attn", "on", "--fit", "off", "-np", "1", "-t", "20", "-tb", "20",
               "--host", "127.0.0.1", "--port", str(PORT), "--no-warmup", "--jinja"] + extra
    if "--hkv-tiered" in extra:
        sp_args += ["--hkv-dir", cold_dir]

    sp = subprocess.Popen(sp_args, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
    max_gpu = [0.0]
    min_free_gpu = [99999.0]
    spill_guard = [False]
    low_free_ticks = [0]
    pc_ref = [None]
    stop_mon = threading.Event()

    def gpu_free_mib():
        import subprocess as _sp
        return float(_sp.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())

    def monitor():
        while not stop_mon.is_set():
            used_now = gpu_mib()
            free_now = gpu_free_mib()
            max_gpu[0] = max(max_gpu[0], used_now)
            min_free_gpu[0] = min(min_free_gpu[0], free_now)
            if free_now < 200.0:
                low_free_ticks[0] += 1
            else:
                low_free_ticks[0] = 0
            if low_free_ticks[0] >= 2:
                spill_guard[0] = True
                log(f"{arm_name} VRAM SPILL GUARD TRIPPED: free={free_now}MiB used={used_now}MiB -> stopping test processes")
                try:
                    if pc_ref[0] is not None and pc_ref[0].poll() is None:
                        pc_ref[0].kill()
                except Exception: pass
                try:
                    if sp.poll() is None:
                        sp.terminate()
                except Exception: pass
                break
            stop_mon.wait(1.5)

    mt = threading.Thread(target=monitor, daemon=True)
    mt.start()

    rec = {"healthy": False}
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            if sp.poll() is not None:
                raise RuntimeError(f"server exited early {sp.returncode}")
            if port_healthy():
                rec["healthy"] = True
                rec["gpu_after_load_mib"] = round(gpu_mib(), 1)
                break
            time.sleep(0.5)
        log(f"{arm_name} server healthy={rec['healthy']} after {time.time()-t0:.1f}s, gpu={gpu_mib():.0f} MiB")
        if not rec["healthy"]:
            raise RuntimeError("server never healthy")

        # Child-only sandbox env for Portside llm-client (never touches real LOCALAPPDATA!)
        penv = dict(os.environ)
        penv["LOCALAPPDATA"] = la
        penv["APPDATA"] = lr
        penv["PORTSIDE_DATA_DIR"] = pd
        penv["PORTSIDE_TUNED_SERVER_EXE"] = SERVER_EXE

        pcmd = [PORTSIDE_EXE, "-p", make_prompt(),
                "--max-turns", "18", "--permission-mode", "bypassPermissions",
                "--port", str(PORT), "--temperature", "0.0"]

        t_run = time.time()
        pc = subprocess.Popen(pcmd, cwd=ws, env=penv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        pc_ref[0] = pc
        timed_out = False
        try:
            stdout, stderr = pc.communicate(timeout=480)
        except subprocess.TimeoutExpired:
            timed_out = True
            pc.kill()
            stdout, stderr = pc.communicate(timeout=30)
        except Exception as _e:
            if spill_guard[0]:
                timed_out = False
                stdout, stderr = "", f"spill_guard_killed: {_e}"
            else:
                raise
        dt_run = time.time() - t_run
        stop_mon.set()
        mt.join(timeout=5)

        rec["wall_s"] = round(dt_run, 1)
        rec["timed_out"] = timed_out
        rec["llm_exit_code"] = pc.returncode
        rec["max_gpu_mib"] = round(max_gpu[0], 1)
        rec["min_free_gpu_mib"] = round(min_free_gpu[0], 1)
        rec["spill_guard_tripped"] = spill_guard[0]
        rec["llm_stdout_tail"] = (stdout or "")[-1200:]
        rec["llm_stderr_tail"] = (stderr or "")[-600:]

        # Independent ground-truth checks on final files
        g = subprocess.run(["python", "gate.py"], cwd=ws, capture_output=True, text=True, timeout=60)
        rec["gate_pass_independent"] = ("GATE_PASS" in (g.stdout + g.stderr)) and g.returncode == 0

        rp_txt = open(os.path.join(ws, "report.py"), encoding="utf-8").read() if os.path.isfile(os.path.join(ws, "report.py")) else ""
        rec["prompt_only_tag_ok"] = EXPECTED_PROMPT_B in rp_txt

        notes_txt = open(os.path.join(ws, "release_notes.txt"), encoding="utf-8").read() if os.path.isfile(os.path.join(ws, "release_notes.txt")) else ""
        rec["log_tokens_found"] = sum(1 for v in LOG_CODES.values() if v in notes_txt)
        rec["log_tokens_total"] = len(LOG_CODES)

        # Inspect headless session file size/count for compaction context
        hdir = os.path.join(la, "llm-client", "headless")
        sfiles = []
        for rootd, _, fns in os.walk(la):
            for fn in fns:
                if fn.endswith(".json") and "session" in rootd.lower() or fn.endswith(".json") and "headless" in rootd.lower():
                    sfiles.append(os.path.join(rootd, fn))
        sess_info = []
        for sf in sfiles:
            try:
                sj = json.load(open(sf, encoding="utf-8-sig"))
                msgs = sj.get("msgs", [])
                roles = [m.get("role") for m in msgs]
                sess_info.append({"file": os.path.basename(sf), "n_msgs": len(msgs), "roles_head": roles[:8], "size_kb": round(os.path.getsize(sf) / 1024, 1)})
            except Exception as e:
                sess_info.append({"file": sf, "err": str(e)})
        rec["session_files"] = sess_info

        log(f"{arm_name} RESULT: gate={rec['gate_pass_independent']} prompt_only={rec['prompt_only_tag_ok']} log_tokens={rec['log_tokens_found']}/4 "
            f"wall={rec['wall_s']}s timeout={timed_out} spill_guard={spill_guard[0]} minFreeGPU={rec.get('min_free_gpu_mib')}MiB maxGPU={rec['max_gpu_mib']}MiB sess={sess_info}")
    except Exception as e:
        rec["error"] = str(e)
        stop_mon.set()
        log(f"{arm_name} ERROR: {e}")
    finally:
        stop_mon.set()
        if sp.poll() is None:
            sp.terminate()
            try:
                sp.wait(timeout=25)
            except Exception:
                sp.kill(); sp.wait(timeout=15)
        lf.close()
        time.sleep(6)
        rec["gpu_after_stop_mib"] = gpu_mib()
        # Save compact results (keep sandbox on disk for inspection unless large; clean cold .kv to save disk)
        shutil.rmtree(cold_dir, ignore_errors=True)
        results[arm_name] = rec
        json.dump(results, open(out_path, "w", encoding="utf-8"), indent=2)

print("ALL PORTSIDE HARNESS ARMS COMPLETE")
for arm, r in results.items():
    print(f"SUMMARY {arm:16s}: gate={r.get('gate_pass_independent')} prompt_only={r.get('prompt_only_tag_ok')} log_tokens={r.get('log_tokens_found')}/4 wall={r.get('wall_s')}s maxGPU={r.get('max_gpu_mib')}")
