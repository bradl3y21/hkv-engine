import json
import os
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


def gpu_used_mib():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())


COMMON = [
    EXE, "-m", MODEL, "-c", "1048576", "-b", "512", "-ub", "256",
    "-ctk", "q4_0", "-ctv", "q4_0", "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
    "--flash-attn", "on", "-ngl", "99", "--fit", "off", "--parallel", "1",
    "--load-mode", "none", "--no-warmup", "-t", "20", "-tb", "20",
    "--host", "127.0.0.1", "--port", str(PORT),
]

cases = [
    ("L2_tiered_1m", ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-stage-dtype", "f16", "--hkv-dir", f"{SCRATCH}/cold-load1m"]),
    ("Stock_full_offload_q4_1m", []),
    ("Stock_no_kv_offload_q4_1m", ["--no-kv-offload"]),
]

out = {}
for name, extra in cases:
    idle_mib = gpu_used_mib()
    lf = open(os.path.join(SCRATCH, f"load1m-{name}.log"), "w")
    p = subprocess.Popen(COMMON + extra, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    healthy = False
    exit_code = None
    while time.time() - t0 < 180:
        if p.poll() is not None:
            exit_code = p.returncode
            break
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    healthy = True
                    break
        except Exception:
            pass
        time.sleep(1)

    entry = {"idle_gpu_mib": idle_mib, "healthy": healthy, "load_or_exit_time_s": round(time.time() - t0, 2), "exit_code": exit_code}
    if healthy:
        try:
            with urllib.request.urlopen(BASE + "/props", timeout=30) as r:
                props = json.loads(r.read().decode())
            dgs = props.get("default_generation_settings") or {}
            entry["props_n_ctx"] = dgs.get("n_ctx") or props.get("n_ctx")
            entry["props_total_slots"] = props.get("total_slots")
            entry["gpu_used_after_load_mib"] = gpu_used_mib()
            t_req = time.time()
            body = json.dumps({"messages": [{"role": "user", "content": "In one short sentence, what is the capital of Japan?"}], "max_tokens": 160, "temperature": 0.0}).encode()
            req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read().decode())
            msg = resp["choices"][0]["message"]
            tm = resp.get("timings") or {}
            entry["tiny_prompt_ok"] = True
            entry["tiny_wall_s"] = round(time.time() - t_req, 2)
            entry["tiny_prompt_content"] = (msg.get("content") or "")[:200]
            entry["tiny_prompt_reasoning_tail"] = (msg.get("reasoning_content") or "")[-200:]
            entry["tiny_dec_tps"] = tm.get("predicted_per_second")
            entry["gpu_used_after_prompt_mib"] = gpu_used_mib()
        except Exception as e:
            entry["tiny_prompt_error"] = str(e)
    # Stop own process
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=40)
        except Exception:
            p.kill()
            p.wait(timeout=20)
    lf.close()
    time.sleep(4)

    log_text = open(os.path.join(SCRATCH, f"load1m-{name}.log"), encoding="utf-8", errors="replace").read()
    log_lines = [l for l in log_text.splitlines() if ("n_ctx" in l or "KV" in l or "buffer" in l or "out of memory" in l.lower() or "OOM" in l or "error" in l.lower() or "failed" in l.lower())]
    entry["log_excerpts"] = log_lines[-25:]
    out[name] = entry
    json.dump(out, open(os.path.join(SCRATCH, "load1m_results.json"), "w"), indent=2)
    print(f"=== {name} === healthy={healthy} load_time={entry['load_or_exit_time_s']}s exit={exit_code} n_ctx={entry.get('props_n_ctx')} gpu_after_load={entry.get('gpu_used_after_load_mib')} gpu_after_prompt={entry.get('gpu_used_after_prompt_mib')} tiny_ok={entry.get('tiny_prompt_ok')} dec_tps={entry.get('tiny_dec_tps')}", flush=True)
    print("  content:", entry.get("tiny_prompt_content"), "| reasoning:", entry.get("tiny_prompt_reasoning_tail"), flush=True)
    for l in log_lines[-8:]:
        print("  LOG:", l[:240], flush=True)

# Clean .kv files created by load test
import glob
for f in glob.glob(os.path.join(SCRATCH, "cold-load1m", "*.kv")):
    os.remove(f)

print("POST TEST GPU FREE MiB:", 16303 - gpu_used_mib(), "(total used:", gpu_used_mib(), ")")
