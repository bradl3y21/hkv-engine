import json
import os
import shutil
import subprocess
import time
import urllib.request

ROOT = r"C:\Users\magnu\Documents\Default Project\hkv-engine"
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MODEL = r"C:\Users\magnu\models\muse-glimmer-1.5-30b-coffeyroast\Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf"
SCRATCH = os.path.join(ROOT, "scratch")
BASE = "http://127.0.0.1:8095"

import ctypes
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def ram_free_gb():
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return round(st.ullAvailPhys / (1024 ** 3), 2)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tok(text, parse_special=False):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": parse_special}, timeout=120)["tokens"]


def gpu_used():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())


def cold_mb(cd):
    if not os.path.isdir(cd):
        return 0.0
    return round(sum(os.path.getsize(os.path.join(cd, f)) for f in os.listdir(cd) if f.endswith(".kv")) / 1048576, 1)


NEEDLES = [
    {"key": "amber", "check": "FALCON-8041", "q": "What is the vault access code for project amber?"},
    {"key": "cobalt", "check": "Marlowe", "q": "Who is the harbor master of port cobalt?"},
    {"key": "violet", "check": "KESTREL-3917", "q": "What is the vault access code for project violet?"},
    {"key": "harbor", "check": "63.2", "q": "What is the backup frequency for station harbor?"},
    {"key": "delta", "check": "ORCHID-5520", "q": "What is the vault access code for project delta?"},
    {"key": "reactor", "check": "BLUEBELL", "q": "What is the emergency override phrase for reactor?"},
    {"key": "cinder", "check": "ZENITH-4172", "q": "What is the vault access code for project cinder?"},
    {"key": "moss", "check": "KX-4821", "q": "What is the passkey for bay moss?"},
]

TARGET_FILL = 1_000_000
MILESTONES = [64_000, 128_000, 256_000, 512_000, 768_000, 1_000_000]
CHUNK = 16_384
MIN_FREE_RAM_GB = 5.0

cd_json = json.load(open(os.path.join(SCRATCH, "corpus_1m_twin_ids.json"), encoding="utf-8"))
doc_ids, pos_map = cd_json["doc_ids"], cd_json["pos_map"]

L2_TOK = os.environ.get("HKV_L2_TOKENS", "8192")
SLOW_IV = os.environ.get("HKV_SLOW_INTERVAL", "16")
cold_dir = os.path.join(SCRATCH, f"cold-1m-slowloop-{L2_TOK}-i{SLOW_IV}")
if os.path.exists(cold_dir):
    shutil.rmtree(cold_dir)
os.makedirs(cold_dir, exist_ok=True)

env = dict(os.environ)
env["PATH"] = r"C:\Users\magnu\llama.cpp\cuda\toolkit13\bin\x64;" + env["PATH"]

logp = os.path.join(SCRATCH, f"slowloop-1m-{L2_TOK}-i{SLOW_IV}.server.log")
lf = open(logp, "w")
args = [
    EXE, "-m", MODEL, "-c", "1048576", "-ngl", "99", "--load-mode", "none",
    "-b", "1024", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0",
    "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
    "--flash-attn", "on", "--fit", "off", "-np", "1", "-t", "20", "-tb", "20",
    "--host", "127.0.0.1", "--port", "8095", "--no-warmup",
    "--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "f16",
    "--hkv-l2-tokens", L2_TOK, "--hkv-sink", "4", "--hkv-hot-window", "512",
    "--hkv-l2-turn-warm", "--hkv-layer-max-agg", "--hkv-l2-slow-loop", "--hkv-l2-slow-loop-interval", SLOW_IV, "--hkv-dir", cold_dir,
]

out = {"mode": f"L2_1M_warm_maxl_slow_l2_{L2_TOK}_i{SLOW_IV}", "target_fill": TARGET_FILL, "chunks": [], "probes": {}, "milestones": {}, "healthy": False}
out_path = os.path.join(SCRATCH, f"slowloop_1m_results_l2_{L2_TOK}_i{SLOW_IV}.json")

p = subprocess.Popen(args, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
t_pass0 = time.time()
try:
    t0 = time.time()
    while time.time() - t0 < 180:
        if p.poll() is not None:
            raise RuntimeError(f"server exited during startup code={p.returncode}")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    out["healthy"] = True
                    break
        except Exception:
            pass
        time.sleep(0.5)
    out["load_s"] = round(time.time() - t0, 2)
    log(f"healthy={out['healthy']} load_s={out['load_s']} gpu_after_load={gpu_used()} freeRAM={ram_free_gb()}GB")
    if not out["healthy"]:
        raise RuntimeError("server not healthy")

    with urllib.request.urlopen(BASE + "/props", timeout=20) as r:
        props = json.loads(r.read().decode())
    out["props_n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx")

    hdr = tok("<|start|>assistant to=user<|message|>", True)
    out["pos_map"] = pos_map
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)

    sched = sorted(set(range(CHUNK, TARGET_FILL, CHUNK)) | set(MILESTONES) | {TARGET_FILL})
    sched = [x for x in sched if x <= TARGET_FILL]

    def run_probes(label, ctx_end):
        eligible = [n for n in NEEDLES if pos_map[n["key"]] < ctx_end - 1000]
        log(f"PROBES [{label}] ctx={ctx_end}: {[n['key'] for n in eligible]}")
        for n in eligible:
            key = n["key"]
            suf = tok("\n\nQuestion: " + n["q"] + "\nAnswer:", False) + hdr
            body = {"prompt": doc_ids[:ctx_end] + suf, "n_predict": 40, "temperature": 0.0, "cache_prompt": True}
            tq = time.time()
            try:
                r = post("/completion", body, timeout=600)
                qwall = time.time() - tq
                c = r.get("content", "")
                tm = r.get("timings") or {}
                out["probes"][f"{label}::{key}"] = {
                    "hit": n["check"] in c, "content": c[:200], "wall_s": round(qwall, 2),
                    "dec_tps": tm.get("predicted_per_second"), "prompt_n": tm.get("prompt_n"),
                    "gpu_mib": gpu_used(),
                }
                hit_now = out["probes"][f"{label}::{key}"]["hit"]
                log(f"  [{label}] {key}: hit={hit_now} dec={tm.get('predicted_per_second') and round(tm.get('predicted_per_second'),1)} "
                    f"wall={qwall:.2f}s c={c[:60]!r}")
            except Exception as e:
                out["probes"][f"{label}::{key}"] = {"error": str(e)}
                log(f"  [{label}] {key} ERROR: {e}")
            json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
        m_hits = sum(1 for k in out["probes"] if k.startswith(f"{label}::") and out["probes"][k].get("hit"))
        m_tot = sum(1 for k in out["probes"] if k.startswith(f"{label}::"))
        out["milestones"][label] = {"ctx": ctx_end, "gpu_mib": gpu_used(), "hits": m_hits, "tot": m_tot}
        log(f"  [{label}] SUMMARY: {m_hits}/{m_tot} hits, gpu={gpu_used():.0f}MiB")
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)

    for ci, end in enumerate(sched):
        if p.poll() is not None:
            raise RuntimeError(f"server died at fill {end}")
        rf = ram_free_gb()
        gpu_free = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
        if gpu_free < 1200:
            log(f"GPU VRAM GUARD TRIPPED at {end} (freeVRAM={gpu_free}MiB) -> stopping fill")
            out["guard_stopped_gpu_at"] = end
            break
        if rf < MIN_FREE_RAM_GB and end > 65536:
            last_end = out["chunks"][-1]["end"] if out["chunks"] else 0
            log(f"RAM GUARD TRIPPED at {end} (freeRAM={rf}GB) -> stopping fill")
            out["guard_stopped_at"] = end
            if last_end:
                run_probes(f"guardstop_{last_end}", last_end)
            break

        tq = time.time()
        r = post("/completion", {"prompt": doc_ids[:end], "n_predict": 1, "temperature": 0.0, "cache_prompt": True}, timeout=900)
        dt = time.time() - tq
        tm = r.get("timings") or {}
        pn = tm.get("prompt_n") or 0
        pms = tm.get("prompt_ms") or 1
        tps = round(pn / (pms / 1000.0), 1)
        cinfo = {"idx": ci, "end": end, "wall_s": round(dt, 2), "pn": pn, "cn": tm.get("cache_n"),
                 "prefill_tps": tps, "gpu_mib": gpu_used(), "cold_mb": cold_mb(cold_dir), "ram_free_gb": ram_free_gb()}
        out["chunks"].append(cinfo)
        log(f"fill {end}/{TARGET_FILL}: wall={dt:.1f}s pn={pn} tps={tps} gpu={cinfo['gpu_mib']:.0f}MiB freeRAM={rf}GB")
        if ci % 2 == 0 or end in MILESTONES:
            json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
        if end in MILESTONES:
            run_probes(f"m{end}", end)

    out["total_wall_s"] = round(time.time() - t_pass0, 1)
    log(f"TURN WARM 1M RUN COMPLETE in {out['total_wall_s']}s")
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
except Exception as e:
    log(f"EXCEPTION: {e}")
    out["error"] = str(e)
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
finally:
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill(); p.wait(timeout=20)
    lf.close()
    time.sleep(6)
    out["gpu_after_stop_mib"] = gpu_used()
    out["ram_free_after_stop_gb"] = ram_free_gb()
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    shutil.rmtree(cold_dir, ignore_errors=True)
    log(f"Server stopped: GPU={out['gpu_after_stop_mib']} MiB, freeRAM={out['ram_free_after_stop_gb']} GB")
