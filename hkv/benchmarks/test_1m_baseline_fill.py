import ctypes
import json
import os
import random
import shutil
import subprocess
import time
import urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MODEL = os.environ.get("HKV_MODEL", "Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf")
SCRATCH = os.path.join(ROOT, "scratch")
BASE = "http://127.0.0.1:8095"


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


def proc_mem_mb(pid):
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command",
                                       f"$p=Get-Process -Id {pid}; \"$($p.WorkingSet64/1MB)|$($p.PrivateMemorySize64/1MB)\""],
                                      text=True).strip().split("|")
        return float(out[0]), float(out[1])
    except Exception:
        return 0.0, 0.0


def cold_mb(cd):
    if not os.path.isdir(cd):
        return 0.0
    return round(sum(os.path.getsize(os.path.join(cd, f)) for f in os.listdir(cd) if f.endswith(".kv")) / 1048576, 1)


NEEDLES = [
    {"key": "amber", "pos": 12_000, "fact": "Special memo: the vault access code for project amber is FALCON-8041.",
     "q": "Question: What is the vault access code for project amber?", "check": "FALCON-8041"},
    {"key": "cobalt", "pos": 75_000, "fact": "Special memo: the harbor master of port cobalt is Captain Marlowe.",
     "q": "Question: Who is the harbor master of port cobalt?", "check": "Marlowe"},
    {"key": "violet", "pos": 140_000, "fact": "Special memo: the vault access code for project violet is KESTREL-3917.",
     "q": "Question: What is the vault access code for project violet?", "check": "KESTREL-3917"},
    {"key": "harbor", "pos": 260_000, "fact": "Special memo: the backup frequency for station harbor is 63.2 megahertz.",
     "q": "Question: What is the backup frequency for station harbor?", "check": "63.2"},
    {"key": "delta", "pos": 420_000, "fact": "Special memo: the vault access code for project delta is ORCHID-5520.",
     "q": "Question: What is the vault access code for project delta?", "check": "ORCHID-5520"},
    {"key": "reactor", "pos": 610_000, "fact": "Special memo: the emergency override phrase for reactor is BLUEBELL.",
     "q": "Question: What is the emergency override phrase for reactor?", "check": "BLUEBELL"},
    {"key": "cinder", "pos": 800_000, "fact": "Special memo: the vault access code for project cinder is ZENITH-4172.",
     "q": "Question: What is the vault access code for project cinder?", "check": "ZENITH-4172"},
    {"key": "moss", "pos": 965_000, "fact": "Special memo: the passkey for bay moss is KX-4821.",
     "q": "Question: What is the passkey for bay moss?", "check": "KX-4821"},
]

TARGET_FILL = 1_000_000
MILESTONES = [64_000, 128_000, 256_000, 512_000, 768_000, 1_000_000]
CHUNK = 16_384
MIN_FREE_RAM_GB = 5.0

corpus_cache = os.path.join(SCRATCH, "corpus_1m_twin_ids.json")
doc_path_info = None
cold_dir = os.path.join(SCRATCH, "cold-1m-baseline")
if os.path.exists(cold_dir):
    shutil.rmtree(cold_dir)
os.makedirs(cold_dir, exist_ok=True)

env = dict(os.environ)
env["PATH"] = (os.environ["HKV_CUDA_BIN"] + os.pathsep + env["PATH"]) if os.environ.get("HKV_CUDA_BIN") else env["PATH"]
logp = os.path.join(SCRATCH, "1m-baseline.server.log")
lf = open(logp, "w")
args = [
    EXE, "-m", MODEL, "-c", "1048576", "-ngl", "99", "--load-mode", "none",
    "-b", "1024", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0",
    "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
    "--flash-attn", "on", "--fit", "off", "-np", "1", "-t", "20", "-tb", "20",
    "--host", "127.0.0.1", "--port", "8095", "--no-warmup",
    "--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-stage-dtype", "f16",
    "--hkv-sink", "4", "--hkv-hot-window", "512", "--hkv-dir", cold_dir,
]

out = {"selector": "baseline_mean_k", "target_fill": TARGET_FILL, "chunks": [], "probes": {}, "milestones": {}, "healthy": False}
out_path = os.path.join(SCRATCH, "baseline_1m_results.json")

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
    log(f"props n_ctx={out['props_n_ctx']}")

    hdr = tok("<|start|>assistant to=user<|message|>", True)
    if os.path.exists(corpus_cache):
        cd_json = json.load(open(corpus_cache, encoding="utf-8"))
        doc_ids, pos_map = cd_json["doc_ids"], cd_json["pos_map"]
        log(f"Loaded cached 1M corpus ({len(doc_ids)} tokens)")
    else:
        pool = json.load(open(os.path.join(SCRATCH, "deep1m_pool_ids.json"), encoding="utf-8"))["ids"]
        resolved = sorted(NEEDLES, key=lambda f: f["pos"])
        doc_ids, pos_map = [], {}
        cur = 0
        for f in resolved:
            doc_ids.extend(pool[cur:f["pos"]])
            fact_ids = tok("\n" + f["fact"] + "\n", False)
            pos_map[f["key"]] = len(doc_ids)
            doc_ids.extend(fact_ids)
            cur = f["pos"]
        doc_ids.extend(pool[cur:TARGET_FILL + 20000])
        doc_ids = doc_ids[:TARGET_FILL]
        json.dump({"doc_ids": doc_ids, "pos_map": pos_map}, open(corpus_cache, "w"))
    out["pos_map"] = pos_map
    out["checks"] = {n["key"]: n["check"] for n in NEEDLES}
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)

    sched = sorted(set(range(CHUNK, TARGET_FILL, CHUNK)) | set(MILESTONES) | {TARGET_FILL})
    sched = [x for x in sched if x <= TARGET_FILL]

    def run_probes(label, ctx_end):
        eligible = [n for n in NEEDLES if pos_map[n["key"]] < ctx_end - 1000]
        log(f"PROBES [{label}] ctx={ctx_end}: {[n['key'] for n in eligible]}")
        for n in eligible:
            suf = tok("\n\n" + n["q"] + "\nAnswer:", False) + hdr
            body = {"prompt": doc_ids[:ctx_end] + suf, "n_predict": 40, "temperature": 0.0,
                    "n_probs": 20, "cache_prompt": True}
            tq = time.time()
            try:
                r = post("/completion", body, timeout=600)
                qwall = time.time() - tq
                c = r.get("content", "")
                tm = r.get("timings") or {}
                dist = {}
                for t in ((r.get("completion_probabilities") or [{}])[0].get("top_logprobs") or []):
                    import math
                    dist[str(t["id"])] = math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0.0)
                rss, priv = proc_mem_mb(p.pid)
                key = n["key"]
                out["probes"][f"{label}::{key}"] = {
                    "hit": n["check"] in c, "content": c[:240], "wall_s": round(qwall, 2),
                    "dec_tps": tm.get("predicted_per_second"), "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                    "dist": dist, "rss_mb": round(rss, 1), "priv_mb": round(priv, 1), "ram_free_gb": ram_free_gb(),
                }
                hit_now = out["probes"][f"{label}::{key}"]["hit"]
                log(f"  [{label}] {key}: hit={hit_now} "
                    f"dec={tm.get('predicted_per_second')} wall={qwall:.1f}s rss={rss:.0f}MB c={c[:60]!r}")
            except Exception as e:
                out["probes"][f"{label}::{n['key']}"] = {"error": str(e)}
                log(f"  [{label}] {n['key']} ERROR: {e}")
            json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
        out["milestones"][label] = {"ctx": ctx_end, "gpu_mib": gpu_used(), "cold_mb": cold_mb(cold_dir)}
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)

    for ci, end in enumerate(sched):
        if p.poll() is not None:
            raise RuntimeError(f"server died at fill {end}")
        rf = ram_free_gb()
        if rf < MIN_FREE_RAM_GB and end > 65536:
            last_end = out["chunks"][-1]["end"] if out["chunks"] else 0
            log(f"RAM GUARD TRIPPED at {end} (freeRAM={rf}GB) -> stopping fill, probing last filled {last_end}")
            out["guard_stopped_at"] = end
            if last_end:
                run_probes(f"guardstop_{last_end}", last_end)
            break

        tq = time.time()
        r = post("/completion", {"prompt": doc_ids[:end], "n_predict": 1, "temperature": 0.0, "cache_prompt": True}, timeout=900)
        dt = time.time() - tq
        tm = r.get("timings") or {}
        pn = tm.get("prompt_n") or 0
        cn = tm.get("cache_n") or 0
        pms = tm.get("prompt_ms") or 1
        tps = round(pn / (pms / 1000.0), 1)
        rss, priv = proc_mem_mb(p.pid)
        cinfo = {"idx": ci, "end": end, "wall_s": round(dt, 2), "pn": pn, "cn": cn, "prefill_tps": tps,
                 "rss_mb": round(rss, 1), "priv_mb": round(priv, 1), "gpu_mib": gpu_used(),
                 "cold_mb": cold_mb(cold_dir), "ram_free_gb": ram_free_gb()}
        out["chunks"].append(cinfo)
        log(f"fill {end}/{TARGET_FILL} ({100.0*end/TARGET_FILL:.1f}%): wall={dt:.1f}s pn={pn} cn={cn} tps={tps} "
            f"rss={rss:.0f}MB priv={priv:.0f}MB gpu={cinfo['gpu_mib']:.0f}MiB coldMB={cinfo['cold_mb']} freeRAM={cinfo['ram_free_gb']}GB")
        if ci % 2 == 0 or end in MILESTONES:
            json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
        if end in MILESTONES:
            run_probes(f"m{end}", end)

    out["total_wall_s"] = round(time.time() - t_pass0, 1)
    log(f"RUN 1 BASELINE COMPLETE in {out['total_wall_s']}s; last chunk end={out['chunks'][-1]['end'] if out['chunks'] else 0}")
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
