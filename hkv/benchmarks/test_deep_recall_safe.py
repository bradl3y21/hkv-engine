import ctypes
import json
import math
import os
import random
import shutil
import subprocess
import time
import urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MDIR = os.environ.get("HKV_MODEL_DIR", ".")
MODEL = os.path.join(MDIR, "Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf")
DRAFT = os.path.join(MDIR, "dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf")
SCRATCH = os.path.join(ROOT, "scratch")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"

base_env = dict(os.environ)
if os.environ.get("HKV_CUDA_BIN"): base_env["PATH"] = os.environ["HKV_CUDA_BIN"] + os.pathsep + base_env["PATH"]
TUNED_ENV = {
    "LLAMA_DFLASH_SWA_BOUND": "1",
    "LLAMA_DFLASH_SWA_SKIP_PREFILL": "1",
    "LLAMA_DFLASH_DEFER_INJECT": "1",
    "LLAMA_DFLASH2_PROB_TEMP_SCALE": "0.85",
    "LLAMA_DFLASH2_PROB_TOP_P": "0.95",
}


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


ADJ = ["quiet", "northern", "amber", "rusted", "steady", "coastal", "modular", "granite", "silver", "seasonal",
       "distant", "partial", "clinical", "modest", "frequent", "lunar", "southern", "dry", "bright", "narrow"]
NOUN = ["warehouse", "ledger", "manifest", "shipment", "invoice", "terminal", "depot", "harvest", "container",
        "pallet", "register", "archive", "cargo", "freight", "station", "parcel", "route", "inventory", "consignment"]
VERB = ["arrived at", "departed from", "transferred to", "stored near", "logged inside", "forwarded toward", "inspected at"]

# 6 distinct needles planted at fixed positions spanning shallow to very deep cold storage
NEEDLES = [
    {"key": "amber", "pos": 10_000, "fact": "Special memo: the vault access code for project amber is FALCON-8041.",
     "q": "Question: What is the vault access code for project amber?", "check": "FALCON-8041"},
    {"key": "cobalt", "pos": 45_000, "fact": "Special memo: the harbor master of port cobalt is Captain Marlowe.",
     "q": "Question: Who is the harbor master of port cobalt?", "check": "Marlowe"},
    {"key": "violet", "pos": 105_000, "fact": "Special memo: the vault access code for project violet is KESTREL-3917.",
     "q": "Question: What is the vault access code for project violet?", "check": "KESTREL-3917"},
    {"key": "harbor", "pos": 170_000, "fact": "Special memo: the backup frequency for station harbor is 63.2 megahertz.",
     "q": "Question: What is the backup frequency for station harbor?", "check": "63.2"},
    {"key": "delta", "pos": 235_000, "fact": "Special memo: the vault access code for project delta is ORCHID-5520.",
     "q": "Question: What is the vault access code for project delta?", "check": "ORCHID-5520"},
    {"key": "cinder", "pos": 330_000, "fact": "Special memo: the emergency override phrase for reactor cinder is BLUEBELL.",
     "q": "Question: What is the emergency override phrase for reactor cinder?", "check": "BLUEBELL"},
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tok(text, parse_special=False):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": parse_special}, timeout=120)["tokens"]


def gpu_used():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())


def cold_stats(cold_dir):
    if not os.path.isdir(cold_dir):
        return {"n_files": 0, "total_bytes": 0}
    sizes = [os.path.getsize(os.path.join(cold_dir, f)) for f in os.listdir(cold_dir) if f.endswith(".kv")]
    return {"n_files": len(sizes), "total_bytes": sum(sizes)}


COMMON = [
    EXE, "-m", MODEL, "-c", "524288",
    "-ngl", "99", "--load-mode", "none",
    "-b", "1024", "-ub", "512",
    "-ctk", "q4_0", "-ctv", "q4_0",
    "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
    "--flash-attn", "on", "--fit", "off",
    "-np", "1", "-t", "20", "-tb", "20",
    "--host", "127.0.0.1", "--port", str(PORT), "--no-warmup",
]

DFLASH_ARGS = [
    "--spec-draft-model", DRAFT,
    "--spec-type", "draft-dflash2",
    "--spec-draft-n-max", "15",
    "--spec-draft-p-min", "0",
    "--spec-draft-sampling", "probabilistic",
    "--spec-draft-n-ubatch", "256",
    "-ngld", "99", "-ctkd", "f16", "-ctvd", "f16",
    "--backend-sampling",
]

PASSES = [
    {"name": "L2_deep_nospec", "dflash": False, "target_fill": 380_000,
     "milestones": [64_000, 128_000, 192_000, 256_000, 320_000, 380_000]},
    {"name": "L2_256k_dflash", "dflash": True, "target_fill": 256_000,
     "milestones": [64_000, 256_000]},
]

CHUNK = 16_384
MIN_FREE_RAM_GB = 6.0
results = {}
out_path = os.path.join(SCRATCH, "deep_recall_safe_results.json")

for spec in PASSES:
    name = spec["name"]
    cold_dir = os.path.join(SCRATCH, f"cold-{name}")
    if os.path.exists(cold_dir):
        shutil.rmtree(cold_dir)
    os.makedirs(cold_dir, exist_ok=True)

    extra = ["--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-l2-tokens", "2048", "--hkv-stage-dtype", "f16",
             "--hkv-sink", "4", "--hkv-hot-window", "512", "--hkv-dir", cold_dir]
    if spec["dflash"]:
        args = COMMON + ["--jinja"] + DFLASH_ARGS + extra
        env = dict(base_env); env.update(TUNED_ENV)
    else:
        args = COMMON + extra
        env = dict(base_env)

    logp = os.path.join(SCRATCH, f"deep-safe-{name}.server.log")
    lf = open(logp, "w")
    idle_gpu = gpu_used()
    log(f"================ PASS {name} (idle GPU {idle_gpu} MiB, free RAM {ram_free_gb()} GB) ================")
    p = subprocess.Popen(args, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
    pass_res = {"healthy": False, "target_fill": spec["target_fill"], "chunks": [], "milestones": {}, "probes_done": {}}
    t_pass0 = time.time()
    try:
        t0 = time.time()
        while time.time() - t0 < 180:
            if p.poll() is not None:
                raise RuntimeError(f"{name} exited during startup code={p.returncode}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        pass_res["healthy"] = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        pass_res["load_s"] = round(time.time() - t0, 2)
        pass_res["idle_gpu_mib"] = idle_gpu
        pass_res["gpu_after_load_mib"] = gpu_used()
        log(f"{name} healthy={pass_res['healthy']} load_s={pass_res['load_s']} gpu_load={pass_res['gpu_after_load_mib']} MiB")
        if not pass_res["healthy"]:
            raise RuntimeError("Server failed health check")

        with urllib.request.urlopen(BASE + "/props", timeout=20) as r:
            props = json.loads(r.read().decode())
        dgs = props.get("default_generation_settings") or {}
        pass_res["props_n_ctx"] = dgs.get("n_ctx") or props.get("n_ctx")

        hdr = tok("<|start|>assistant to=user<|message|>", True)
        target = spec["target_fill"]
        pool = json.load(open(os.path.join(SCRATCH, "deep1m_pool_ids.json"), encoding="utf-8"))["ids"]
        resolved = sorted(NEEDLES, key=lambda f: f["pos"])
        doc_ids, pos_map = [], {}
        cur = 0
        for f in resolved:
            pos_map[f["key"]] = len(doc_ids) + (f["pos"] - cur)
            out_extend = pool[cur:f["pos"]]
            doc_ids.extend(out_extend)
            fact_ids = tok("\n" + f["fact"] + "\n", False)
            doc_ids.extend(fact_ids)
            cur = f["pos"]
        doc_ids.extend(pool[cur:target])
        doc_ids = doc_ids[:target]
        pass_res["needle_positions"] = pos_map
        pass_res["needle_checks"] = {n["key"]: n["check"] for n in NEEDLES}

        sched_set = set(range(CHUNK, target, CHUNK)) | set(spec["milestones"]) | {target}
        schedule = sorted(x for x in sched_set if x <= target)
        milestones_hit = []
        guard_stopped = False

        def run_probes(milestone_label, max_pos):
            eligible = [n for n in NEEDLES if pos_map[n["key"]] < max_pos - 500]
            log(f"{name} PROBES [{milestone_label}] (ctx up to {max_pos}): {[n['key'] for n in eligible]}")
            for n in eligible:
                suf = tok("\n\n" + n["q"] + "\nAnswer:", False) + hdr
                qbody = {"prompt": doc_ids[:max_pos] + suf, "n_predict": 40, "temperature": 0.0,
                         "n_probs": 30, "cache_prompt": True}
                tq = time.time()
                try:
                    qr = post("/completion", qbody, timeout=600)
                    qwall = time.time() - tq
                    content = qr.get("content", "")
                    qtm = qr.get("timings") or {}
                    rec = {
                        "content": content[:240], "hit": n["check"] in content,
                        "wall_s": round(qwall, 2), "prompt_n": qtm.get("prompt_n"), "cache_n": qtm.get("cache_n"),
                        "dec_tps": qtm.get("predicted_per_second"), "predicted_n": qtm.get("predicted_n"),
                        "cold_mb": round(cold_stats(cold_dir)["total_bytes"] / 1048576, 1),
                        "gpu_mib": gpu_used(), "ram_free_gb": ram_free_gb(),
                    }
                    mkey = f"{milestone_label}::{n['key']}"
                    pass_res["probes_done"][mkey] = rec
                    log(f"  [{milestone_label}] {n['key']} (pos~{pos_map[n['key']]}): hit={rec['hit']} dec_tps={rec['dec_tps']:.1f} "
                        f"prompt_n={rec['prompt_n']} wall={rec['wall_s']}s content={rec['content'][:70]!r}")
                except Exception as e:
                    pass_res["probes_done"][f"{milestone_label}::{n['key']}"] = {"error": str(e)}
                    log(f"  [{milestone_label}] {n['key']} ERROR: {e}")
                pass_res["milestones"][milestone_label] = {"context_len": max_pos, "cold": cold_stats(cold_dir), "gpu_mib": gpu_used()}
                json.dump(results | {name: pass_res}, open(out_path, "w", encoding="utf-8"), indent=2)

        for ci, end in enumerate(schedule):
            if p.poll() is not None:
                raise RuntimeError(f"{name} server died at chunk {ci}")
            rf = ram_free_gb()
            if rf < MIN_FREE_RAM_GB and end > 32_768:
                log(f"{name} RAM GUARD TRIPPED at planned {end} (free RAM {rf} GB < {MIN_FREE_RAM_GB} GB) — stopping fill, probing current context.")
                guard_stopped = True
                pass_res["guard_stopped"] = True
                pass_res["guard_free_ram_gb"] = rf
                # Probe up to last completed milestone boundary or last fed end
                last_end = pass_res["chunks"][-1]["target_end"] if pass_res["chunks"] else 32_768
                run_probes(f"guardstop_{last_end}", last_end)
                break

            tq = time.time()
            r = post("/completion", {"prompt": doc_ids[:end], "n_predict": 1, "temperature": 0.0, "cache_prompt": True}, timeout=600)
            dt = time.time() - tq
            tm = r.get("timings") or {}
            pn = tm.get("prompt_n") or 0
            cn = tm.get("cache_n") or 0
            cinfo = {"idx": ci, "target_end": end, "wall_s": round(dt, 2), "prompt_n": pn, "cache_n": cn,
                     "prefill_tps": round(pn / max(tm.get("prompt_ms", 1) / 1000.0, 0.001), 1),
                     "gpu_mib": gpu_used(), "ram_free_gb": ram_free_gb(), "cold": cold_stats(cold_dir)}
            pass_res["chunks"].append(cinfo)
            recent = [c for c in pass_res["chunks"][-6:] if c["prompt_n"] > 2000]
            if recent:
                avg_tps = sum(c["prompt_n"] for c in recent) / max(sum(c["wall_s"] for c in recent), 0.01)
            else:
                avg_tps = 1200
            eta_min = (target - end) / max(avg_tps, 1.0) / 60
            log(f"{name} fill {end}/{target} ({100.0*end/target:.1f}%): wall={dt:.1f}s pn={pn} cn={cn} "
                f"chunk_tps={cinfo['prefill_tps']} avg_tps~{avg_tps:.0f} gpu={cinfo['gpu_mib']:.0f}MiB freeRAM={cinfo['ram_free_gb']}GB "
                f"coldMB={cinfo['cold']['total_bytes']//1048576} ETA_fill={eta_min:.1f}min")
            json.dump(results | {name: pass_res}, open(out_path, "w", encoding="utf-8"), indent=2)

            if end in spec["milestones"]:
                milestones_hit.append(end)
                run_probes(f"m{end}", end)

        pass_res["total_pass_wall_s"] = round(time.time() - t_pass0, 1)
        pass_res["last_filled_len"] = pass_res["chunks"][-1]["target_end"] if pass_res["chunks"] else 0
        log(f"{name} PASS DONE in {pass_res['total_pass_wall_s']}s, last_filled_len={pass_res['last_filled_len']}, guard_stopped={pass_res.get('guard_stopped', False)}")
        json.dump(results | {name: pass_res}, open(out_path, "w", encoding="utf-8"), indent=2)
    except Exception as e:
        log(f"{name} EXCEPTION: {e}")
        pass_res["error"] = str(e)
        json.dump(results | {name: pass_res}, open(out_path, "w", encoding="utf-8"), indent=2)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except Exception:
                p.kill(); p.wait(timeout=20)
        lf.close()
        time.sleep(6)
        pass_res["gpu_after_stop_mib"] = gpu_used()
        results[name] = pass_res
        json.dump(results, open(out_path, "w", encoding="utf-8"), indent=2)
        shutil.rmtree(cold_dir, ignore_errors=True)
        log(f"{name} stopped cleanly. GPU after stop = {pass_res['gpu_after_stop_mib']} MiB, free RAM = {ram_free_gb()} GB")

log("DEEP RECALL TEST (SAFE-GUARDED) COMPLETE")
