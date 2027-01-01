import json, math, os, shutil, subprocess, time, urllib.request

ROOT = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MODEL = os.environ.get("HKV_MODEL", "Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf")
SC = os.path.join(ROOT, "scratch")
BASE = "http://127.0.0.1:8095"

cd_json = json.load(open(os.path.join(SC, "corpus_1m_twin_ids.json")))
doc_ids, pos_map = cd_json["doc_ids"][:256000], cd_json["pos_map"]
NEEDLES = [
    ("amber", "FALCON-8041", "What is the vault access code for project amber?"),
    ("cobalt", "Marlowe", "Who is the harbor master of port cobalt?"),
    ("violet", "KESTREL-3917", "What is the vault access code for project violet?"),
    ("harbor", "63.2", "What is the backup frequency for station harbor?"),
]

env = dict(os.environ); env["PATH"] = (os.environ["HKV_CUDA_BIN"] + os.pathsep + env["PATH"]) if os.environ.get("HKV_CUDA_BIN") else env["PATH"]

def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def gpu_mib():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())

configs = [
    ("full_cold_256k_q4stage", 0, "cache"),
    ("l2_8192_256k", 8192, "f16"),
]

results = {}
for name, l2tok, stg in configs:
    cd = os.path.join(SC, f"cold-diag-{name}")
    if os.path.exists(cd): shutil.rmtree(cd)
    os.makedirs(cd)
    lf = open(os.path.join(SC, f"diag-{name}.log"), "w")
    args = [EXE, "-m", MODEL, "-c", "262144", "-ngl", "99", "--load-mode", "none",
            "-b", "1024", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0",
            "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
            "--flash-attn", "on", "--fit", "off", "-np", "1", "-t", "20", "-tb", "20",
            "--host", "127.0.0.1", "--port", "8095", "--no-warmup",
            "--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", stg,
            "--hkv-l2-tokens", str(l2tok), "--hkv-dir", cd]
    if l2tok == 0:
        args += ["--ctx-checkpoints", "0"]  # avoid full-cold checkpoints on non-L2 full state
    p = subprocess.Popen(args, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
    res = {"queries": {}, "gpu_max_mib": 0}
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            if p.poll() is not None: raise RuntimeError(f"exit {p.returncode}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok": break
            except Exception: pass
            time.sleep(0.5)
        # Prefill in 32k chunks with cache_prompt true
        t_start = time.time()
        for end in range(32768, 256001, 32768):
            sub_end = min(end, 256000)
            r = post("/completion", {"prompt": doc_ids[:sub_end], "n_predict": 1, "temperature": 0.0, "cache_prompt": True})
            res["gpu_max_mib"] = max(res["gpu_max_mib"], gpu_mib())
        print(f"{name} prefilled to 256k in {time.time()-t_start:.1f}s, gpu_max={res['gpu_max_mib']} MiB", flush=True)
        hdr = [200022, 140680, 328, 76976, 200023]
        for key, check, q in NEEDLES:
            suf = post("/tokenize", {"content": "\n\nQuestion: " + q + "\nAnswer:", "add_special": False, "parse_special": False})["tokens"] + hdr
            tq = time.time()
            r = post("/completion", {"prompt": doc_ids + suf, "n_predict": 40, "temperature": 0.0, "cache_prompt": True})
            c = r.get("content", "")
            tm = r.get("timings") or {}
            res["queries"][key] = {"hit": check in c, "content": c[:140], "dec_tps": tm.get("predicted_per_second"), "wall_s": round(time.time()-tq, 2), "gpu_mib": gpu_mib()}
            print(f"  {name} {key}: hit={check in c} dec={tm.get('predicted_per_second')} gpu={gpu_mib()} c={c[:80]!r}", flush=True)
    except Exception as e:
        res["error"] = str(e)
        print(f"{name} ERROR: {e}", flush=True)
    finally:
        if p.poll() is None:
            p.terminate()
            try: p.wait(timeout=25)
            except Exception: p.kill(); p.wait(timeout=15)
        lf.close(); time.sleep(5)
        shutil.rmtree(cd, ignore_errors=True)
    results[name] = res
    json.dump(results, open(os.path.join(SC, "diag_amber_256k_results.json"), "w"), indent=2)
print("DIAG COMPLETE")
