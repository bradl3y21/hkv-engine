"""Run a generated multi-needle suite against a tiered L2 server (already running on BASE or launched by flag).

By default launches an isolated llama-server on port 8095 with L2 flags and stops it cleanly in finally.
Pass --mode {l2,l2_warm,full} to compare L2 normal vs L2 per-turn warm vs full cold non-L2 (q4_0 stage).
Probes at --probes-at fractions (default 0.5 and 1.0) using greedy temperature 0.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import time
import urllib.request

ROOT = os.environ.get("HKV_ROOT", r"C:\Users\magnu\Documents\Default Project\hkv-engine")
EXE = os.path.join(ROOT, "build", "bin", "llama-server.exe")
MODEL = os.environ.get("HKV_MODEL", r"C:\Users\magnu\models\muse-glimmer-1.5-30b-coffeyroast\Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf")
SCRATCH = os.path.join(ROOT, "scratch")
BASE = "http://127.0.0.1:8095"


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tok(text, parse_special=False):
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": parse_special}, timeout=120)["tokens"]


def gpu_mib():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())


def build_corpus_tokens(suite, pool_ids):
    target = suite["target_tokens"]
    # Assign exact token positions (rounded int), sorted by position
    resolved = sorted(suite["needles"], key=lambda n: n["pos_frac"])
    pos_targets = []
    for n in resolved:
        p = int(round(n["pos_frac"] * target))
        if pos_targets and p < pos_targets[-1] + 60:
            p = pos_targets[-1] + 60
        pos_targets.append(min(p, target - 100))

    out = []
    pos_map = {}
    cur = 0
    for n, p in zip(resolved, pos_targets):
        p = max(cur, p)
        out.extend(pool_ids[cur:p])
        fact_ids = tok("\n" + n["fact"] + "\n")
        pos_map[n["key"]] = len(out)
        out.extend(fact_ids)
        cur = p
    out.extend(pool_ids[cur:target])
    return out[:target], pos_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default=os.path.join(SCRATCH, "multineedle_suite.json"))
    ap.add_argument("--mode", choices=["l2", "l2_maxl", "l2_warm", "l2_warm_maxl", "full", "full_dflash"], default="l2")
    ap.add_argument("--probes-at", default="0.5,1.0")
    ap.add_argument("--ctx", type=int, default=1048576)
    ap.add_argument("--l2-tokens", type=int, default=2048)
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", action="append", default=[], help="Extra single-token server CLI flag to append")
    a = ap.parse_args()

    suite = json.load(open(a.suite, encoding="utf-8"))
    target = suite["target_tokens"]
    pool = json.load(open(os.path.join(SCRATCH, "deep1m_pool_ids.json"), encoding="utf-8"))["ids"]
    pool = pool * ((target + 50000) // len(pool) + 2)

    cd = os.path.join(SCRATCH, f"mn-cold-{a.mode}-{a.tag}")
    if os.path.exists(cd):
        shutil.rmtree(cd)
    os.makedirs(cd)

    is_full = a.mode in ("full", "full_dflash")
    stg = "cache" if is_full else "f16"
    l2t = "0" if is_full else str(a.l2_tokens)
    args = [
        EXE, "-m", MODEL, "-c", str(a.ctx), "-ngl", "99", "--load-mode", "none",
        "-b", "1024", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0",
        "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
        "--flash-attn", "on", "--fit", "off", "-np", "1", "-t", "20", "-tb", "20",
        "--host", "127.0.0.1", "--port", "8095", "--no-warmup",
        "--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", stg,
        "--hkv-l2-tokens", l2t, "--hkv-sink", "4", "--hkv-hot-window", "512", "--hkv-dir", cd,
    ]
    if a.mode in ("l2_warm", "l2_warm_maxl"):
        args += ["--hkv-l2-turn-warm"]
    if a.mode in ("l2_maxl", "l2_warm_maxl"):
        args += ["--hkv-layer-max-agg"]
    if is_full:
        args += ["--ctx-checkpoints", "0"]
    for ex in a.extra:
        args.append(ex)
    if a.mode == "full_dflash":
        MDIR = os.path.dirname(MODEL)
        DRAFT = os.path.join(MDIR, "dflash-Muse-Glimmer-1.5-30B-CoffeyRoast-NVFP4-Lean.gguf")
        MMPROJ = os.path.join(MDIR, "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
        args = [a for a in args]
        # Insert Portside DFlash flags before common positional args (order flexible in llama.cpp)
        args += [
            "--mmproj", MMPROJ, "--no-mmproj-offload", "--image-max-tokens", "4096",
            "--spec-draft-model", DRAFT, "--spec-type", "draft-dflash2",
            "--spec-draft-n-max", "15", "--spec-draft-p-min", "0",
            "--spec-draft-sampling", "probabilistic", "--spec-draft-n-ubatch", "256",
            "-ngld", "99", "-ctkd", "f16", "-ctvd", "f16", "--backend-sampling",
        ]

    env = dict(os.environ)
    env["PATH"] = os.environ.get("HKV_CUDA_BIN", "") + os.pathsep + env["PATH"] if os.environ.get("HKV_CUDA_BIN") else env["PATH"]
    if a.mode == "full_dflash":
        env.update({
            "LLAMA_DFLASH_SWA_BOUND": "1", "LLAMA_DFLASH_SWA_SKIP_PREFILL": "1",
            "LLAMA_DFLASH_DEFER_INJECT": "1", "LLAMA_DFLASH2_PROB_TEMP_SCALE": "0.85",
            "LLAMA_DFLASH2_PROB_TOP_P": "0.95",
        })
    lf = open(os.path.join(SCRATCH, f"mn-srv-{a.mode}-{a.tag}.log"), "w")
    p = subprocess.Popen(args, env=env, cwd=os.path.join(ROOT, "build", "bin"), stdout=lf, stderr=subprocess.STDOUT)
    out = {"mode": a.mode, "args": a.tag, "checks": []}
    try:
        t0 = time.time()
        while time.time() - t0 < 180:
            if p.poll() is not None:
                raise RuntimeError(f"server exited {p.returncode}")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.5)

        doc_ids, pos_map = build_corpus_tokens(suite, pool)
        print(f"[{a.mode}] corpus tokens={len(doc_ids)}, pre-filling...", flush=True)
        t_pre0 = time.time()
        for end in range(32768, target, 32768):
            post("/completion", {"prompt": doc_ids[:end], "n_predict": 1, "temperature": 0.0, "cache_prompt": True})
        post("/completion", {"prompt": doc_ids[:target], "n_predict": 1, "temperature": 0.0, "cache_prompt": True})
        print(f"[{a.mode}] prefilled in {time.time()-t_pre0:.1f}s, gpu={gpu_mib():.0f}MiB", flush=True)

        hdr = [200022, 140680, 328, 76976, 200023]
        probs = [float(x) for x in a.probes_at.split(",")]
        last_by_kind = {}
        for frac in probs:
            ctx_end = int(round(target * frac))
            ns = [n for n in suite["needles"] if pos_map[n["key"]] < ctx_end - 500]
            hits = 0
            decs = []
            details = []
            by_kind = {}
            for n in ns:
                suf = tok("\n\n" + n["q"] + "\nAnswer:") + hdr
                r = post("/completion", {"prompt": doc_ids[:ctx_end] + suf, "n_predict": 40, "temperature": 0.0, "cache_prompt": True})
                c = r.get("content", "")
                tm = r.get("timings") or {}
                hit = n["expect"] in c
                hits += int(hit)
                if tm.get("predicted_per_second"):
                    decs.append(tm["predicted_per_second"])
                kind = n["kind"]
                by_kind.setdefault(kind, [0, 0])
                by_kind[kind][1] += 1
                by_kind[kind][0] += int(hit)
                details.append({"key": n["key"], "kind": kind, "hit": hit, "expect": n["expect"], "content": c[:120]})
            last_by_kind = by_kind
            avg_dec = sum(decs) / max(len(decs), 1)
            print(f"[{a.mode}] ctx={ctx_end}: exact recall {hits}/{len(ns)} ({100.0*hits/max(len(ns),1):.1f}%), avg decode {avg_dec:.1f} t/s, by_kind={ {k: f'{v[0]}/{v[1]}' for k,v in by_kind.items()} }", flush=True)
            out["checks"].append({"ctx_end": ctx_end, "hits": hits, "total": len(ns), "avg_dec_tps": avg_dec, "by_kind": by_kind, "details": details})
            json.dump(out, open(os.path.join(SCRATCH, f"mn_results_{a.mode}{'_' + a.tag if a.tag else ''}.json"), "w"), indent=2)

        print(f"[{a.mode}] FINAL by_kind (last probe): { {k: f'{v[0]}/{v[1]}' for k,v in last_by_kind.items()} }", flush=True)
        out["by_kind"] = last_by_kind
        json.dump(out, open(os.path.join(SCRATCH, f"mn_results_{a.mode}{'_' + a.tag if a.tag else ''}.json"), "w"), indent=2)
        if a.mode == "full_dflash":
            # Measure Portside-like probabilistic sampling throughput on a 256k context prompt (200 tokens)
            body = {"prompt": doc_ids[:target] + suf, "n_predict": 200, "temperature": 0.2, "top_p": 0.95, "cache_prompt": True}
            r = post("/completion", body)
            tm = r.get("timings") or {}
            out["temp02_speed_256k"] = {"dec_tps": tm.get("predicted_per_second"), "prompt_tps": tm.get("prompt_per_second"),
                                        "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                                        "gpu_mib": gpu_mib()}
            print(f"[{a.mode}] non-greedy t0.2 speed at 256k: dec={tm.get('predicted_per_second'):.1f} t/s draft_acc={tm.get('draft_n_accepted')}/{tm.get('draft_n')} gpu={gpu_mib():.0f}MiB", flush=True)
            json.dump(out, open(os.path.join(SCRATCH, f"mn_results_{a.mode}{'_' + a.tag if a.tag else ''}.json"), "w"), indent=2)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=25)
            except Exception:
                p.kill(); p.wait(timeout=15)
        lf.close()
        time.sleep(5)
        shutil.rmtree(cd, ignore_errors=True)
    print(f"[{a.mode}] DONE, server stopped")


if __name__ == "__main__":
    main()
