import json, os, subprocess, time, urllib.request

root = os.environ.get("HKV_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
exe = os.path.join(root, "build", "bin", "llama-server.exe")
model = os.environ.get("HKV_MODEL", 'Muse-Glimmer-1.5-30B-CoffeyRoast-Blackwell-NVFP4-Espresso.gguf')
env = dict(os.environ)
if os.environ.get("HKV_CUDA_BIN"): env["PATH"] = os.environ["HKV_CUDA_BIN"] + os.pathsep + env["PATH"]
logp = os.path.join(root, "scratch", "prof20k.log")
lf = open(logp, "w")
cold_dir = os.path.join(root, "scratch", "prof-cold")
p = subprocess.Popen([
    exe, "-m", model, "-c", "32768", "-b", "1024", "-ub", "1024",
    "-ctk", "q4_0", "-ctv", "q4_0", "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
    "--flash-attn", "on", "-ngl", "99", "--fit", "off", "--parallel", "1", "--host", "127.0.0.1", "--port", "8095",
    "--hkv-tiered", "--hkv-cold-dtype", "int8", "--hkv-stage-dtype", "cache", "--hkv-dir", cold_dir,
], env=env, stdout=lf, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    while time.time() - t0 < 180:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8095/health", timeout=2) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    break
        except Exception:
            pass
        time.sleep(1)
    doc = "\n".join(f"The warehouse record number {i} contains item {i*3} in shelf {(i%17)+1} of building A with serial {i*97}." for i in range(1, 950))
    def tok_plain(s):
        req = urllib.request.Request("http://127.0.0.1:8095/tokenize", data=json.dumps({"content": s, "add_special": False, "parse_special": False}).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read().decode())["tokens"]
    hdr = [200022] + tok_plain("assistant to=user") + [200023]
    print("hdr ids:", hdr, flush=True)
    for label, q, cp in [("fresh", "Question 1: What is in record 5?\nAnswer:", False),
                         ("reuse1", "Question 2: What is in record 6?\nAnswer:", True),
                         ("reuse2", "Question 3: What is in record 7?\nAnswer:", True)]:
        prompt_text = doc + "\n\n" + q + "\nAnswer:"
        ids = tok_plain(prompt_text) + hdr
        body = {"prompt": ids, "n_predict": 2, "temperature": 0, "cache_prompt": cp, "ignore_eos": True}
        req = urllib.request.Request("http://127.0.0.1:8095/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t1 = time.time()
        r = json.loads(urllib.request.urlopen(req, timeout=600).read().decode())
        print(f"{label}: tokens_in_prompt={len(ids)} wall={time.time()-t1:.2f}s prompt_ms={r.get('timings',{}).get('prompt_ms')} predicted_ms={r.get('timings',{}).get('predicted_ms')} content={r['content']!r}", flush=True)
finally:
    p.terminate()
    try:
        p.wait(timeout=30)
    except Exception:
        p.kill()
    lf.close()

lines = open(logp, encoding="utf-8", errors="replace").read().splitlines()
hk = [l for l in lines if "HKVPROF" in l]
print(f"HKVPROF line count={len(hk)}")
# Print sampled lines across prefill and all follow-up ones
if hk:
    step = max(1, len(hk)//40)
    for l in hk[:30:max(1,30//15)] + hk[30::max(1, (len(hk)-30)//25)]:
        print(l)
