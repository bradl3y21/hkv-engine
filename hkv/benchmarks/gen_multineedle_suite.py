"""Generate a seeded, stratified multi-needle recall suite with diverse formats.

Pure Python offline generator: writes a JSON suite describing needles and positions (as fractions
of target context length) without any repeated numeric suffix attractors.
Usage:
  python gen_multineedle_suite.py --n 48 --target 256000 --seed 20270101
"""
import argparse
import json
import random
import string


NOUN_ADJ = ["amber", "cobalt", "violet", "harbor", "delta", "reactor", "cinder", "moss", "kestrel", "onyx",
            "maple", "granite", "sable", "indigo", "tundra", "ember", "quartz", "willow", "zephyr", "falcon",
            "cobalt", "birch", "cedar", "dune", "fjord", "glacier", "heath", "iris", "jade", "larch", "mesa"]


def rand_alnum(rng, n, alphabet=string.ascii_uppercase + string.digits):
    return "".join(rng.choice(alphabet) for _ in range(n))


def make_suite(n, target_tokens, seed):
    rng = random.Random(seed)
    names = rng.sample(sorted(set(NOUN_ADJ + [f"{w}{i}" for i in range(20) for w in ("kite", "otter", "raven", "lynx")])), n)

    used_floats = set()
    used_ports = set()
    strata = [(i * target_tokens) // n for i in range(n)]
    slots = []
    for i in range(n):
        lo = strata[i]
        hi = strata[i + 1] if i + 1 < n else target_tokens - 200
        span = max(hi - lo - 800, 1)
        slots.append(rng.randint(lo + 300, lo + 300 + span))
    rng.shuffle(slots)

    facts = []
    for i in range(n):
        name = names[i]
        kind = i % 6
        if kind == 0:
            code = rand_alnum(rng, 7)
            while code in [f.get("expect") for f in facts]:
                code = rand_alnum(rng, 7)
            fact = f"Security memo: the storage vault token for site {name} is {code}."
            q = f"Question: What is the storage vault token for site {name}?"
            expect = code
            label_kind = "vault_token"
        elif kind == 1:
            first = rng.choice(["Alaric", "Bram", "Cassian", "Darian", "Ewan", "Fintan", "Garrick", "Havel",
                                "Isolde", "Jorunn", "Kieran", "Leif", "Maeve", "Nils", "Orla", "Perrin"])
            last = rng.choice(["Voss", "Halloway", "Thorne", "Kessler", "Brandt", "Lindqvist", "Mercer", "Stahl",
                               "Corvid", "Dunbar", "Halvorsen", "Rook", "Sorenson", "Vale", "Wexler", "Ashby"])
            val = f"{first} {last}"
            fact = f"Harbor registry note: the lighthouse keeper at port {name} is {val}."
            q = f"Question: Who is the lighthouse keeper at port {name}?"
            expect = last
            label_kind = "keeper_name"
        elif kind == 2:
            freq = round(rng.uniform(32.5, 179.9), 1)
            while freq in used_floats:
                freq = round(rng.uniform(32.5, 179.9), 1)
            used_floats.add(freq)
            fact = f"Telemetry memo: the backup relay frequency for station {name} is {freq:.1f} megahertz."
            q = f"Question: What is the backup relay frequency for station {name}?"
            expect = f"{freq:.1f}"
            label_kind = "frequency"
        elif kind == 3:
            syl_a = rng.choice(["bra", "kel", "vor", "thal", "mir", "zen", "dra", "quo"])
            syl_b = rng.choice(["vel", "nix", "dor", "lume", "sik", "ran", "tov"])
            syl_c = rng.choice(["ix", "um", "or", "ek", "al", "os"])
            phrase = (syl_a + syl_b + syl_c).upper()
            fact = f"Protocol note: the emergency override phrase for generator {name} is {phrase}."
            q = f"Question: What is the emergency override phrase for generator {name}?"
            expect = phrase
            label_kind = "override_phrase"
        elif kind == 4:
            port = rng.randint(12000, 64000)
            while port in used_ports:
                port = rng.randint(12000, 64000)
            used_ports.add(port)
            fact = f"Network note: the diagnostic listening port for node {name} is {port}."
            q = f"Question: What is the diagnostic listening port for node {name}?"
            expect = str(port)
            label_kind = "tcp_port"
        else:
            serial = f"{rand_alnum(rng, 3)}-{rand_alnum(rng, 5)}"
            fact = f"Inventory memo: the spare turbine serial for bay {name} is {serial}."
            q = f"Question: What is the spare turbine serial for bay {name}?"
            expect = serial
            label_kind = "serial"

        facts.append({
            "key": f"needle_{i:02d}_{name}_{label_kind}",
            "kind": label_kind,
            "pos_frac": round(slots[i] / target_tokens, 5),
            "pos_approx": slots[i],
            "fact": fact,
            "q": q,
            "expect": expect,
        })

    return {"seed": seed, "target_tokens": target_tokens, "n_needles": n, "needles": facts}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--target", type=int, default=256000)
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--out", default=r"C:\Users\magnu\Documents\Default Project\hkv-engine\scratch\multineedle_suite.json")
    a = ap.parse_args()
    s = make_suite(a.n, a.target, a.seed)
    json.dump(s, open(a.out, "w", encoding="utf-8"), indent=2)
    kinds = {}
    for x in s["needles"]:
        kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    print(f"Wrote {len(s['needles'])} needles (target ~{s['target_tokens']} tokens, seed={s['seed']}) -> {a.out}; kinds={kinds}")
