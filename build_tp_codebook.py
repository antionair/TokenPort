"""码本版 TP 构造：行内容 = codebook[token]（固定随机、与 CP 无关），键 = fnv1a64(fact_id)+pos。

产物：.tp（TP01 格式）+ manifest（sha256、行数、维度、码本种子）
"""
import json, hashlib, struct
from pathlib import Path
import numpy as np

ROOT = Path("/home/antionair/pkm_experiment")
FACTS = ROOT / "data/facts/facts.jsonl"
OUT = ROOT / "data/facts/commands_codebook.tp"
D_CODE = 512
SEED = 42
LAYER = 20

def fnv1a64(s):
    h = 0xCBF29CE484222325
    for b in s.encode():
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h

def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    vocab = len(tok)
    rng = np.random.default_rng(SEED)
    cb = rng.standard_normal((vocab, D_CODE)).astype(np.float32)
    cb /= np.linalg.norm(cb, axis=1, keepdims=True)
    facts = [json.loads(l) for l in FACTS.read_text().splitlines() if l.strip()]
    rows, index = [], []
    for f in facts:
        ids = tok(f["answer"], add_special_tokens=False)["input_ids"]
        if not ids or len(ids) > 800:
            continue
        base = fnv1a64(f["fact_id"])
        for i, t in enumerate(ids):
            index.append((((base * 1000003) + i) & 0xFFFFFFFFFFFFFFFF, len(rows)))
            rows.append(cb[t])
    T = np.stack(rows).astype("<f2")
    index.sort()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as fh:
        fh.write(struct.pack("<4sIQIIiQ", b"TP01", 1, T.shape[0], D_CODE, 0, LAYER, len(index)))
        for k, rid in index:
            fh.write(struct.pack("<QI", k, rid))
        T.tofile(fh)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    man = {"file": OUT.name, "rows": int(T.shape[0]), "d_code": D_CODE, "dtype": "fp16",
           "index": len(index), "seed": SEED, "sha256": sha,
           "size_bytes": OUT.stat().st_size}
    (OUT.parent / "commands_codebook.manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))

if __name__ == "__main__":
    main()
