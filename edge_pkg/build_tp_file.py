"""把命令知识表导出为 .tp 二进制（llama.cpp 可直接 mmap 读取）。

格式（小端）：
  magic   : 4s   "TP01"
  version : u32  1
  n_rows  : u64  行数
  d_model : u32  维度
  dtype   : u32  0=fp16 1=fp32
  layer   : i32  注入层
  n_index : u64  索引条目数
  --- index: n_index × (u64 key, u32 row_id)  按 key 升序 ---
  --- rows : n_rows × d_model × dtype ---

key = fnv1a64(cmd_name) * 1000003 + position_in_answer
"""
import json, struct
from pathlib import Path
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path("/home/antionair/pkm_experiment")
SRC = ROOT / "data/psdocs/all_commands.json"
OUT = ROOT / "data/commands.tp"
MODEL = "/home/antionair/models/qwen35-08b"
LAYER = 20

def fnv1a64(s):
    h = 0xcbf29ce484222325
    for b in s.encode():
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h

def answer_of(c):
    exs = "\n".join(e["code"].strip() for e in c.get("examples", [])[:2] if e.get("code"))
    return c["syntax"].strip() + "\n" + (f"说明: {c['desc'][:120]}\n" if c.get("desc") else "") + (f"例: {exs}" if exs else "")

def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cpu")
    W = model.get_output_embeddings().weight.float()
    cmds = json.loads(SRC.read_text())
    rows, index = [], []
    for ci, c in enumerate(cmds):
        ans = answer_of(c)
        ids = tok(ans, add_special_tokens=False)["input_ids"]
        base = fnv1a64(c["name"])
        for i, t in enumerate(ids):
            v = W[t]
            n = v.norm()
            if n == 0: continue
            rid = len(rows)
            rows.append((v / n).half())
            index.append((((base * 1000003) + i) & 0xFFFFFFFFFFFFFFFF, rid))
    T = torch.stack(rows).detach().numpy()
    index.sort()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(struct.pack("<4sIQIIiQ", b"TP01", 1, T.shape[0], T.shape[1], 0, LAYER, len(index)))
        for k, rid in index:
            f.write(struct.pack("<QI", k, rid))
        T.astype("<f2").tofile(f)
    print(f"saved {OUT}: rows={T.shape} index={len(index)} size={(OUT.stat().st_size)/1e6:.0f} MB")

if __name__ == "__main__":
    main()
