"""为命令知识构造 TP：键 = (cmdlet, 答案内位置)，行 = lm_head 里该 token 的方向。

用法: python build_cmd_table.py --model /home/antionair/models/qwen35-08b --out data/cmd_tp.pt
"""
import argparse, json, re
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path("/home/antionair/pkm_experiment")
SRC = ROOT / "data/psdocs/all_commands.json"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/antionair/models/qwen35-08b")
    ap.add_argument("--out", default=str(ROOT / "data/cmd_tp.pt"))
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map="cpu")
    W = model.get_output_embeddings().weight.float()   # (V, d)
    print("lm_head:", W.shape, flush=True)

    cmds = json.loads(SRC.read_text())
    rows, keys, texts = [], [], []
    for ci, c in enumerate(cmds):
        exs = "\n".join(e["code"].strip() for e in c.get("examples", [])[:2] if e.get("code"))
        ans = (c["syntax"].strip() + "\n"
               + (f"说明: {c['desc'][:120]}\n" if c.get("desc") else "")
               + (f"例: {exs}" if exs else ""))
        ids = tok(ans, add_special_tokens=False)["input_ids"]
        if not ids: continue
        for i, t in enumerate(ids):
            v = W[t]
            n = v.norm()
            if n == 0: continue
            rows.append((v / n).half())
            keys.append((ci, i))
            texts.append((c["name"], t))
    T = torch.stack(rows)
    torch.save({"rows": T, "keys": keys, "n_rows": len(keys),
                "d_model": T.shape[1], "cmds": [c["name"] for c in cmds]}, a.out)
    print(f"saved {a.out}: rows={T.shape}, {T.numel()*2/1e6:.0f} MB", flush=True)

if __name__ == "__main__":
    main()
