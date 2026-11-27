"""为我们的 64M CP 构造窗口键表：每个答案位置的窗口 → 该位置答案 token 的方向。"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/home/antionair/pkm_experiment")
MULT = 1000003
EOS = 50256

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs/cmd_cp/base"))
    ap.add_argument("--data", default=str(ROOT / "data/cmd_kb"))
    ap.add_argument("--buckets", type=int, default=1 << 20)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "data/cmd_kb/table_cp.pt"))
    a = ap.parse_args()
    sd = torch.load(Path(a.run) / "checkpoint.pt", map_location="cpu", weights_only=True)
    E = sd["tokens.weight"].float()
    d = E.shape[1]
    L = json.loads((Path(a.data) / "ledger.json").read_text())
    offs = L["implant_offsets"]; apos = L["implant_answer_pos"]; alen = L["implant_answer_len"]
    data = np.asarray(np.memmap(Path(a.data) / "train_152m.bin", dtype=np.uint32, mode="r"))
    eos_pos = np.where(data == EOS)[0]
    rows = np.zeros((a.buckets, d), dtype=np.float32)
    filled = np.zeros(a.buckets, dtype=np.int32)
    for o, p, n in zip(offs, apos, alen):
        for i in range(int(n)):
            pos = int(p) + i - 1
            if pos < 1: continue
            k = int(np.searchsorted(eos_pos, pos, side="right")) - 1
            last = int(eos_pos[k]) if k >= 0 else -1
            h = 0
            for j in range(a.k):
                q = pos - j
                v = int(data[q]) if (q >= 0 and j <= (pos - last)) else EOS
                h = (h * MULT + v) % a.buckets
            tok = int(data[int(p) + i])
            v = E[tok].numpy()
            nv = np.linalg.norm(v)
            if nv == 0: continue
            rows[h] += v / nv
            filled[h] += 1
    nz = filled > 0
    rows[nz] /= filled[nz][:, None]
    norms = np.linalg.norm(rows, axis=1, keepdims=True); norms[norms == 0] = 1
    rows = rows / norms
    torch.save({"values": torch.from_numpy(rows), "d_model": d, "buckets": a.buckets,
                "k": a.k, "filled": int(nz.sum())}, a.out)
    print(f"saved {a.out}: filled={int(nz.sum())}/{a.buckets} ({nz.mean()*100:.1f}%)")

if __name__ == "__main__":
    main()
