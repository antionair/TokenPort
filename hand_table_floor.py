"""X1 地板臂：内容正确 + 按 token id 精确直查 + 不学习，只扫注入幅度。

问题：如果"地址一定对、内容一定对、不需要训练"，CP 能不能把这个知识输出出来？
  能  -> 管道（残差->norm->lm_head）没问题，失败全部归因于寻址或写入；
  不能 -> 连残差注入这么基础的事都送不出去，先修这个。

实现：第 L 层后，在实体 token 位置加 v = scale · E[answer] / ||E[answer]||。
只测事实级准确率（实体位预测下一个 token = 答案）。0 步训练。
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/home/antionair/pkm_experiment")
CKPT = ROOT / "runs/factbench/armA_dense_s1"
N_FACTS = 2000
ENT_BASE = 40000
ANS_BASE = 42000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="17,25,35")
    ap.add_argument("--scales", default="1,8,32,64,128")
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    sys.path.insert(0, str(ROOT))
    from scale_model import ScaleConfig, ScaleLanguageModel

    ck = Path(args.ckpt)
    a = json.loads((ck / "args.json").read_text())
    cfg = ScaleConfig(d_model=a["d_model"], layers=a["layers"], heads=a["heads"],
                      ff_mult=a["ff_mult"], max_seq_len=a["seq_len"], n_values=0)
    model = ScaleLanguageModel(cfg)
    model.load_state_dict(torch.load(ck / "checkpoint.pt", map_location="cpu", weights_only=True))
    model.to_device(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    E = model.tokens.weight.detach()
    ent_ids = torch.arange(ENT_BASE, ENT_BASE + N_FACTS, device=device)
    ans_ids = torch.arange(ANS_BASE, ANS_BASE + N_FACTS, device=device)
    values = F.normalize(E[ans_ids], dim=1)              # (N, d) 单位方向

    toks = torch.stack([ent_ids, ans_ids], dim=1)        # (N, 2)
    row_of = torch.full((cfg.vocab_size,), -1, dtype=torch.long, device=device)
    row_of[ent_ids] = torch.arange(N_FACTS, device=device)
    idx = row_of[toks]                                   # (N,2)
    mask = (idx >= 0).unsqueeze(-1).float()

    @torch.no_grad()
    def run(layer, scale):
        x = model.tokens(toks) + model.positions(torch.arange(2, device=device))[None]
        for i, blk in enumerate(model.blocks):
            x = blk(x)
            if i == layer:
                v = values[idx.clamp(min=0)] * scale * mask
                x = x + v
        logits = model.lm_head(model.norm(x))
        pred = logits[:, 0].argmax(-1)
        acc = (pred == ans_ids).float().mean().item()
        lp = F.log_softmax(logits[:, 0], -1)
        ar = torch.arange(N_FACTS, device=device)
        return acc, float(lp[ar, ans_ids].mean())

    base_logit = None
    out = {"layers": [int(s) for s in args.layers.split(",")], "grid": {}}
    for L in out["layers"]:
        for s in [float(v) for v in args.scales.split(",")]:
            acc, lp = run(L, s)
            out["grid"][f"L{L}_s{s:g}"] = {"acc": acc, "mean_logprob": lp}
            print(f"L{L} scale={s:6g} acc={acc:.4f} logprob={lp:.3f}", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
