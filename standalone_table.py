"""独立表实验：表是唯一的信息通路 + 直接注入（无共享投影）。

用户设想（2026-11-22）：
  「独立训练一张表，不做共享投影，把它当作独立输入单向注入向量；先不管读哪一部分。」
  「大概率问题出在表的管理员在偷懒。」

设计：
 - 冻结 0.5B 骨干，**只训表 + 门控**。
 - 任务：4096 组 (实体 token, 答案 token) 随机配对，配对不出现在任何语料里；
   序列 = e_i a_i e_j a_j ...。答案只能从表里来 —— 管理员没有偷懒的余地。
 - 定址：当前 token id 直查（不学、不塌缩、不共享投影）。
 - 注入：row -> layer_norm -> 按当前残差 RMS 缩放 -> 门控 -> 加进残差。
 - 臂：A 表可训 / B 表冻结（随机）作对照 / C 表可训但注入位换到最后一层（可选）。

读数：4096 组配对的下一 token 准确率（训练前/后），以及表行的 RMS 变化。
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/home/antionair/pkm_experiment")
CKPT = ROOT / "runs/dense_control/dense152_lr0.0003_seed1"
N_PAIRS = 4096
ID_LO, ID_HI = 20000, 50000


class StandaloneTable(nn.Module):
    def __init__(self, d_model, vocab):
        super().__init__()
        self.rows = nn.Parameter(torch.randn(vocab, d_model) * 0.02)
        self.gate = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, h, tok, ablate=False):
        r = self.rows[tok]                              # (B,T,d)
        r = F.layer_norm(r, r.shape[-1:])               # 只留方向
        r = r * h.pow(2).mean(dim=-1, keepdim=True).sqrt()
        out = torch.sigmoid(self.gate(h)) * r
        if ablate:
            out = out * 0
        return h + out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B", "C"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    sys.path.insert(0, str(ROOT))
    from scale_model import ScaleConfig, ScaleLanguageModel

    a = json.loads((CKPT / "args.json").read_text())
    cfg = ScaleConfig(d_model=a["d_model"], layers=a["layers"], heads=a["heads"],
                      ff_mult=a["ff_mult"], max_seq_len=a["seq_len"], n_values=0)
    model = ScaleLanguageModel(cfg)
    model.load_state_dict(torch.load(CKPT / "checkpoint.pt", map_location="cpu", weights_only=True))
    model.to_device(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    g = torch.Generator(device="cpu").manual_seed(20261122)
    ids = torch.randperm(ID_HI - ID_LO, generator=g)[: 2 * N_PAIRS] + ID_LO
    ent_ids = ids[:N_PAIRS].to(device)
    ans_ids = ids[N_PAIRS:].to(device)

    layer = 35 if args.arm == "C" else args.layer
    tab = StandaloneTable(cfg.d_model, cfg.vocab_size).to(device)
    if args.arm == "B":
        for p in tab.parameters():
            p.requires_grad_(False)
    trainable = [p for p in tab.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0) if trainable else None

    def forward(tokens, ablate=False):
        x = model.tokens(tokens) + model.positions(torch.arange(tokens.shape[1], device=device))[None]
        for i, blk in enumerate(model.blocks):
            x = blk(x)
            if i == layer:
                x = tab(x, tokens, ablate=ablate)
        return model.lm_head(model.norm(x))

    @torch.no_grad()
    def eval_pairs(ablate=False):
        toks = torch.stack([ent_ids, ans_ids], dim=1)
        lg = forward(toks, ablate=ablate)
        pred = lg[:, 0].argmax(-1)
        return float((pred == ans_ids).float().mean())

    acc0 = eval_pairs()
    rms0 = float(tab.rows.pow(2).mean().sqrt())
    print(f"[{args.arm}] before: acc={acc0:.4f} rows_rms={rms0:.4f} layer={layer}", flush=True)

    log = []
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N_PAIRS, (args.bs, args.seq // 2), device=device)
        toks = torch.empty(args.bs, args.seq, dtype=torch.long, device=device)
        toks[:, 0::2] = ent_ids[idx]
        toks[:, 1::2] = ans_ids[idx]
        logits = forward(toks)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), toks[:, 1:].reshape(-1))
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        if step % 100 == 0 or step == 1:
            acc = eval_pairs()
            log.append({"step": step, "loss": float(loss), "acc": acc})
            print(f"[{args.arm}] step {step:4d} loss {loss.item():.4f} acc {acc:.4f}", flush=True)

    acc1 = eval_pairs()
    acc_ab = eval_pairs(ablate=True)
    rms1 = float(tab.rows.pow(2).mean().sqrt())
    res = {"arm": args.arm, "layer": layer, "steps": args.steps,
           "acc_before": acc0, "acc_after": acc1, "acc_after_ablate": acc_ab,
           "rows_rms_before": rms0, "rows_rms_after": rms1, "log": log}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
