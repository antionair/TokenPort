"""手写表投递测试：内容保证正确时，CP 能不能把知识送出去？

三个臂：
  W1  内容正确 + 键从实体嵌入出生（定址接近直通）   —— 测管道
  W2  内容打乱 + 同 W1 的键                          —— 测"是不是内容在起作用"
  W3  内容正确 + 键随机可学、查询可学（定址要学）    —— 测"学会定址"的代价
  W0  无表（--arm W0）                               —— chance 地板

结构：冻结 0.5B 骨干（factbench armA），第 18 层后注入
      h <- h + sigmoid(gate(h)) * Σ_j softmax(scores/τ)_j · value_j
      value_j = E[answer_j]（与 lm_head 共享，加它等于抬该 token 的 logit）
      只训 query / gate（W3 再加 keys），约 1~2M 参数。
数据：合成 实体→答案 配对，序列 e_i a_i e_j a_j ...；骨干冻结 ⇒ 除表外无路可学。

读数：事实级准确率（2000 条）、ablate（乘 0）后准确率、Δlogprob。
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/home/antionair/pkm_experiment")
CKPT = ROOT / "runs/factbench/armA_dense_s1"
N_FACTS = 2000
ENT_BASE = 40000
ANS_BASE = 42000
INJECT_LAYER = 17
TAU = 30.0


class HandTable(nn.Module):
    def __init__(self, d_model, learn_keys):
        super().__init__()
        self.keys = nn.Parameter(torch.zeros(N_FACTS, d_model))
        self.values = nn.Parameter(torch.zeros(N_FACTS, d_model), requires_grad=False)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model)          # 架构里的输出投影
        self.gate = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.0)
        self.learn_keys = learn_keys
        self.use_table = True

    @torch.no_grad()
    def fill(self, E, ent_ids, ans_ids, permute=False, scale=None):
        d = E.shape[1]
        sc = float(scale) if scale else d ** 0.5
        rows = E[ans_ids[torch.randperm(N_FACTS)] if permute else ans_ids]
        self.values.data = F.normalize(rows, dim=1) * sc   # 按残差流尺度归一
        if self.learn_keys:
            nn.init.normal_(self.keys, std=E.shape[1] ** -0.5)
        else:
            self.keys.data = F.normalize(E[ent_ids].clone(), dim=1)
        # query 恒等初始化：q ≈ h
        nn.init.eye_(self.query.weight)
        with torch.no_grad():
            nn.init.eye_(self.out.weight)
            self.out.weight.mul_(0.1)
            nn.init.zeros_(self.out.bias)

    def forward(self, h, ablate=False):
        if not self.use_table:
            return h, None
        q = F.normalize(self.query(h), dim=-1, eps=1e-6)
        k = F.normalize(self.keys, dim=-1, eps=1e-6)
        scores = (q @ k.T) * TAU
        w = scores.softmax(dim=-1)
        v = w @ self.values
        g = torch.sigmoid(self.gate(h))
        return h + (0.0 if ablate else 1.0) * g * self.out(v), w


def make_tokens(bs, seq, device, ent_ids, ans_ids):
    e = torch.randint(0, N_FACTS, (bs, seq // 2), device=device)
    toks = torch.empty(bs, seq, dtype=torch.long, device=device)
    toks[:, 0::2] = ent_ids[e]
    toks[:, 1::2] = ans_ids[e]
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["W0", "W1", "W2", "W3"])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--scale", type=float, default=None)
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

    E = model.tokens.weight.detach()
    ent_ids = torch.arange(ENT_BASE, ENT_BASE + N_FACTS, device=device)
    ans_ids = torch.arange(ANS_BASE, ANS_BASE + N_FACTS, device=device)

    mem = HandTable(cfg.d_model, learn_keys=(args.arm == "W3")).to(device)
    mem.fill(E, ent_ids, ans_ids, permute=(args.arm == "W2"), scale=args.scale)
    mem.use_table = args.arm != "W0"

    params = [mem.query.weight, mem.gate.weight, mem.gate.bias, mem.out.weight, mem.out.bias]
    if args.arm == "W3":
        params.append(mem.keys)
    if args.arm == "W0":
        params = []
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0) if params else None

    def forward(tokens, ablate=False):
        x = model.tokens(tokens) + model.positions(torch.arange(tokens.shape[1], device=device))[None]
        for i, blk in enumerate(model.blocks):
            x = blk(x)
            if i == args.layer:
                x, w = mem(x, ablate=ablate)
        return model.lm_head(model.norm(x))

    def acc_now(bs=8, seq=256):
        toks = make_tokens(bs, seq, device, ent_ids, ans_ids)
        with torch.no_grad():
            lg = forward(toks)
        pos = torch.arange(0, seq - 1, 2, device=device)
        pred = lg[:, pos].argmax(-1)
        return (pred == toks[:, pos + 1]).float().mean().item()

    log = []
    for step in range(1, args.steps + 1):
        toks = make_tokens(args.bs, args.seq, device, ent_ids, ans_ids)
        logits = forward(toks)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), toks[:, 1:].reshape(-1))
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        if step % 50 == 0 or step == 1:
            row = {"step": step, "loss": float(loss), "acc": acc_now(4, 128)}
            log.append(row)
            print(f"step {step:4d} loss {row['loss']:.4f} acc {row['acc']:.4f}", flush=True)

    # ---- 事实级评测 ----
    full = torch.stack([ent_ids, ans_ids], dim=1)
    with torch.no_grad():
        lg = forward(full)
        lg_ab = forward(full, ablate=True)
    top = lg[:, 0].max(-1).values
    ar0 = torch.arange(N_FACTS, device=device)
    gap = (top - lg[ar0, 0, ans_ids]).mean().item()
    pred = lg[:, 0].argmax(-1)
    pred_ab = lg_ab[:, 0].argmax(-1)
    ar = torch.arange(N_FACTS, device=device)
    lp = F.log_softmax(lg[:, 0], -1)
    lp_ab = F.log_softmax(lg_ab[:, 0], -1)
    d = lp[ar, ans_ids] - lp_ab[ar, ans_ids]
    res = {"arm": args.arm, "steps": args.steps, "loss_final": log[-1]["loss"],
           "acc_train": log[-1]["acc"],
           "acc_fact": float((pred == ans_ids).float().mean()),
           "acc_fact_ablate": float((pred_ab == ans_ids).float().mean()),
           "ablate_delta_logprob_mean": float(d.mean()),
           "ablate_delta_logprob_p50": float(d.median()),
           "mean_logit_gap_to_argmax": gap,
           "log": log}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
