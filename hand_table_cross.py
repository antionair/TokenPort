"""跨位置搬运探针（零训练）：实体位注入的内容，能沿残差+注意力走多远？

背景：路由纯度分析显示 2000 个实体塌缩到 108 个格子，因为答案位的隐状态里没有实体身份。
那么反过来问：如果我们在**实体位置**用精确的 token id 定址（内容手写正确），
这份内容能不能被带到 1/2/3 个 token 之后的预测位？

距离 d = 注入位到预测位之间的位置数：
  d=1: [The capital of] <e> [ is]            -> 预测位在 " is"
  d=2: [The capital of] <e> [very] [ is]
  d=3: [The capital of] <e> [very][very] [ is]
  d=0: 直接注入预测位（oracle 上限，等价于之前的地板测试）

读数：2000 条事实的下一 token 准确率，对 (d, 注入幅度 α) 网格。
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/home/antionair/pkm_experiment")
CKPT = ROOT / "runs/dense_control/dense152_lr0.0003_seed1"
N_FACTS = 2000
ENT_BASE = 40000
ANS_BASE = 42000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="17")
    ap.add_argument("--scales", default="256,1024,4096")
    ap.add_argument("--dists", default="0,1,2,3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    sys.path.insert(0, str(ROOT))
    from scale_model import ScaleConfig, ScaleLanguageModel
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    prefix = tok("The capital of", add_special_tokens=False)["input_ids"]
    suffix = tok(" is", add_special_tokens=False)["input_ids"]
    filler = tok(" very", add_special_tokens=False)["input_ids"]
    print("prefix", prefix, "suffix", suffix, "filler", filler, flush=True)
    assert len(suffix) == 1 and len(filler) == 1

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
    values = F.normalize(E[ans_ids], dim=1)          # (N, d) 单位方向

    out = {"layers": [int(x) for x in args.layers.split(",")], "rows": []}
    for d in [int(x) for x in args.dists.split(",")]:
        ids = []
        for t in prefix:
            ids.append(t)
        ent_pos = len(ids)
        ids.append(-1)                                # 实体占位
        for _ in range(d - 1):
            ids.append(filler[0])
        ids += suffix
        pred_pos = len(ids) - 1
        toks = torch.tensor(ids, device=device).unsqueeze(0).repeat(N_FACTS, 1)
        toks[:, ent_pos] = ent_ids
        inj_pos = pred_pos if d == 0 else ent_pos

        for L in out["layers"]:
            for s in [float(x) for x in args.scales.split(",")]:
                x = model.tokens(toks) + model.positions(torch.arange(toks.shape[1], device=device))[None]
                with torch.no_grad():
                    for i, blk in enumerate(model.blocks):
                        x = blk(x)
                        if i == L:
                            v = torch.zeros_like(x)
                            v[:, inj_pos] = values * s
                            x = x + v
                    logits = model.lm_head(model.norm(x))[:, pred_pos]
                    acc = (logits.argmax(-1) == ans_ids).float().mean().item()
                    lp = F.log_softmax(logits, -1)
                    mean_lp = lp[torch.arange(N_FACTS, device=device), ans_ids].mean().item()
                out["rows"].append({"layer": L, "d": d, "scale": s, "acc": acc, "mean_logprob": mean_lp})
                print(f"L{L} d={d} scale={s:6g} acc={acc:.4f} lp={mean_lp:.3f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
