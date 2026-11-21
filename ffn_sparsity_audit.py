"""FFN 稀疏度审计：活神经元数 / 参与比 / 维度能量集中度。

回答两个问题：
 1. 0.5B 的 FFN 看起来"少读就够了"，是因为真的稀疏，还是因为大量槽是死的
    （有效宽度 << F）？
 2. relL2 是否被少数巨大通道主导（massive activations）？

指标（每层，逐 token 统计后聚合）：
 - n_eff(contrib) = (Σa²)²/Σa⁴，a_j = RMS_t [g_tj · ||v_j||]   —— 阈值无关的有效神经元数
 - n_eff(gate)    = 同上但 a_j = RMS_t |g_tj|                   —— 去掉值范数影响的对照
 - dead_frac      = a_j < 1e-3·max(a) 的比例
 - gini(contrib)  = 贡献幅度的基尼系数
 - top10_share    = 前 10% 神经元占的贡献能量份额
 - relL2(k)       = 按 mass 排序做 top-k 重建的相对误差（curve 层）
 - dim_energy     = y / m 的逐维能量：top1/3/5 维份额、max/median 比

用法：
  python ffn_sparsity_audit.py --ckpt <run_dir> --label dense152 --tokens 8000 \
      --curve-layers 0,9,17,26,35 --out runs/autopsy/ffn_sparsity_<label>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/home/antionair/pkm_experiment")
CHUNK = 64


def gini(x):
    x = torch.sort(x).values
    n = x.numel()
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = torch.arange(1, n + 1, device=x.device, dtype=x.dtype)
    return float((2 * (idx * x).sum() / (n * x.sum())) - (n + 1) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="run 目录（含 args.json + checkpoint.pt）")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=8000)
    ap.add_argument("--seq", type=int, default=1000)
    ap.add_argument("--curve-layers", default="0,9,17,26,35")
    ap.add_argument("--k-list", default="8,64,256,1024,4096")
    ap.add_argument("--data", default=str(ROOT / "data/scale/eval_in_domain_4m.bin"))
    args = ap.parse_args()

    device = torch.device("cuda")
    sys.path.insert(0, str(ROOT))
    from scale_model import ScaleConfig, ScaleLanguageModel

    run = Path(args.ckpt)
    a = json.loads((run / "args.json").read_text())
    cfg = ScaleConfig(d_model=a["d_model"], layers=a["layers"], heads=a["heads"],
                      ff_mult=a["ff_mult"], max_seq_len=a["seq_len"], n_values=0)
    model = ScaleLanguageModel(cfg)
    model.load_state_dict(torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True))
    model.to_device(device).eval()

    curve_layers = [int(x) for x in args.curve_layers.split(",") if x != ""]
    k_list = [int(x) for x in args.k_list.split(",")]
    n_chunks = args.tokens // args.seq

    nl = len(model.blocks)
    S2c = [torch.zeros(cfg.ff_mult * cfg.d_model, device=device) for _ in range(nl)]  # 贡献能量
    S2g = [torch.zeros(cfg.ff_mult * cfg.d_model, device=device) for _ in range(nl)]  # 门能量
    Ey = [torch.zeros(cfg.d_model, device=device) for _ in range(nl)]
    Em = [torch.zeros(cfg.d_model, device=device) for _ in range(nl)]
    Ymax = [torch.zeros(cfg.d_model, device=device) for _ in range(nl)]
    stored = {i: {"m": [], "y": []} for i in curve_layers}

    def mk_hook(i):
        def hook(mod, inp, out):
            m = inp[0].detach().reshape(-1, inp[0].shape[-1])
            y = out.detach().reshape(-1, out.shape[-1])
            W1 = mod[0].weight
            W2 = mod[2].weight
            b1 = mod[0].bias
            g = F.gelu(m @ W1.T + b1)                      # (t, F)
            vn = W2.norm(dim=0)                            # (F,)
            c = g * vn.unsqueeze(0)                        # 每神经元贡献幅度
            S2c[i] += (c * c).sum(dim=0)
            S2g[i] += (g * g).sum(dim=0)
            Ey[i] += (y * y).sum(dim=0)
            Em[i] += (m * m).sum(dim=0)
            Ymax[i] = torch.maximum(Ymax[i], y.abs().max(dim=0).values)
            if i in stored:
                stored[i]["m"].append(m.float().cpu())
                stored[i]["y"].append(y.float().cpu())
        return hook

    for i, blk in enumerate(model.blocks):
        blk.ff.register_forward_hook(mk_hook(i))

    data = np.memmap(args.data, dtype=np.uint32, mode="r")
    with torch.no_grad():
        for b in range(n_chunks):
            x = torch.from_numpy(data[b * (args.seq + 1):(b + 1) * (args.seq + 1)].astype(np.int64))
            model(x.view(1, -1)[:, :-1].to(device))

    T = n_chunks * args.seq
    report = {"label": args.label, "ckpt": str(run), "tokens": T, "data": args.data,
              "layers": {}, "curves": {}, "dim_energy": {}, "k_list": k_list}

    for i in range(nl):
        ac = (S2c[i] / T).sqrt()
        ag = (S2g[i] / T).sqrt()
        n_eff_c = float((ac ** 2).sum() ** 2 / (ac ** 4).sum().clamp(min=1e-30))
        n_eff_g = float((ag ** 2).sum() ** 2 / (ag ** 4).sum().clamp(min=1e-30))
        order = ac.argsort(descending=True)
        top10 = max(1, len(order) // 10)
        report["layers"][str(i)] = {
            "F": int(ac.numel()),
            "n_eff_contrib": n_eff_c,
            "n_eff_gate": n_eff_g,
            "n_eff_frac": n_eff_c / ac.numel(),
            "dead_frac": float((ac < 1e-3 * ac.max()).float().mean()),
            "gini_contrib": gini(ac),
            "top10_share": float((ac[order[:top10]] ** 2).sum() / (ac ** 2).sum()),
            "rms_max": float(ac.max()),
            "rms_median": float(ac.median()),
        }
        ey = Ey[i]
        ed = ey / ey.sum()
        srt = ed.argsort(descending=True)
        report["dim_energy"][str(i)] = {
            "y_top1_share": float(ed[srt[0]]),
            "y_top3_share": float(ed[srt[:3]].sum()),
            "y_top5_share": float(ed[srt[:5]].sum()),
            "y_max_over_median": float(Ymax[i].max() / (Ymax[i].median() + 1e-12)),
            "m_top1_share": float((Em[i] / Em[i].sum()).max()),
        }

    # ---- relL2(k)：curve 层，按 mass 排序 ----
    for i in curve_layers:
        m = torch.cat(stored[i]["m"]).to(device)
        y = torch.cat(stored[i]["y"]).to(device)
        W1 = model.blocks[i].ff[0].weight.detach()
        b1 = model.blocks[i].ff[0].bias.detach()
        W2 = model.blocks[i].ff[2].weight.detach()
        b2 = model.blocks[i].ff[2].bias.detach()
        g = F.gelu(m @ W1.T + b1)
        vn = W2.norm(dim=0)
        contrib = g.abs() * vn.unsqueeze(0)
        order = contrib.argsort(dim=1, descending=True)
        VrawT = W2.t().contiguous()
        y_norm = y.norm(dim=1)
        cur = {}
        for k in k_list:
            if k >= W1.shape[0]:
                pred = g @ W2.T + b2
            else:
                idx = order[:, :k]
                w = g.gather(1, idx)
                pred = torch.empty_like(y)
                for s in range(0, m.shape[0], CHUNK):
                    ii = idx[s:s + CHUNK]
                    ww = w[s:s + CHUNK]
                    c = ii.shape[0]
                    vsel = VrawT[ii.reshape(-1)].view(c, k, W2.shape[0])
                    pred[s:s + CHUNK] = torch.einsum("ckd,ck->cd", vsel, ww)
                pred = pred + b2
            cur[str(k)] = {"rel_l2": float(((pred - y).norm(dim=1) / y_norm).mean()),
                           "cos": float(F.cosine_similarity(pred, y, dim=-1).mean())}
        report["curves"][str(i)] = cur
        del m, y, g, contrib, VrawT
        torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("label", "tokens")}, ensure_ascii=False))
    for i in range(nl):
        d = report["layers"][str(i)]
        print(f"L{i:02d} n_eff={d['n_eff_contrib']:7.1f} ({d['n_eff_frac']*100:5.1f}%) "
              f"n_eff_gate={d['n_eff_gate']:7.1f} dead={d['dead_frac']*100:5.1f}% "
              f"gini={d['gini_contrib']:.3f} top10={d['top10_share']*100:5.1f}% "
              f"y_top1={report['dim_energy'][str(i)]['y_top1_share']*100:4.1f}%")


if __name__ == "__main__":
    main()
