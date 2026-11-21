"""字库路由纯度分析：同一实体是否稳定命中同一批格子？不同实体是否共享格子？

只读 checkpoint。对每条事实用 4 种问法过一遍模型，抓第 18 层字库实际命中的
top-k 格子（4 头 × 8 = 32 格），然后算：

  稳定性  same_fact_jaccard : 同一事实在不同问法下命中集合的 Jaccard（越高越稳）
  区分度  cross_fact_jaccard: 不同事实之间命中集合的 Jaccard（越低越区分得开）
  集中度  top100_share      : 命中次数最多的 100 个格子占总命中的比例
  独占率  unique_top1       : 每条事实的"头号格子"只服务它自己的比例

随机基线：1M 格里取 32 个，两个随机集合的期望 Jaccard ≈ 32/1M ≈ 3e-5。

用法：
  python routing_purity.py --run runs/factbench/armB_fix_s1 --out runs/autopsy/routing_purity_fix_s1.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/antionair/pkm_experiment")
sys.path.insert(0, str(ROOT))
from scale_model import ScaleConfig, ScaleLanguageModel  # noqa: E402

TEMPLATES = [
    "The capital of {e} is",
    "{e}'s capital is",
    "What is the capital of {e}? It is",
    "{e} — capital:",
]


def load(run, device):
    a = json.loads((run / "args.json").read_text())
    cfg = ScaleConfig(d_model=a["d_model"], layers=a["layers"], heads=a["heads"],
                      ff_mult=a["ff_mult"], max_seq_len=a["seq_len"], n_values=a["n_values"],
                      pkm_layer=a["pkm_layer"], pkm_heads=a["pkm_heads"], top_k=a["top_k"],
                      d_query=a["d_query"], pkm_dv=a["pkm_dv"],
                      pkm_scale=a.get("pkm_scale", "none"))
    model = ScaleLanguageModel(cfg)
    model.load_state_dict(torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True),
                          strict=True)
    model.to_device(device).eval()
    return model, cfg


def jacc(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    args = ap.parse_args()

    device = torch.device("cuda")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    ledger = json.loads((ROOT / "data/factbench/ledger.json").read_text())
    facts = ledger["facts"][:args.limit]

    model, cfg = load(Path(args.run), device)
    assert model.pkm is not None, "需要字库臂"
    n_heads, k = cfg.pkm_heads, cfg.top_k

    # hits[t][i] = 该事实在模板 t 下命中的格子集合
    hits = [[None] * len(facts) for _ in TEMPLATES]
    with torch.no_grad():
        for ti, tmpl in enumerate(TEMPLATES):
            for i, f in enumerate(facts):
                ids = tok(tmpl.format(e=f["entity"]), return_tensors="pt")["input_ids"].to(device)
                model.hidden(ids)
                idx = model.pkm.last_indices[-1].reshape(-1).tolist()   # (heads*k,)
                hits[ti][i] = set(int(x) for x in idx)

    n_hit = len(hits[0][0])
    # 稳定性：同一事实不同问法
    same = [jacc(hits[0][i], hits[t][i]) for i in range(len(facts)) for t in (1, 2, 3)]
    # 区分度：不同事实（同一问法），抽样 20000 对
    rng = np.random.default_rng(0)
    a = rng.integers(0, len(facts), 20000)
    b = rng.integers(0, len(facts), 20000)
    keep = a != b
    cross = [jacc(hits[0][i], hits[0][j]) for i, j in zip(a[keep], b[keep])]

    # 集中度
    flat = np.array([c for s in hits[0] for c in s])
    uniq, cnt = np.unique(flat, return_counts=True)
    order = np.argsort(-cnt)
    top100 = cnt[order[:100]].sum() / cnt.sum()

    # 头号格子独占率：每条事实命中最多的那个格子是否只被它命中
    cell_facts = {}
    for i, s in enumerate(hits[0]):
        for c in s:
            cell_facts.setdefault(c, set()).add(i)
    # 特征格：每条事实的命中集合里，是否至少有一个格子只服务它自己
    feat_unique = 0
    for i, s in enumerate(hits[0]):
        if any(len(cell_facts[c]) == 1 for c in s):
            feat_unique += 1

    res = {
        "run": str(args.run), "pkm_scale": cfg.pkm_scale, "n_facts": len(facts),
        "hits_per_fact": n_hit, "cells_total": int(cfg.n_values),
        "distinct_cells_hit": int(len(uniq)),
        "cells_hit_by_1_fact": int(sum(1 for c in uniq if len(cell_facts[int(c)]) == 1)),
        "cells_hit_by_ge10_facts": int(sum(1 for c in uniq if len(cell_facts[int(c)]) >= 10)),
        "top100_cell_share": float(top100),
        "same_fact_jaccard_mean": float(np.mean(same)),
        "same_fact_jaccard_median": float(np.median(same)),
        "cross_fact_jaccard_mean": float(np.mean(cross)),
        "cross_fact_jaccard_p95": float(np.percentile(cross, 95)),
        "random_baseline_jaccard": n_hit / cfg.n_values,
        "facts_with_any_unique_cell": feat_unique,
        "mean_cells_per_fact": float(np.mean([len(s) for s in hits[0]])),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
