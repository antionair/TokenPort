"""埋事实基准 logprob 打分（R4：纯 logprob，无生成）。

模式：
  pair        正确 vs 单 token 篡改，报正确 logprob 胜出率（按曝光分桶）
  tenway      正确 vs 9 干扰城市，报 top-1 率（按曝光分桶）
  ablate_zero 字库臂专用：值表置零后重测 pair
  ablate_rand 字库臂专用：值表行随机置换后重测 pair
R5：全部 per-fact 原始数落盘。
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path("/home/antionair/pkm_experiment")
sys.path.insert(0, str(ROOT))
from scale_model import ScaleConfig, ScaleLanguageModel  # noqa: E402


def build(args_path, device):
    a = json.loads(Path(args_path).read_text())
    cfg = ScaleConfig(d_model=a["d_model"], layers=a["layers"], heads=a["heads"],
                      ff_mult=a["ff_mult"], max_seq_len=a["seq_len"], n_values=a["n_values"],
                      pkm_layer=a["pkm_layer"], pkm_heads=a["pkm_heads"], top_k=a["top_k"],
                      d_query=a["d_query"], pkm_dv=a["pkm_dv"],
                      pkm_scale=a.get("pkm_scale", "none"),
                      addr_mode=a.get("addr_mode", "pkm"),
                      ngram_k=a.get("ngram_k", 4),
                      ngram_buckets=a.get("ngram_buckets", 65536),
                      ngram_dv=a.get("ngram_dv", 512))
    model = ScaleLanguageModel(cfg)
    run = Path(args_path).parent
    model.load_state_dict(torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True), strict=True)
    model.to_device(device).eval()
    return model


@torch.no_grad()
def seq_logprob(model, tok, context, cand_ids, device):
    """候选 token 序列在 context 后的联合 logprob（候选内部 teacher-forced）。"""
    ctx = tok(context, return_tensors="pt")["input_ids"]
    full = torch.cat([ctx, torch.tensor([cand_ids], dtype=torch.long)], dim=1).to(device)
    with torch.no_grad():
        logits = model.lm_head(model.hidden(full))[:, len(ctx[0]) - 1:].float()
    lp = torch.log_softmax(logits, dim=-1)
    return float(sum(lp[0, j, cand_ids[j]] for j in range(len(cand_ids))))


def bucket(rows):
    stats = {}
    for r in rows:
        stats.setdefault(r["exposure"], []).append(r["win"])
    return {k: {"n": len(v), "rate": sum(v) / len(v)} for k, v in sorted(stats.items())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--mode", choices=["pair", "tenway", "ablate_zero", "ablate_rand"], required=True)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    device = torch.device("cuda")
    model = build(Path(args.run) / "args.json", device)
    if args.mode == "ablate_zero":
        assert model.pkm is not None
        model.pkm.values.zero_()
    if args.mode == "ablate_rand":
        assert model.pkm is not None
        g = torch.Generator().manual_seed(7)
        perm = torch.randperm(model.pkm.values.shape[0], generator=g)
        model.pkm.values.data = model.pkm.values.data[perm]

    ledger = json.loads((ROOT / "data/factbench/ledger.json").read_text())
    facts = ledger["facts"]
    rng = random.Random(99)
    contexts = [f"The capital of {f['entity']} is" for f in facts]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    city_ids = {f["city"]: tok(f["city"], add_special_tokens=False)["input_ids"] for f in facts}

    V = 50257
    rows = []
    if args.mode in ("pair", "ablate_zero", "ablate_rand"):
        for i, f in enumerate(facts):
            cid = city_ids[f["city"]]
            j = rng.randrange(len(facts))
            while j == i:
                j = rng.randrange(len(facts))
            tid = city_ids[facts[j]["city"]]
            c = seq_logprob(model, tok, contexts[i], cid, device)
            t = seq_logprob(model, tok, contexts[i], tid, device)
            rows.append({"fact_id": f["fact_id"], "exposure": f["exposure"],
                         "lp_correct": c, "lp_tampered": t, "win": int(c > t),
                         "tampered_from": facts[j]["fact_id"]})
        summary = {"mode": args.mode, "run": str(args.run), "overall": sum(r["win"] for r in rows) / len(rows),
                   "by_exposure": bucket(rows)}
    else:
        wins = 0
        for i, f in enumerate(facts):
            cid = city_ids[f["city"]]
            c = seq_logprob(model, tok, contexts[i], cid, device)
            distract = set()
            while len(distract) < 9:
                j = rng.randrange(len(facts))
                if j != i and j not in distract:
                    distract.add(j)
            win = 1
            for j in distract:
                if seq_logprob(model, tok, contexts[i], city_ids[facts[j]["city"]], device) >= c:
                    win = 0
                    break
            wins += win
            rows.append({"fact_id": f["fact_id"], "exposure": f["exposure"], "lp_correct": c, "win": win})
        summary = {"mode": "tenway", "run": str(args.run), "overall": wins / len(rows),
                   "by_exposure": bucket(rows)}

    out = ROOT / "runs/factbench" / f"score_{Path(args.run).name}_{args.mode}{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
