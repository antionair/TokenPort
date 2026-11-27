"""测 CP 对 TP01 码本表的依赖强度（比自由生成更直接的"读表"指标）。

对每条事实：teacher-force 金标答案，分别计算
  (a) 带表（末位按 (fact_id, i) 注行）  (b) gain=0 消融
答案 token 的总 logprob；差值 >0 说明模型真的在读表。
"""
import argparse, json, random, sys
from pathlib import Path
import torch
sys.path.insert(0, "/home/antionair/pkm_experiment")
from gen_cp import build, fact_id_of


@torch.no_grad()
def answer_logprob(m, tp, fid, tok, prompt, answer):
    ids_p = tok(prompt, add_special_tokens=False)["input_ids"]
    ids_a = tok(answer, add_special_tokens=False)["input_ids"]
    lp_on = lp_off = 0.0
    for i in range(len(ids_a)):
        cur = ids_p + ids_a[:i]
        x = torch.tensor([cur], device="cuda")
        rid = tp.table.row_id(fid, i) if (tp is not None and fid) else -1
        for mode in ("on", "off"):
            rows = None
            if tp is not None:
                tp.gain = 10.0 if mode == "on" else 0.0
            if mode == "on" and rid >= 0 and tp is not None:
                rows = torch.full((1, len(cur)), -1, dtype=torch.long, device="cuda")
                rows[0, -1] = rid
            h = m.hidden(x, rows)
            logits = m.lm_head(h[:, -1]).float().log_softmax(-1)
            v = float(logits[0, ids_a[i]])
            if mode == "on":
                lp_on += v
            else:
                lp_off += v
    return lp_on, lp_off, len(ids_a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--tp-table", default="")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-answer-tokens", type=int, default=120)
    ap.add_argument("--facts", default="/home/antionair/pkm_experiment/data/facts/facts.jsonl")
    a = ap.parse_args()
    m, cfg = build(a.run)
    if a.tp_table:
        from tp01_memory import TP01Memory
        tp = TP01Memory(cfg.d_model, a.tp_table, gain=cfg.tp_gain,
                        gate_init=cfg.tp_gate_init, hard_on=cfg.tp_hard_on).to("cuda")
    elif getattr(m, "tp", None) is not None:
        tp = m.tp                      # checkpoint 自带（含训练好的门 / hard_on 配置）
        print(f"[probe] 用 checkpoint 自带表: {cfg.tp_table} hard_on={tp.hard_on}")
    else:
        tp = None
        print("[probe] 无表（对照）")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    rows = [json.loads(l) for l in Path(a.facts).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(a.seed)
    rows = [r for r in rows if len(tok(r["answer"], add_special_tokens=False)["input_ids"]) <= a.max_answer_tokens]
    sample = rng.sample(rows, min(a.n, len(rows)))
    diffs, per_tok = [], []
    for r in sample:
        label, fid, ans = r["entity"]["label"], r["fact_id"], r["answer"]
        prompt = f"问: § {label} § 怎么用\n答: "
        on, off, n = answer_logprob(m, tp, fid, tok, prompt, ans)
        diffs.append(on - off)
        per_tok.append((on - off) / max(n, 1))
        print(f"{label:30s} n={n:3d} d_lp={on-off:8.2f} d_per_tok={(on-off)/max(n,1):6.3f}")
    import statistics as st
    print(f"\nmean d_lp={st.mean(diffs):.2f}  mean d_per_tok={st.mean(per_tok):.4f}  "
          f"positive={sum(d>0 for d in diffs)}/{len(diffs)}")


if __name__ == "__main__":
    main()
