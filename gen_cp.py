"""用我们自己的 ScaleLanguageModel 做贪心生成（验证 CP 说话能力）。

带 TP01 码本字库时：从 prompt 的 § 名 § 解析 fact_id，每生成一个答案 token
就在末位注入对应行 (fact_id, 已生成数)；--ablate 时 gain=0 作消融对照。
"""
import argparse, json, re, sys
from pathlib import Path
import torch
sys.path.insert(0, "/home/antionair/pkm_experiment")
from scale_model import ScaleConfig, ScaleLanguageModel

ROOT = Path("/home/antionair/pkm_experiment")
MARK_RE = re.compile(r"§\s*([A-Za-z][A-Za-z0-9.\-_]*)\s*§")


def build(run_dir):
    a = json.loads((Path(run_dir) / "args.json").read_text())
    cfg = ScaleConfig(d_model=a["d_model"], layers=a["layers"], heads=a["heads"], ff_mult=a["ff_mult"],
                      max_seq_len=a["seq_len"], n_values=a.get("n_values", 0),
                      addr_mode=a.get("addr_mode", "pkm"), pkm_layer=a.get("pkm_layer", 18),
                      ngram_k=a.get("ngram_k", 4), ngram_buckets=a.get("ngram_buckets", 65536),
                      ngram_dv=a.get("ngram_dv", 512), ngram_scale=a.get("ngram_scale", "residual"),
                      ngram_direct=a.get("ngram_direct", False),
                      ngram_row_gate=a.get("ngram_row_gate", False),
                      ngram_init=a.get("ngram_init", ""), ngram_freeze=a.get("ngram_freeze", False),
                      freeze_emb=a.get("freeze_emb", False), ngram_gain=a.get("ngram_gain", 1.0),
                      ngram_key_mode=a.get("ngram_key_mode", "window"), ngram_freq=a.get("ngram_freq", ""),
                      tp_table=a.get("tp_table", ""), tp_gain=a.get("tp_gain", 10.0),
                      tp_gate_init=a.get("tp_gate_init", -2.0),
                      tp_hard_on=a.get("tp_hard_on", False))
    m = ScaleLanguageModel(cfg)
    m.load_state_dict(torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=True))
    dev = torch.device("cuda"); m.to_device(dev).eval()
    return m, cfg


def fact_id_of(prompt, facts_path):
    m = MARK_RE.search(prompt)
    if not m:
        return None
    label = m.group(1)
    p = Path(facts_path)
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            f = json.loads(line)
            if f["entity"]["label"] == label:
                return f["fact_id"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("prompt")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--tp-table", default="", help="覆盖/注入 TP01 码本字库")
    ap.add_argument("--ablate", action="store_true", help="gain=0 消融对照")
    ap.add_argument("--facts", default=str(ROOT / "data/facts/facts.jsonl"))
    a = ap.parse_args()
    m, cfg = build(a.run)
    if a.gain is not None and getattr(m, "pkm", None) is not None and hasattr(m.pkm, "gain"):
        m.pkm.gain = a.gain
    fid = None
    if a.tp_table:
        from tp01_memory import TP01Memory
        m.tp = TP01Memory(cfg.d_model, a.tp_table, gain=0.0 if a.ablate else cfg.tp_gain).to(torch.device("cuda"))
        fid = fact_id_of(a.prompt, a.facts)
        print(f"[tp01] fact_id={fid} gain={m.tp.gain}")
    elif a.ablate and getattr(m, "tp", None) is not None:
        m.tp.gain = 0.0
        print("[tp01] ablate: gain=0（checkpoint 自带表）")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    ids = tok(a.prompt, add_special_tokens=False)["input_ids"]
    cur = list(ids); out = ""
    for step in range(a.n):
        x = torch.tensor([cur], device="cuda")
        tp_rows = None
        if m.tp is not None:
            tp_rows = torch.full((1, len(cur)), -1, dtype=torch.long, device="cuda")
            rid = m.tp.table.row_id(fid, step) if fid else -1
            if rid >= 0:
                tp_rows[0, -1] = rid
        with torch.no_grad():
            h = m.hidden(x, tp_rows)
            logits = m.lm_head(h[:, -1]).float()
        if a.temp <= 0:
            nxt = int(logits.argmax())
        else:
            p = torch.softmax(logits / a.temp, dim=-1)
            nxt = int(torch.multinomial(p, 1))
        if nxt == 50256: break
        cur.append(nxt); out += tok.decode([nxt])
    print(out)

if __name__ == "__main__":
    main()
