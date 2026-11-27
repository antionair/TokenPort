"""用我们自己的 ScaleLanguageModel 做贪心生成（验证 64M CP 的说话能力）。"""
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, "/home/antionair/pkm_experiment")
from scale_model import ScaleConfig, ScaleLanguageModel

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
                      ngram_key_mode=a.get("ngram_key_mode", "window"), ngram_freq=a.get("ngram_freq", ""))
    m = ScaleLanguageModel(cfg)
    m.load_state_dict(torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=True))
    dev = torch.device("cuda"); m.to_device(dev).eval()
    return m, cfg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("prompt")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--gain", type=float, default=None)
    a = ap.parse_args()
    m, cfg = build(a.run)
    if a.gain is not None and getattr(m, "pkm", None) is not None and hasattr(m.pkm, "gain"):
        m.pkm.gain = a.gain
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    ids = tok(a.prompt, add_special_tokens=False)["input_ids"]
    cur = list(ids); out = ""
    for _ in range(a.n):
        x = torch.tensor([cur], device="cuda")
        with torch.no_grad():
            h = m.hidden(x)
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
