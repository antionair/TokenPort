"""评测：Qwen + TP 逐 token 生成命令答案；--ablate 关闭表。"""
import argparse, json, re
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from qwen_tp import TPInjector

ROOT = Path("/home/antionair/pkm_experiment")
SRC = ROOT / "data/psdocs/ps_cmdlets.json"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/antionair/models/qwen35-08b")
    ap.add_argument("--table", default=str(ROOT / "data/cmd_tp.pt"))
    ap.add_argument("--gate", default=str(ROOT / "runs/cmd_tp/gate.pt"))
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("questions", nargs="*")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    blob = torch.load(a.table, map_location="cpu")
    rows = blob["rows"].float()
    keys = blob["keys"]; cmds = blob["cmds"]
    key2row = {tuple(k): i for i, k in enumerate(keys)}
    name2ci = {n: i for i, n in enumerate(cmds)}
    g = torch.load(a.gate, map_location="cpu")
    L = g["layer"]
    inj = TPInjector(rows, log_gate=g["log_gate"], scale=a.scale).to(model.device)
    if a.ablate:
        inj.log_gate.data = torch.tensor(-1e4)
    model.model.layers[L].register_forward_hook(inj)

    qs = a.questions or ["§ Get-ChildItem § 怎么列出目录内容",
                         "§ Stop-Process § 怎么结束进程",
                         "§ Get-Service § 怎么看有哪些服务"]
    for q in qs:
        m = re.search(r"§\s*([A-Za-z][A-Za-z0-9.\-_]*)\s*§", q)
        name = m.group(1) if m else None
        ci = name2ci.get(name)
        prompt = f"问: {q}\n答: "
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        cur = list(ids)
        out_txt = ""
        for i in range(a.max_new):
            inj.pos_rows = [(len(cur) - 1, key2row[(ci, i)])] if (ci is not None and (ci, i) in key2row) else []
            x = torch.tensor([cur], device="cuda")
            with torch.no_grad():
                logits = model(x).logits[0, -1]
            nxt = int(logits.argmax())
            if nxt == tok.eos_token_id:
                break
            cur.append(nxt)
            out_txt += tok.decode([nxt])
        inj.pos_rows = []
        print("=" * 60)
        print("Q:", q)
        print(out_txt[:400])

if __name__ == "__main__":
    main()
