"""训练 Qwen 学会读命令表：冻结基座与表，只训练门控；观察消融差异。"""
import argparse, json, random
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from qwen_tp import TPInjector

ROOT = Path("/home/antionair/pkm_experiment")
SRC = ROOT / "data/psdocs/all_commands.json"
TABLE = ROOT / "data/cmd_tp.pt"
rng = random.Random(7)

Q_CN = ["怎么{verb}{obj}", "{obj}用什么命令", "如何{verb}{obj}"]
Q_EN = ["how to {verb} {obj}", "command for {verb}ing {obj}"]

def answer_of(c):
    exs = "\n".join(e["code"].strip() for e in c.get("examples", [])[:1] if e.get("code"))
    return c["syntax"].strip() + "\n" + (f"例: {exs}" if exs else "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/antionair/models/qwen35-08b")
    ap.add_argument("--layers", default="", help="注入层（默认倒数第 4 层）")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "runs/cmd_tp"))
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = len(model.model.layers)
    L = int(a.layers) if a.layers else n_layers - 4
    print(f"layers={n_layers}, inject at L={L}", flush=True)

    blob = torch.load(TABLE, map_location="cpu")
    rows = blob["rows"].float()
    key2row = {tuple(k): i for i, k in enumerate(blob["keys"])}
    cmds = json.loads(SRC.read_text())
    inj = TPInjector(rows).to(model.device)
    h = model.model.layers[L].register_forward_hook(inj)

    docs = []
    for ci, c in enumerate(cmds):
        ans = answer_of(c)
        a_ids = tok(ans, add_special_tokens=False)["input_ids"]
        for i in range(3):
            q = (rng.choice(Q_CN) if i % 2 == 0 else rng.choice(Q_EN)).format(verb="show", obj=c["name"])
            prompt = f"问: § {c['name']} § {q}\n答: "
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            rows_i = [(len(p_ids) - 1 + k, key2row[(ci, k)]) for k in range(len(a_ids)) if (ci, k) in key2row]
            docs.append({"p_ids": p_ids, "a_ids": a_ids, "rows": rows_i, "ans": ans})
    print("docs:", len(docs), flush=True)

    opt = torch.optim.Adam([inj.log_gate], lr=0.05)
    for step in range(a.steps):
        d = docs[rng.randrange(len(docs))]
        ids = torch.tensor([d["p_ids"] + d["a_ids"]], device="cuda")
        inj.pos_rows = d["rows"]
        out = model(ids)
        h_ = out.logits[0, :-1]
        tgt = ids[0, 1:]
        # 只算答案区间
        s = len(d["p_ids"]) - 1
        loss = F.cross_entropy(h_[s:], tgt[s:])
        opt.zero_grad(); loss.backward(); opt.step()
        inj.pos_rows = None
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.3f} gate {torch.sigmoid(inj.log_gate).item():.3f}", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save({"log_gate": inj.log_gate.detach().cpu(), "layer": L,
                "model": a.model, "table": str(TABLE)}, Path(a.out) / "gate.pt")
    print("saved", Path(a.out) / "gate.pt", flush=True)
    h.remove()

if __name__ == "__main__":
    main()
