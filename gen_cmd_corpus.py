"""命令知识语料：问句(标命令名) + 答案(语法/说明/示例)，混通用背景。
产物 data/cmd_kb/train.bin + ledger.json（含偏移/答案位置/答案长度）。"""
import json, random, re
from pathlib import Path
import numpy as np

ROOT = Path("/home/antionair/pkm_experiment")
DOCS = ROOT / "data/psdocs/all_commands.json"
OUT = ROOT / "data/cmd_kb"
SCALE = ROOT / "data/scale"
BUDGET = 38_000_000
EOS = 50256
rng = random.Random(20261128)

Q_CN = ["怎么{obj}", "{obj} 怎么用", "如何{obj}", "{obj} 是干什么的", "教我 {obj}"]
Q_EN = ["how to use {obj}", "what does {obj} do", "command for {obj}"]

def answer_of(c):
    exs = "\n".join(e["code"].strip() for e in c.get("examples", [])[:2] if e.get("code"))
    return (c["syntax"].strip() + "\n"
            + (f"说明: {c['desc'][:120]}\n" if c.get("desc") else "")
            + (f"例: {exs}" if exs else ""))

def main():
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cmds = json.loads(DOCS.read_text())
    docs, owners, apos, alen = [], [], [], []
    for c in cmds:
        ans = answer_of(c)
        a_ids = tok(ans, add_special_tokens=False)["input_ids"]
        if not a_ids or len(a_ids) > 500:
            continue
        for i in range(6):
            q = (rng.choice(Q_CN) if i % 2 == 0 else rng.choice(Q_EN)).format(obj=c["name"])
            prefix = f"问: § {c['name']} § {q}\n答: "
            p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
            ids = tok(prefix + ans, add_special_tokens=False)["input_ids"]
            pos = len(p_ids)
            if pos >= len(ids):
                continue
            docs.append(ids); owners.append(c["name"]); apos.append(pos); alen.append(len(ids) - pos)
    print("docs:", len(docs), "cmds:", len(cmds), flush=True)
    implant = [np.array(d + [EOS], dtype=np.uint32) for d in docs]
    order = list(range(len(implant))); rng.shuffle(order)
    implant = [implant[i] for i in order]
    owners = [owners[i] for i in order]; apos = [apos[i] for i in order]; alen = [alen[i] for i in order]
    total = int(sum(len(x) for x in implant))
    print("implant tokens:", total, flush=True)
    need = max(BUDGET - total, 0)
    src = np.asarray(np.memmap(SCALE / "train_152m.bin", dtype=np.uint32, mode="r")[:need + 100_000], dtype=np.uint32)
    eos_pos = np.where(src == EOS)[0]
    n = len(implant)
    parts, offs, ans_abs, cursor, acc = [], [], [], 0, 0
    for i in range(n):
        target = int((i + 1) * need / (n + 1))
        j = int(np.searchsorted(eos_pos, target))
        seg_end = int(eos_pos[j]) + 1 if j < len(eos_pos) else target
        seg_end = min(seg_end, need)
        if seg_end < cursor: seg_end = cursor
        parts.append(src[cursor:seg_end]); acc += seg_end - cursor
        offs.append(acc); ans_abs.append(acc + apos[i])
        parts.append(implant[i]); acc += len(implant[i]); cursor = seg_end
    parts.append(src[cursor:need])
    out = np.concatenate(parts)
    out.tofile(OUT / "train.bin")
    (OUT / "ledger.json").write_text(json.dumps({
        "facts": [{"fact_id": f"cmd-{i}", "name": n_} for i, n_ in enumerate(sorted(set(owners)))],
        "implant_offsets": offs, "implant_answer_pos": ans_abs, "implant_owners": owners,
        "implant_answer_len": alen, "mark_id": 8460}, ensure_ascii=False))
    print("total tokens:", len(out), flush=True)

if __name__ == "__main__":
    main()
