"""把命令知识库转成 TP 数据规范 v1 的 facts.jsonl（确定性输出）。"""
import json, hashlib
from pathlib import Path

ROOT = Path("/home/antionair/pkm_experiment")
SRC = ROOT / "data/psdocs/all_commands.json"
OUT = ROOT / "data/facts"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cmds = json.loads(SRC.read_text())
    facts = []
    for c in cmds:
        exs = "\n".join(e["code"].strip() for e in c.get("examples", [])[:2] if e.get("code"))
        ans = (c["syntax"].strip() + "\n"
               + (f"说明: {c['desc'][:120]}\n" if c.get("desc") else "")
               + (f"例: {exs}" if exs else "")).strip()
        if not ans:
            continue
        platform = c.get("module", "ps")
        facts.append({
            "fact_id": f"{platform}:{c['name']}",
            "entity": {"qid": f"{platform}:{c['name']}", "label": c["name"], "lang": "en"},
            "attr": {"pid": "usage", "name": "用法", "attr_id": 1},
            "value": {"type": "string", "text": ans, "raw": ans, "unit": None, "precision": None},
            "answer": ans,
            "source": {"dataset": "cmd_kb", "dump": "20261126", "fetched_at": "2026-11-26T00:00:00Z"},
            "rank": "preferred", "state": "ok",
        })
    facts.sort(key=lambda f: (f["entity"]["qid"], f["fact_id"]))
    p = OUT / "facts.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for x in facts:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "facts.manifest.json").write_text(json.dumps({
        "count": len(facts), "sha256": sha, "source": "cmd_kb",
        "facts_tokens_est": sum(len(x["answer"].split()) for x in facts)}, indent=1))
    print(f"facts={len(facts)} sha={sha[:16]}")
    print(f"avg answer chars={sum(len(x['answer']) for x in facts)/len(facts):.0f}")

if __name__ == "__main__":
    main()
