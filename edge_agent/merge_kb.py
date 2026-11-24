import json
from pathlib import Path
D = Path("/home/antionair/pkm_experiment/data/psdocs")
out = []
for f in ("ps_cmdlets.json", "cmd_commands.json", "py_kb.json"):
    p = D / f
    if not p.exists(): continue
    items = json.loads(p.read_text())
    for c in items:
        c.setdefault("module", f.split("_")[0])
    out += items
(D / "all_commands.json").write_text(json.dumps(out, ensure_ascii=False))
print("merged:", len(out))
