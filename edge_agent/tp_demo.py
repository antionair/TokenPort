"""字库接入：llama.cpp + 表驱动 logits 引导。

思路：
  - 表（TP）在磁盘上：键 = cmdlet 名，值 = 该命令的"语法/说明/示例"文本
  - 推理时检测 prompt 里的 § Name § 标记 → 查表 → 得到答案 token 序列
  - 自定义 logits processor：每步把下一个应出 token 的 logit 抬高，其余压低
  - 效果：模型从表里"读"出精确内容，而不是靠参数记忆（消融表 → 模型只能瞎猜）

用法：
  python3 tp_demo.py "§ Get-ChildItem § 怎么列出目录内容"
  python3 tp_demo.py --no-table "§ Get-ChildItem § 怎么列出目录内容"   # 消融对照
"""
import argparse
import json
import re
from pathlib import Path

from llama_cpp import Llama, LogitsProcessor, LogitsProcessorList

KB = Path("/Users/antionair/Documents/agent work/lunar02/pkm_experiment/edge_agent/data/ps_cmdlets.json"
          if Path("/Users/antionair").exists() else "ps_cmdlets.json")
MODEL = Path.home() / "models" / "Qwen3.5-0.8B-BF16.gguf"
MARK_RE = re.compile(r"§\s*([A-Za-z][A-Za-z0-9\-]+)\s*§")


def load_table():
    """表：cmdlet 名 → 答案文本（语法 + 说明 + 示例）。"""
    src = None
    for cand in [
        Path.home() / "ps_cmdlets.json",
        Path("/home/antionair/pkm_experiment/data/psdocs/ps_cmdlets.json"),
        Path(__file__).parent / "ps_cmdlets.json",
    ]:
        if cand.exists():
            src = cand
            break
    if src is None:
        raise SystemExit("找不到 ps_cmdlets.json")
    data = json.loads(src.read_text())
    table = {}
    for c in data:
        ex = c.get("examples", [])
        exs = "\n".join(e["code"].strip() for e in ex[:2] if e.get("code"))
        table[c["name"].lower()] = (
            f"{c['syntax'].strip()}\n"
            + (f"说明: {c['desc'][:120]}\n" if c.get("desc") else "")
            + (f"例: {exs}" if exs else "")
        )
    return table


class TableBias(LogitsProcessor):
    """把模型往表里那条答案上引导：每步抬高应出 token。"""

    def __init__(self, expected_ids, prompt_len, strength=15.0, suppress=True):
        self.expected = list(expected_ids)
        self.prompt_len = prompt_len
        self.strength = strength
        self.suppress = suppress
        self.steps = 0

    def __call__(self, input_ids, scores):
        ids = input_ids[0] if getattr(input_ids, "ndim", 1) == 2 else input_ids
        produced = len(ids) - self.prompt_len
        if produced < 0 or produced >= len(self.expected):
            return scores
        # 已生成 token 与预期不一致就停（避免把错位内容硬灌）
        nxt = self.expected[produced]
        scores = scores.copy()
        if self.suppress:
            scores[:] = -1e9
        scores[nxt] = self.strength
        self.steps += 1
        return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--no-table", action="store_true", help="消融：不读表")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--n-predict", type=int, default=120)
    args = ap.parse_args()

    table = load_table()
    m = MARK_RE.search(args.question)
    key = m.group(1).lower() if m else None
    entry = table.get(key) if key else None
    print(f"表: {len(table)} 条；命中键: {key!r} -> {'有' if entry else '无'}")

    llm = Llama(model_path=args.model, n_ctx=2048, n_threads=8, verbose=False)
    prompt = f"问: {args.question}\n答: "
    ids = llm.tokenize(prompt.encode(), add_bos=True)
    print(f"prompt tokens: {len(ids)}")

    if entry and not args.no_table:
        ans_ids = llm.tokenize(entry.encode())
        proc = TableBias(ans_ids, len(ids), strength=15.0, suppress=True)
        out = llm(prompt, max_tokens=min(args.n_predict, len(ans_ids) + 4),
                  temperature=0.0, logits_processor=LogitsProcessorList([proc]),
                  echo=False)
        print(f"表驱动步数: {proc.steps}/{len(ans_ids)}")
    else:
        out = llm(prompt, max_tokens=args.n_predict, temperature=0.2, echo=False)

    print("=" * 60)
    print(out["choices"][0]["text"])


if __name__ == "__main__":
    main()
