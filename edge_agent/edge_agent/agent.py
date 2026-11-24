"""边缘 agent：PowerShell / CMD / Python 使用与排障。

确定性部分（不靠模型）：命令知识表 + 关键词检索 + 排障表。
模型部分（后续接入）：把检索结果组织成对话式回答；模型只做措辞，不做知识。

内存预算（目标 < 4GB）：
  - 知识表（本文件加载的 kb.json）      < 1 MB
  - 检索器 + 运行时                      < 50 MB
  - 小模型（64M 参数，fp32 不量化）       256 MB
  - 推理激活 + KV cache                  ~200 MB
  合计 ~0.5 GB，留足 4GB 余量给大一点的 CP 或更大的表。
"""
import json
import re
import sys
from pathlib import Path

KB_PATH = Path(__file__).parent / "data" / "kb.json"


class KnowledgeBase:
    def __init__(self, path=KB_PATH):
        kb = json.loads(Path(path).read_text())
        self.commands = kb["commands"]
        self.trouble = kb["troubleshooting"]
        # 别名 -> 条目
        self.index = {}
        for c in self.commands:
            self.index[c["name"].lower()] = c
            for a in c.get("aliases", []):
                self.index.setdefault(a.lower(), c)
        # 按名字长度降序，优先匹配更具体的命令
        self.names = sorted(self.index, key=len, reverse=True)

    # ---------- 检索 ----------
    def find_commands(self, q: str):
        """按 名字/别名 命中 + 关键词命中 打分排序。"""
        ql = " " + q.lower() + " "
        scored = {}
        for name in self.names:
            pat = r"(?<![a-z0-9_\-])" + re.escape(name) + r"(?![a-z0-9_\-])"
            if re.search(pat, ql):
                c = self.index[name]
                s = 3 if len(name) > 3 else 2
                scored[c["name"]] = max(scored.get(c["name"], 0), s)
        def kw_hit(k):
            kl = k.lower()
            if any(ch.isascii() and ch.isalpha() for ch in kl):
                return re.search(r"(?<![a-z0-9_])" + re.escape(kl) + r"(?![a-z0-9_])", ql) is not None
            return kl in ql
        for c in self.commands:
            for k in c.get("keywords", []):
                if kw_hit(k):
                    w = 3 if (len(k) >= 4 or any(ch.isascii() for ch in k)) else 2
                    scored[c["name"]] = scored.get(c["name"], 0) + w
        ranked = sorted(scored.items(), key=lambda kv: -kv[1])
        return [x for x in (self.index[n.lower()] for n, _ in ranked) if x][:3]

    def find_trouble(self, q: str):
        ql = q.lower()
        best, best_score = None, 0
        for t in self.trouble:
            score = 0
            for k in t.get("keywords", []):
                if k.lower() in ql:
                    score += 3
            for w in re.findall(r"[a-zA-Z_]{3,}", t["symptom"].lower()):
                if w in ql:
                    score += 1
            if score > best_score:
                best, best_score = t, score
        return best if best_score >= 2 else None

    # ---------- 组织回答 ----------
    def answer(self, q: str) -> dict:
        cmds = self.find_commands(q)
        tr = self.find_trouble(q)
        if tr and not cmds:
            return {"kind": "troubleshoot", "entry": tr,
                    "text": self._fmt_trouble(tr)}
        if cmds:
            return {"kind": "command", "entry": cmds[0],
                    "text": self._fmt_command(cmds[0]),
                    "alternatives": [c["name"] for c in cmds[1:]]}
        if tr:
            return {"kind": "troubleshoot", "entry": tr, "text": self._fmt_trouble(tr)}
        return {"kind": "miss", "text": "知识表里没有匹配项。可以换一个命令名或描述症状（例如“端口被占用”“禁止运行脚本”）。"}

    @staticmethod
    def _fmt_command(c) -> str:
        lines = [f"[{c['platform']}] {c['name']} — {c['desc']}", f"语法: {c['syntax']}"]
        if c["examples"]:
            lines.append("示例:")
            lines += [f"  {e}" for e in c["examples"]]
        if c.get("notes"):
            lines.append(f"注意: {c['notes']}")
        return "\n".join(lines)

    @staticmethod
    def _fmt_trouble(t) -> str:
        lines = [f"症状: {t['symptom']}", f"原因: {t['cause']}", "处理:"]
        lines += [f"  {i+1}. {s}" for i, s in enumerate(t["fix"])]
        return "\n".join(lines)


def rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / (1024 if sys.platform == "darwin" else 1)


def main():
    kb = KnowledgeBase()
    print(f"知识表: {len(kb.commands)} 条命令, {len(kb.trouble)} 条排障; 进程峰值内存 {rss_mb():.1f} MB")
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        print(kb.answer(q)["text"])
        return
    print("输入问题（Ctrl-D 退出）:")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        print("-" * 60)
        print(kb.answer(line)["text"])


if __name__ == "__main__":
    main()
