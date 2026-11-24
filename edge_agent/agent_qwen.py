"""边缘 agent 完整链路：0.5B 理解（改写关键词）+ 确定性知识表检索 + 模型收尾。

内存账：模型 942MB（fp16 不量化）+ 表 <1MB + 运行时 ~50MB ≈ 1.0GB（预算 4GB）。
"""
import argparse, json, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).parent))
from agent import KnowledgeBase

SYS = """把口语问题改写成命令行关键词。只输出关键词，空格分隔，最多5个。
例1 用户: 端口被占了咋整 -> 端口 占用 netstat
例2 用户: 脚本跑不起来说禁止运行 -> 禁止运行脚本 执行策略 Set-ExecutionPolicy
例3 用户: 装包老是超时 -> pip 安装 超时 镜像
例4 用户: 文件夹整个复制到别的盘 -> 递归复制 复制目录 robocopy
例5 用户: 程序卡死了关不掉 -> 结束进程 taskkill
例6 用户: python 读文件乱码 -> 编码 乱码 utf-8
只输出关键词。"""

class Agent:
    def __init__(self, model_path):
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float16, device_map="cuda").eval()
        self.kb = KnowledgeBase()

    def rewrite(self, q):
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": q}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=20, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def ask(self, q):
        t = time.time()
        kws = self.rewrite(q)
        r = self.kb.answer(q + " " + kws)
        return {"kws": kws, "result": r, "sec": time.time() - t}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/antionair/models/qwen2.5-0.5b")
    ap.add_argument("questions", nargs="*")
    a = ap.parse_args()
    t0 = time.time()
    ag = Agent(a.model)
    print(f"加载 {time.time()-t0:.1f}s，显存 {torch.cuda.memory_allocated()/2**20:.0f} MB，"
          f"知识表 {len(ag.kb.commands)} 命令 + {len(ag.kb.trouble)} 排障")
    qs = a.questions or ["端口被占了咋整", "脚本跑不起来，说禁止运行", "装包老是超时",
                         "怎么把整个文件夹复制到另一个盘", "程序卡死了关不掉", "python 读文件乱码"]
    for q in qs:
        r = ag.ask(q)
        print("\n" + "=" * 64)
        print("Q:", q)
        print("  改写:", r["kws"], f"({r['sec']:.2f}s)")
        print(r["result"]["text"])

if __name__ == "__main__":
    main()
