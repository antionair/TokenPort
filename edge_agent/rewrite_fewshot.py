import argparse, sys, time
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/antionair/models/qwen2.5-0.5b")
    ap.add_argument("questions", nargs="*")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map="cuda").eval()
    kb = KnowledgeBase()
    qs = a.questions or ["端口被占了咋整", "脚本跑不起来，说禁止运行", "装包老是超时",
                         "怎么把整个文件夹复制到另一个盘", "程序卡死了关不掉", "python 读文件乱码",
                         "服务起不来", "怎么下载一个文件"]
    for q in qs:
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": q}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        t = time.time()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
        kws = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        r = kb.answer(q + " " + kws)
        name = r.get("entry", {}).get("name") or r.get("entry", {}).get("symptom") or "未命中"
        print(f"Q: {q}\n   改写: {kws} ({time.time()-t:.2f}s)  → {name}")

if __name__ == "__main__":
    main()
