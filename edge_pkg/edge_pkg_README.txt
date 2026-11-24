边缘 agent 字库包（TP for PowerShell / CMD / Python）
=====================================================

内容
----
  LLAMA_CPP_TP_SPEC.txt   llama.cpp 改造说明（格式/公式/改动点/验收）
  commands.tp             字库（246MB，119459 行 × 1024，fp16，mmap）
  tp_runtime.py           参考读取器（验证格式用；与 C++ 侧必须逐字节一致）
  gate.pt                 门控（PyTorch 版用；llama.cpp 只需要 gain≈10.0）
  kb.json                 知识表原文（1036 条命令：PS 262 + CMD 705 + Python 69）
  run_torch_demo.py       PyTorch 版可跑 demo（不用改 llama.cpp 就能看到效果）

基座模型
--------
  Qwen/Qwen3.5-0.8B（HF safetensors），路径见 /home/antionair/models/qwen35-08b
  转 GGUF 用 llama.cpp 标准脚本 convert_hf_to_gguf.py，无需改权重。

现在就能跑的验证
----------------
  # 1) 只验表，不需要模型
  python3 tp_runtime.py commands.tp

  # 2) PyTorch 版端到端（需要 transformers + 一块 GPU/大内存）
  python3 run_torch_demo.py "§ Get-ChildItem § 怎么列出目录内容"
  python3 run_torch_demo.py --ablate "§ Get-ChildItem § 怎么列出目录内容"

  # 3) 改完 llama.cpp 后
  llama-cli -m qwen35-08b.gguf --tp-table commands.tp \
    -p "问: § Get-ChildItem § 怎么列出目录内容
答: " -n 80

内存预算（全常驻，fp16）
------------------------
  模型 1.6GB + 表 246MB + 运行时 ~0.3GB ≈ 2.1GB  < 4GB ✓
