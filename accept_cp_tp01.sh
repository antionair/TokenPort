#!/usr/bin/env bash
# TP01 码本字库验收：三条问法（PS/CMD/Python）× 带表/消融。
# 期望：带表逐字输出命令语法（与 facts.jsonl 答案一致）；消融明显退化。
cd /home/antionair/pkm_experiment || exit 1
V=/home/antionair/venv_train/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=3
RUN=${1:-runs/cmd_cp/tp01}
TP=data/facts/commands_codebook.tp
for q in "§ Get-ChildItem § 怎么列出目录内容" "§ robocopy § 怎么复制整个目录" "§ json.dumps § 怎么把字典转成 json"; do
  for mode in "table" "ablate"; do
    echo "=============================================================="
    echo "Q: $q   [$mode]"
    if [ "$mode" = table ]; then
      $V gen_cp.py "$RUN" "问: $q
答: " --n 120 --tp-table "$TP" 2>/dev/null | grep -v Warning
    else
      $V gen_cp.py "$RUN" "问: $q
答: " --n 120 --tp-table "$TP" --ablate 2>/dev/null | grep -v Warning
    fi
  done
done
