#!/usr/bin/env bash
# TP01 码本字库：CP 从第 0 步带表训练（TP 数据规范 v1 §7"学读不学记"）。
# 对照组：run_lunar64.sh（纯基座）、run_cp_tab.sh（旧窗口哈希表两段式）。
cd /home/antionair/pkm_experiment || exit 1
V=/home/antionair/venv_train/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=3
$V -u scale_train.py --output runs/cmd_cp/tp01 --data-dir data/cmd_kb \
  --train-tokens 38000000 --n-values 0 --addr-mode pkm \
  --tp-table data/facts/commands_codebook.tp --tp-gain 10.0 \
  --d-model 512 --layers 12 --heads 8 --pkm-layer 11 \
  --lr 0.0006 --seed 1 --micro-batch 8 --grad-accum 1 --seq-len 1000 --eval-batches 4 \
  --qa-file "" --log-every 400 --save-every 1000 --resume > /tmp/cp_tp01.log 2>&1
echo "tp01 done" >> /tmp/lunar64.log
