#!/usr/bin/env bash
# TP01 码本字库 v2：答案位常注（--tp-hard-on，门不参与训练）+ 76M tokens。
# v1（runs/cmd_cp/tp01）教训：可训练门被背景梯度压到 0.1，读表信号被淹没。
cd /home/antionair/pkm_experiment || exit 1
V=/home/antionair/venv_train/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=3
$V -u scale_train.py --output runs/cmd_cp/tp01h --data-dir data/cmd_kb \
  --train-tokens 76000000 --n-values 0 --addr-mode pkm \
  --tp-table data/facts/commands_codebook.tp --tp-gain 10.0 --tp-hard-on \
  --d-model 512 --layers 12 --heads 8 --pkm-layer 11 \
  --lr 0.0006 --seed 1 --micro-batch 8 --grad-accum 1 --seq-len 1000 --eval-batches 4 \
  --qa-file "" --log-every 400 --save-every 1000 --resume > /tmp/cp_tp01h.log 2>&1
echo "tp01h done" >> /tmp/lunar64.log
