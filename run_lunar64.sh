#!/usr/bin/env bash
cd /home/antionair/pkm_experiment || exit 1
V=/home/antionair/venv_train/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=2
$V -u scale_train.py --output runs/cmd_cp/base --data-dir data/cmd_kb \
  --train-tokens 38000000 --n-values 0 --addr-mode pkm --d-model 512 --layers 12 --heads 8 \
  --lr 0.0006 --seed 1 --micro-batch 8 --grad-accum 1 --seq-len 1000 --eval-batches 4 \
  --qa-file "" --log-every 400 --save-every 1000 --resume > /tmp/cp_base.log 2>&1
echo "base done" >> /tmp/lunar64.log
