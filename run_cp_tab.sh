#!/usr/bin/env bash
cd /home/antionair/pkm_experiment || exit 1
V=/home/antionair/venv_train/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=2
$V -u scale_train.py --output runs/cmd_cp/tab --data-dir data/cmd_kb \
  --train-tokens 20000000 --n-values 0 --addr-mode ngram --ngram-k 8 --ngram-buckets 1048576 \
  --ngram-dv 512 --ngram-scale residual --ngram-direct --ngram-row-gate \
  --ngram-init data/cmd_kb/table_cp.pt --ngram-freeze --freeze-emb \
  --d-model 512 --layers 12 --heads 8 --pkm-layer 11 --lr 0.0006 --seed 1 \
  --micro-batch 8 --grad-accum 1 --seq-len 1000 --eval-batches 4 --qa-file "" \
  --log-every 400 --save-every 1000 --resume --init-from runs/cmd_cp/base > /tmp/cp_tab.log 2>&1
echo done > /tmp/cp_tab_done
