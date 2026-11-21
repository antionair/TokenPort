#!/usr/bin/env bash
# 两臂并行打分：每个种子等 args.json（训练末尾写），然后顺序跑三种模式。
cd /home/antionair/pkm_experiment || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
V=/home/antionair/venv_train/bin/python

score_one() {
  local s="$1"
  local run="runs/factbench/armB_fix_s${s}"
  for i in $(seq 1 60); do
    [ -f "${run}/args.json" ] && break
    sleep 30
  done
  for m in pair ablate_zero ablate_rand; do
    CUDA_VISIBLE_DEVICES="${s}" "$V" factbench_score.py --run "$run" --mode "$m" > "/tmp/score_fix_s${s}_${m}.log" 2>&1
    echo "done s${s} ${m}" >> /tmp/fix_score_progress.log
  done
}

score_one 1 &
score_one 2 &
wait

"$V" - <<'PY' > /tmp/fix_summary.txt 2>&1
import json
for s in (1, 2):
    b = f"runs/factbench/score_armB_fix_s{s}"
    try:
        p = json.load(open(b + "_pair.json"))["summary"]
        z = json.load(open(b + "_ablate_zero.json"))["summary"]
        r = json.load(open(b + "_ablate_rand.json"))["summary"]
        d0 = (p["overall"] - z["overall"]) * 100
        dr = (p["overall"] - r["overall"]) * 100
        print(f"seed{s} pair={p['overall']:.4f} zero={z['overall']:.4f} rand={r['overall']:.4f} "
              f"delta_zero={d0:+.2f}pt delta_rand={dr:+.2f}pt")
        print("  pair by_exposure:", p["by_exposure"])
        print("  zero by_exposure:", z["by_exposure"])
    except Exception as e:
        print(s, "ERR", e)
PY
cat /tmp/fix_summary.txt >> /tmp/fix_score_progress.log
