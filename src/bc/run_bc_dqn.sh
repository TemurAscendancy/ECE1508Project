#!/bin/bash
# BC clone -> Double DQN experiment: runs A (scratch), B (raw clone), C (Q-calibrated clone) and D (C + demo margin loss) in parallel, then the head-to-head eval.
# Needs demos_bc and bc_bc from run_bc_experiment.sh in <OUT_DIR>.
# Usage: bash src/bc/run_bc_dqn.sh <DATA_DIR> <OUT_DIR> [calibrate|train|eval|all]
set -e
DATA=${1:?data dir}
OUT=${2:?output dir}
STAGE=${3:-all}
PY=VGC_env/bin/python
EPISODES=${EPISODES:-20000}
EVAL_EPISODES=${EVAL_EPISODES:-500}
CLONE="$OUT/bc_bc/final_weights.pth"
QCAL="$OUT/bc_bc_qcal/final_weights.pth"
WARM="--learning_rate 1e-4 --epsilon_start 0.1 --epsilon_decay 0.99977"  # 0.1 -> 0.01 after ~10k episodes
export CUDA_VISIBLE_DEVICES=""  # CPU only

if [ "$STAGE" = calibrate ] || [ "$STAGE" = all ]; then
    $PY src/bc/calibrate_q.py --demos "$OUT/demos_bc" --init_weights "$CLONE" --run_dir "$OUT/bc_bc_qcal" --margin_lambda 10 --epochs 20 > "$OUT/calibrate_bc_bc.log" 2>&1
    tail -n 1 "$OUT/calibrate_bc_bc.log"
fi

if [ "$STAGE" = train ] || [ "$STAGE" = all ]; then
    common="src/dqn/main.py --data $DATA --double_dqn --episodes $EPISODES"
    $PY $common --run_dir "$OUT/dqn_scratch" > "$OUT/dqn_scratch.log" 2>&1 &
    $PY $common --run_dir "$OUT/dqn_bc_naive" --init_weights "$CLONE" $WARM > "$OUT/dqn_bc_naive.log" 2>&1 &
    $PY $common --run_dir "$OUT/dqn_bc_qcal" --init_weights "$QCAL" $WARM > "$OUT/dqn_bc_qcal.log" 2>&1 &
    $PY $common --run_dir "$OUT/dqn_bc_qcal_dm" --init_weights "$QCAL" $WARM --demo_dir "$OUT/demos_bc" --demo_label_weights "$CLONE" --demo_lambda 1 > "$OUT/dqn_bc_qcal_dm.log" 2>&1 &
    wait
    tail -n 2 "$OUT"/dqn_*.log
fi

if [ "$STAGE" = eval ] || [ "$STAGE" = all ]; then
    # final weights of each run, a mid-run checkpoint of the warm starts, and the Q-calibrated start point
    mkdir -p "$OUT/eval_dqn"
    learners="$QCAL"
    for r in dqn_scratch dqn_bc_naive dqn_bc_qcal dqn_bc_qcal_dm; do
        learners="$learners $OUT/$r/final_weights.pth"
    done
    for r in dqn_bc_naive dqn_bc_qcal dqn_bc_qcal_dm; do
        learners="$learners $OUT/$r/ckpt_2000.pth $OUT/$r/ckpt_10000.pth"
    done
    i=0
    for l in $learners; do
        $PY src/dqn/eval_matrix.py --data "$DATA" --episodes $EVAL_EPISODES --learners "$l" > "$OUT/eval_dqn/eval_$i.log" 2>&1 &
        i=$((i + 1))
        # at most 6 at a time (each process needs about 1 GB of RAM)
        if [ $((i % 6)) -eq 0 ]; then wait; fi
    done
    wait
    grep -h RESULT "$OUT"/eval_dqn/eval_*.log
fi
