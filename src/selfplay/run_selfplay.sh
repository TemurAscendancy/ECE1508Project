#!/bin/bash
# PPO self-play from the BC clone: runs sp_self, sp_self_kl, sp_pool and sp_pool_kl one after the other (RUNS selects a subset, QSA=1 starts from the q(s, a) clone), then the eval of their checkpoints.
# Needs demos_bc and bc_bc from src/bc/run_bc_experiment.sh in <OUT_DIR>.
# Usage: bash src/selfplay/run_selfplay.sh <DATA_DIR> <OUT_DIR> [train|eval|all]
set -e
DATA=${1:?data dir}
OUT=${2:?output dir}
STAGE=${3:-all}
PY=${PY:-VGC_env/bin/python}
EPISODES=${EPISODES:-500000}
WORKERS=${WORKERS:-10}  # each worker needs about 0.9 GB of RAM (python + node sim)
THREADS=${THREADS:-$WORKERS}  # torch threads for the PPO update (the workers wait during the update)
EVAL_EPISODES=${EVAL_EPISODES:-500}
EVAL_PARALLEL=${EVAL_PARALLEL:-6}  # eval processes at a time (each needs about 1 GB of RAM)
KL=${KL:-0.1}
QSA=${QSA:-0}
if [ "$QSA" = 1 ]; then
    SUFFIX=_qsa
    QSA_FLAG=--qsa
else
    SUFFIX=
    QSA_FLAG=
fi
CLONE="$OUT/bc_bc$SUFFIX/final_weights.pth"
POOL="self=0.4,past=0.3,bc=0.15,sh=0.15"
RUNS=${RUNS:-"sp_self sp_self_kl sp_pool sp_pool_kl"}
export CUDA_VISIBLE_DEVICES=""  # CPU only

run_args() {
    case $1 in
        sp_self) echo "--opponents self=1 --kl_coef 0" ;;
        sp_self_kl) echo "--opponents self=1 --kl_coef $KL" ;;
        sp_pool) echo "--opponents $POOL --kl_coef 0" ;;
        sp_pool_kl) echo "--opponents $POOL --kl_coef $KL" ;;
    esac
}

if [ "$STAGE" = train ] || [ "$STAGE" = all ]; then
    for r in $RUNS; do
        d="$OUT/$r$SUFFIX"
        if [ -f "$d/final_weights.pth" ]; then
            echo "$r$SUFFIX: done already"
            continue
        fi
        rm -rf "$d"
        $PY src/selfplay/train_selfplay.py --data "$DATA" --init_weights "$CLONE" --run_dir "$d" --value_demos "$OUT/demos_bc" --episodes $EPISODES --workers $WORKERS --threads $THREADS \
            --lr 1e-4 $(run_args $r) $QSA_FLAG > "$d.log" 2>&1
        tail -n 2 "$d.log"
    done
fi

if [ "$STAGE" = eval ] || [ "$STAGE" = all ]; then
    # checkpoints at 100k, 250k and the end, against the 4 vgc-bench agents and the clone (greedy).
    # the clone opponent loads as a joint or q(s, a) network from its weights
    mkdir -p "$OUT/eval_sp$SUFFIX"
    learners=""
    for r in $RUNS; do
        learners="$learners $OUT/$r$SUFFIX/ckpt_100000.pth $OUT/$r$SUFFIX/ckpt_250000.pth $OUT/$r$SUFFIX/final_weights.pth"
    done
    i=0
    for l in $learners; do
        $PY src/dqn/eval_matrix.py --data "$DATA" --episodes $EVAL_EPISODES --learners "$l" --opponents bc sh mbp random "$CLONE" $QSA_FLAG > "$OUT/eval_sp$SUFFIX/eval_$i.log" 2>&1 &
        i=$((i + 1))
        if [ $((i % EVAL_PARALLEL)) -eq 0 ]; then wait; fi
    done
    wait
    grep -h RESULT "$OUT"/eval_sp$SUFFIX/eval_*.log
fi
