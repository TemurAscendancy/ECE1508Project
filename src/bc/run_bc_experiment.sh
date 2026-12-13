#!/bin/bash
# Behaviour cloning experiment: collect the expert demos, train the clones (QSA=1: q(s, a) clones), then run the head-to-head eval.
# Usage: bash src/bc/run_bc_experiment.sh <DATA_DIR> <OUT_DIR> [collect|train|eval|all]
set -e
DATA=${1:?data dir}
OUT=${2:?output dir}
STAGE=${3:-all}
PY=${PY:-VGC_env/bin/python}
EPISODES=${EPISODES:-60000}   # expert episodes per demo set
WORKERS=${WORKERS:-10}
EVAL_EPISODES=${EVAL_EPISODES:-500}
EVAL_PARALLEL=${EVAL_PARALLEL:-9}  # eval processes at a time (each needs about 1 GB of RAM)
THREADS=${THREADS:-1}         # torch threads for train_bc.py
QSA=${QSA:-0}
if [ "$QSA" = 1 ]; then
    SUFFIX=_qsa
    QSA_FLAG=--qsa
else
    SUFFIX=
    QSA_FLAG=
fi
mkdir -p "$OUT"

if [ "$STAGE" = collect ] || [ "$STAGE" = all ]; then
    for expert in bc sh; do
        if ls "$OUT/demos_$expert"/shard_*.npz > /dev/null 2>&1; then
            echo "demos_$expert: done already"
            continue
        fi
        $PY src/bc/collect_demos.py --data "$DATA" --expert $expert --episodes $EPISODES --workers $WORKERS --out_dir "$OUT/demos_$expert" > "$OUT/collect_$expert.log" 2>&1
        tail -2 "$OUT/collect_$expert.log"
    done
fi

if [ "$STAGE" = train ] || [ "$STAGE" = all ]; then
    for expert in bc sh; do
        for wins in "" _wins; do
            m=bc_$expert$wins$SUFFIX
            if [ -f "$OUT/$m/last_weights.pth" ]; then
                echo "$m: done already"
                continue
            fi
            only_wins=
            [ -n "$wins" ] && only_wins=--only_wins
            $PY src/bc/train_bc.py --demos "$OUT/demos_$expert" --run_dir "$OUT/$m" $only_wins $QSA_FLAG --threads $THREADS > "$OUT/train_$m.log" 2>&1
            tail -n 1 "$OUT/train_$m.log"
        done
    done
fi

if [ "$STAGE" = eval ] || [ "$STAGE" = all ]; then
    # one process per learner, all on the same val endgames; then one figure from the RESULT lines.
    # the q(s, a) clones need --qsa, so the vgc-bench baselines are evaluated only in the joint run
    mkdir -p "$OUT/eval$SUFFIX"
    learners=""
    [ "$QSA" = 1 ] || learners="bc sh mbp random random_policy"
    for m in bc_bc bc_bc_wins bc_sh bc_sh_wins; do
        learners="$learners $OUT/$m$SUFFIX/final_weights.pth"
    done
    i=0
    for l in $learners; do
        CUDA_VISIBLE_DEVICES="" $PY src/dqn/eval_matrix.py --data "$DATA" --episodes $EVAL_EPISODES --learners "$l" $QSA_FLAG > "$OUT/eval$SUFFIX/eval_$i.log" 2>&1 &
        i=$((i + 1))
        if [ $((i % EVAL_PARALLEL)) -eq 0 ]; then wait; fi
    done
    wait
    [ "$QSA" = 1 ] && kind=" (q(s, a))" || kind=""
    labels=()
    for pair in "bc_bc=BC clone of BC" "bc_bc_wins=BC clone of BC (wins only)" "bc_sh=BC clone of SH" "bc_sh_wins=BC clone of SH (wins only)"; do
        labels+=(--label "$(realpath --relative-to=. "$OUT/${pair%%=*}$SUFFIX/final_weights.pth")=${pair#*=}$kind")
    done
    $PY src/dqn/eval_matrix.py --from_logs "$OUT"/eval$SUFFIX/eval_*.log --episodes $EVAL_EPISODES --figure "$OUT/head_to_head_bc$SUFFIX.png" "${labels[@]}"
    grep -h RESULT "$OUT"/eval$SUFFIX/eval_*.log
fi
