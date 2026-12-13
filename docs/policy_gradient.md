# Policy gradient methods (`src/policy_gradient/`)

REINFORCE with a learned baseline and synchronous Advantage Actor-Critic (A2C) both start from random weights. On each reset, the simulator restores a [saved 2v2 position](data_extraction.md), selects a learner side and uses the other side's original agent as the training opponent. No manual play or BC demonstrations are needed.

## Design and training

**Network (report Sections 3.2–3.3).** [`PolicyValueNetwork`](../src/dqn/Agent.py) uses the same encoder as the [joint DQN](dqn.md). Replacing 24 categorical IDs in the [2,170-element observation](endgame_env.md) with 16-dimensional embeddings gives 2,530 inputs. Two ReLU layers of widths 512 and 256 feed a final layer with 625 joint-action logits and one scalar value $V(s_t)$. The policy masks illegal moves before softmax. It samples during training and takes the most probable legal move during evaluation.

**Updates (report Section 4.2).** Let $y_t$ be the value target and $\hat A_t=y_t-V(s_t)$ the estimated advantage. The methods differ in how they construct $y_t$.

| | [REINFORCE with baseline](../src/policy_gradient/reinforce_with_baseline.py) | [Synchronous A2C](../src/policy_gradient/a2c.py) |
| --- | --- | --- |
| Data per update | 16 complete battles in one environment | Four workers collect up to eight decisions each, then the learner updates the shared policy once |
| Advantage | $G_t - V(s_t)$, where $G_t = r_{t+1} + \gamma G_{t+1}$ | Generalized advantage estimation (GAE) sums TD errors $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$ with weights $(\gamma\lambda)^k$ for the error $k$ steps ahead |
| Value target | $G_t$ | $V(s_t) + \hat A_t$ |
| Bootstrapping | Only when the 30-turn limit cuts a battle short | Also at rollout boundaries in ongoing battles |

A terminal state has zero future value. At the 30-turn limit the target uses the last observation's value. A2C stops the GAE recursion at resets and rollout boundaries. Workers resume unfinished battles after the shared update.

The [shared loss](../src/policy_gradient/policy_value.py) averages over **decisions**. The actor treats the advantage as a constant. The value loss trains the baseline, and the entropy term encourages exploration.

$$
L=\mathbb E_t\left[-\log \pi(a_t\mid s_t)\,\mathrm{stopgrad}(\hat A_t)
 + c_V(y_t-V(s_t))^2 - c_H H(\pi(\cdot\mid s_t))\right].
$$

| [Training defaults](../src/dqn/Hyperparameters.py) (Appendix A) | Value |
| --- | --- |
| Budget per method | 20,000 completed episodes, seed 0 |
| Reward | +1 for a win, −1 for a loss, 0 otherwise. HP shaping is off. |
| Optimizer | Adam, learning rate 0.0003, maximum gradient norm 0.5 |
| Training discount | $\gamma=0.99$ |
| Loss coefficients | $c_V=0.5$, $c_H=0.01$ |
| REINFORCE | 16 episodes per update, including a smaller final batch if needed |
| A2C | 4 workers, 8 decisions per worker per update, $\lambda=0.95$ |

Section 2.3 defines an undiscounted objective ($\gamma=1$). Training uses 0.99 by default, which gives earlier outcomes more weight. The reported metric counts wins regardless of battle length. To study the undiscounted training objective, add `--gamma 1` to the training command and use a separate run directory.

## Redraw the recorded test figure

From the repository root, activate the project environment and set `VGC_BENCH_ROOT` as in step 1. This command checks that the two learners faced the same trial schedule and redraws the heatmap from [4,000 saved outcomes](results/policy_gradient_test.csv) using the project's plotting function. It requires no saved weights, dataset extraction or live battles.

```bash
python src/policy_gradient/plot_results.py --split test --outcomes docs/results/policy_gradient_test.csv --figure runs/policy_gradient_test.png
```

## How to run

### 1. Prepare the data

Run the Bash commands from the project root in WSL or Linux. Reuse the DQN environment if it is set up. The examples assume `VGC_env` here and a neighbouring `vgc-bench` checkout. Adjust those two paths for your machine. The first use of the BC opponent may download its weights.

For a new environment, install Git, Python 3.13 with venv, Node.js and npm first. These commands use the vgc-bench revision in the [test manifest](../data/endgames/reg_ma_4teams_test/manifest.json) and build its pinned Showdown submodule. The local bridge starts the simulator on demand.

```bash
# Only for a fresh installation
git clone https://github.com/cameronangliss/vgc-bench.git ../vgc-bench
git -C ../vgc-bench checkout d79f9532947ac114dce1dda2456a590afcd375b2
git -C ../vgc-bench submodule update --init --recursive
(cd ../vgc-bench/pokemon-showdown && npm install && npm run build)
python3.13 -m venv VGC_env
VGC_env/bin/python -m pip install ../vgc-bench matplotlib
```

In the project environment, unpack the two compressed files once. Keep each file in its own folder.

```bash
source VGC_env/bin/activate
export VGC_BENCH_ROOT="${VGC_BENCH_ROOT:-$(realpath ../vgc-bench)}"
export PYTHONHASHSEED=0

DATA=data/endgames/reg_ma_4teams
TEST=data/endgames/reg_ma_4teams_test
for dir in "$DATA" "$TEST"; do
    if [ ! -s "$dir/endgames.jsonl" ]; then
        gzip -dc "$dir/endgames.jsonl.gz" > "$dir/endgames.jsonl"
    fi
done
wc -l "$DATA/endgames.jsonl" "$TEST/endgames.jsonl"
ls "$TEST/TEST_SET"
```

Expect 20,005 development records (18,994 train and 1,011 validation) and 2,002 test records. Keep `TEST_SET` beside the test JSONL. Use only validation while tuning or choosing checkpoints.

### 2. Train both methods

[run_experiment.py](../src/policy_gradient/run_experiment.py) runs both trainers and the [policy-gradient comparison script](../src/policy_gradient/evaluate.py). The script loads the different checkpoint types and records individual outcomes. It reuses the battle loop and heatmap from the team's [matrix evaluator](../src/dqn/eval_matrix.py). Use a fresh directory for each run to keep existing logs and weights.

```bash
PG=src/policy_gradient/run_experiment.py
mkdir -p runs
RUN=$(mktemp -d runs/pg-seed0-XXXXXX)
echo "$RUN"
python "$PG" --stage train --run_dir "$RUN" --episodes 20000 --workers 4 --seed 0
```

The script trains REINFORCE first, then A2C. Each method gets 20,000 **completed battles**. Save the printed `RUN` path if you open a new terminal. Under each method's folder, `config.json` records the settings and `training.csv` records one row per update, including skipped battles and the loss. A2C also writes `episodes.csv`. If memory is tight, reduce `--workers`. This changes A2C's batch size.

| Method | Saved weights |
| --- | --- |
| REINFORCE with baseline | `$RUN/reinforce/reinforce_with_baseline.pth` |
| A2C | `$RUN/a2c/a2c.pth` |

### 3. Compare the policies and make a heatmap

```bash
python "$PG" --stage val --run_dir "$RUN" --eval-episodes 500
# WSL only, open the folder in Windows
explorer.exe "$(wslpath -w "$RUN/val")"
```

Open `val/head_to_head.png` in the run directory. A row is the learner, a column is the opponent and **Mean** averages the four win rates. The two trained policies, the four vgc-bench agents and a uniform random legal-action policy give seven rows. Each plays BC, SimpleHeuristics, MaxBasePower and Random on the same reset seeds. This is 7 × 4 × 500 = 14,000 battles. BC here is the vgc-bench agent. A separately trained [BC clone](behaviour_cloning.md) needs its own weights.

Check `val/outcomes.csv` for one row per attempted battle and the console for one `RESULT` per cell. The evaluator excludes simulator errors from the win-rate denominator. Ties and truncations count as non-wins. Add `--models-only` to keep the two trained rows and all four opponents (4,000 battles).

To redraw a validation figure without replaying battles, run the following command.

```bash
python src/policy_gradient/plot_results.py --split val --outcomes "$RUN/val/outcomes.csv" --figure "$RUN/val/redrawn.png"
```

### 4. Evaluate the frozen models on the held-out set

```bash
python "$PG" --stage test --run_dir "$RUN" --eval-episodes 500 --models-only
```

The test stage selects the marked test folder automatically and writes `test/head_to_head.png` and `test/outcomes.csv`. Omit `--models-only` to include all five baseline rows. Choose the final settings before running this stage.

### Reuse earlier weights

Skip training by setting the two paths to the saved files. The original `actor_critic.pth` is the REINFORCE checkpoint. Use a new output folder to repeat a comparison.

```bash
REINFORCE=runs/reinforce0/reinforce_with_baseline.pth
A2C=runs/a2c0/a2c.pth
COMPARE=$(mktemp -d runs/pg-compare-XXXXXX)
python "$PG" --stage val --run_dir "$COMPARE" --eval-episodes 500 \
    --reinforce-weights "$REINFORCE" --a2c-weights "$A2C"
```

### Run individual methods or add another model

These commands are an alternative to step 2. Use the same `RUN` layout for steps 3 and 4. [main.py](../src/dqn/main.py) defaults to DQN. The two scripts under `src/policy_gradient/` also accept their corresponding training flags directly.

```bash
RUN=$(mktemp -d runs/pg-custom-XXXXXX)
python src/dqn/main.py --algorithm reinforce --data "$DATA" --run_dir "$RUN/reinforce" \
    --episodes 20000 --seed 0 --batch_episodes 16 --learning_rate 0.0003
python src/dqn/main.py --algorithm a2c --data "$DATA" --run_dir "$RUN/a2c" \
    --episodes 20000 --seed 0 --workers 4 --steps 8 --gae-lambda 0.95 --learning_rate 0.0003
```

For a quick comparison against each position's original opponent, use `main.py --algorithm reinforce --play`. Both methods share a network layout, so either policy-gradient selector can load both checkpoints. Omitting `--algorithm` preserves the usual DQN command.

For the full heatmap, use `src/policy_gradient/evaluate.py`. Set `DQN` to the path of a trained model to include it in the comparison. The evaluator detects joint and q(s, a) networks from their weights. Older `ac:` labels still work for either policy-gradient checkpoint.

```bash
REINFORCE="$RUN/reinforce/reinforce_with_baseline.pth"
A2C="$RUN/a2c/a2c.pth"
python src/dqn/main.py --algorithm reinforce --play --data "$DATA" --split val --episodes 500 \
    --weights "$REINFORCE" "$A2C"

DQN=runs/dqn/final_weights.pth
OUT=$(mktemp -d runs/pg-vs-dqn-XXXXXX)
python src/policy_gradient/evaluate.py --data "$DATA" --split val --episodes 500 \
    --learners "reinforce:$REINFORCE" "a2c:$A2C" "$DQN" bc sh mbp random random_policy \
    --opponents bc sh mbp random --label "reinforce:$REINFORCE=REINFORCE + baseline" \
    --label "a2c:$A2C=A2C" --label "$(realpath --relative-to=. "$DQN")=DQN" \
    --outcomes "$OUT/outcomes.csv" --figure "$OUT/head_to_head.png"
```

## Results (report Section 5)

### Validation

The two frozen checkpoints played the same 500 validation trials against each opponent. REINFORCE won 1,109 of 2,000 games (55.45%) and A2C won 1,076 (53.80%). The five other rows show how the reference agents perform when they play the learner's side. The BC row is the vgc-bench expert.

![Validation win rates for the two policies and five baselines](figures/policy_gradient_val.png)

### Held-out test

Each learner played 500 games against each of the four opponents. The table gives wins and learner-side win rates.

| Opponent | REINFORCE + baseline | Synchronous A2C |
| --- | ---: | ---: |
| Behaviour Cloning | 193/500 (38.6%) | 220/500 (44.0%) |
| SimpleHeuristics | 209/500 (41.8%) | 220/500 (44.0%) |
| MaxBasePower | 262/500 (52.4%) | 272/500 (54.4%) |
| Random | 355/500 (71.0%) | 385/500 (77.0%) |
| **All four** | **1,019/2,000 (50.95%)** | **1,097/2,000 (54.85%)** |

A2C won 78 more games on the test schedule, a gain of 3.90 percentage points. The largest differences were against Random (+6.0 points) and BC (+5.4 points). Both policies won fewer than half their games against BC and SimpleHeuristics. The ordering reversed between validation and test. With only one checkpoint per method, this comparison cannot establish which training procedure performs better across seeds.

A paired bootstrap over test positions gave a 95% interval of +1.3 to +6.5 points for these two policies. We resampled the 447 distinct record IDs with replacement 20,000 times (NumPy seed 2026), keeping all trials of a position together across learners and opponents.

![Held-out win rates for REINFORCE with a learned baseline and synchronous A2C](figures/policy_gradient_test.png)

The test collection contains 2,002 positions from fresh battles with the same four teams. We checked its replay logs and saved-state hashes against all 20,005 development records and found zero overlaps. Reset seeds 1–500 sampled with replacement, giving 447 distinct positions. Every pairing used the same position and learner side for each seed. All 4,000 games finished in a win or loss, and every restored starting state matched its saved checksum. The individual outcomes include the reset seed, record ID and side for each game. [Battle results (CSV)](results/policy_gradient_test.csv)

The evaluated checkpoints have SHA-256 prefixes `9cba43af41f8` (REINFORCE) and `86596f81ecbd` (A2C). New training runs and stochastic opponent decisions can change the scores.

## AI usage

We used AI assistance to debug on the implementation of the two trainers, and merge with the project evaluator and other implementations. It is also used to format and polish the documentation.
