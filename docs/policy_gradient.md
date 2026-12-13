# Policy gradient methods (`src/policy_gradient/`)

We train REINFORCE with a learned baseline and synchronous Advantage Actor-Critic (A2C) from scratch in the [endgame env](endgame_env.md). Each episode starts from a [saved 2v2 position](data_extraction.md). The learner plays one side against the agent that originally played the other.

**A2C won 54.85% of its held-out games** across the 4 vgc-bench opponents, compared with **50.95%** for REINFORCE. The [head-to-head heatmap](#results) compares both policies with 5 baselines on the same test positions.

## Method

### Network (`PolicyValueNetwork`)

- Both methods use the [joint DQN](dqn.md) encoder. Replacing 24 categorical IDs in the 2,170-element observation with 16-dimensional embeddings gives 2,530 inputs.
- [`PolicyValueNetwork`](../src/dqn/Agent.py) has two shared ReLU layers (512 → 256). The final layer produces 625 joint-action logits and one state value $V(s_t)$.
- We mask illegal actions before the softmax. During training we sample a legal action. During evaluation we take the legal action with the highest logit.

### REINFORCE with a learned baseline (`reinforce_with_baseline.py`)

- [REINFORCE](../src/policy_gradient/reinforce_with_baseline.py) collects 16 complete episodes in one environment before each update. The last batch can be smaller.
- We work backwards through each episode to compute the discounted return $G_t = r_{t+1} + \gamma G_{t+1}$. The value target is $y_t = G_t$ and the advantage is $\hat{A}_t = G_t - V(s_t)$.
- At the end of a battle the future return is zero. If the 30-turn limit cuts a battle short, we bootstrap from the value of the last observation.

### Synchronous A2C (`a2c.py`)

- [A2C](../src/policy_gradient/a2c.py) runs 4 workers. Each collects up to 8 decisions with the same policy. The learner makes one update from all workers' samples, then the workers resume any unfinished battles.
- We compute the TD error $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$. Generalized advantage estimation (GAE) accumulates these errors backwards within each rollout using $\hat{A}_t = \delta_t + \gamma\lambda\hat{A}_{t+1}$.
- The value target is $y_t = V(s_t) + \hat{A}_t$. The trace stops at a reset or rollout boundary. We bootstrap at the 30-turn limit and at rollout boundaries in ongoing battles. A terminal state has zero future value.

### Loss (`policy_value.py`)

Both trainers use the [same loss](../src/policy_gradient/policy_value.py), averaged over the decisions in an update.

```math
L = \mathbb{E}_t\left[-\log \pi(a_t \mid s_t)\,\mathrm{stopgrad}(\hat{A}_t) + c_V \bigl(y_t - V(s_t)\bigr)^2 - c_H H\bigl(\pi(\cdot \mid s_t)\bigr)\right]
```

- The policy term increases the probability of actions with positive advantage and decreases it for actions with negative advantage. `stopgrad` treats the advantage as a constant in this term.
- The squared error trains the value estimate towards $y_t$. The entropy bonus encourages exploration among legal actions.

### Hyperparameters

Defaults in [`PolicyGradientHyperparameters`](../src/dqn/Hyperparameters.py).

| hyperparameter | value |
|---|---|
| episodes | 20,000 per method, seed 0 |
| reward | +1 win, −1 loss, 0 otherwise, HP shaping off |
| optimizer | Adam, learning rate 3e-4 |
| discount γ | 0.99 |
| value loss coefficient | 0.5 |
| entropy bonus coefficient | 0.01 |
| gradient clipping | max norm 0.5 |
| REINFORCE batch | 16 episodes |
| A2C rollout | 4 workers × 8 decisions, GAE λ = 0.95 |

The report defines an undiscounted objective (γ = 1). Our training runs use γ = 0.99, which gives earlier outcomes more weight. The win rate counts every win equally. Use `--gamma 1` in a separate run to train with the undiscounted objective.

## How to run

Run the commands from the repository root in Bash (WSL or Linux). Use the same environment as [DQN](dqn.md). The examples assume a `VGC_env` virtual environment and a neighbouring `vgc-bench` checkout.

<details>
<summary>First-time setup and dataset extraction</summary>

Install Git, Python 3.13 with venv, Node.js and npm. These commands use the vgc-bench revision in the [test manifest](../data/endgames/reg_ma_4teams_test/manifest.json) and build its Showdown submodule.

```bash
git clone https://github.com/cameronangliss/vgc-bench.git ../vgc-bench
git -C ../vgc-bench checkout d79f9532947ac114dce1dda2456a590afcd375b2
git -C ../vgc-bench submodule update --init --recursive
(cd ../vgc-bench/pokemon-showdown && npm install && npm run build)
python3.13 -m venv VGC_env
VGC_env/bin/python -m pip install ../vgc-bench matplotlib
```

Unpack the [datasets](data_extraction.md#existing-dataset) once. Keep `TEST_SET` beside the held-out JSONL file.

```bash
for dir in data/endgames/reg_ma_4teams data/endgames/reg_ma_4teams_test; do
    if [ ! -s "$dir/endgames.jsonl" ]; then
        gzip -dc "$dir/endgames.jsonl.gz" > "$dir/endgames.jsonl"
    fi
    wc -l "$dir/endgames.jsonl"
done
ls data/endgames/reg_ma_4teams_test/TEST_SET
```

Expect 20,005 development positions (18,994 training and 1,011 validation) and 2,002 held-out positions. The simulator starts automatically. The first BC game may download the opponent's weights.

</details>

```bash
source VGC_env/bin/activate
export VGC_BENCH_ROOT="${VGC_BENCH_ROOT:-$(realpath ../vgc-bench)}"
export PYTHONHASHSEED=0
PG=src/policy_gradient/run_experiment.py
DATA=data/endgames/reg_ma_4teams
mkdir -p runs
RUN=$(mktemp -d runs/pg-seed0-XXXXXX)
echo "$RUN"

# Train REINFORCE, then A2C, for 20,000 episodes each
python "$PG" --stage train --run_dir "$RUN" --episodes 20000 --workers 4 --seed 0

# Compare both policies and the five baselines on validation
python "$PG" --stage val --run_dir "$RUN" --eval-episodes 500

# Once the settings are final, run all 7 learners against 4 opponents on the held-out set
python "$PG" --stage test --run_dir "$RUN" --eval-episodes 500
```

- [`run_experiment.py`](../src/policy_gradient/run_experiment.py) uses a fresh run directory to protect earlier results. Keep the printed `RUN` path if you change terminals. Omit `--stage` to train both methods and run validation in one command.
- Each trainer saves `config.json` and `training.csv` next to its weights. A2C also saves `episodes.csv`. Reducing `--workers` saves memory and reduces the A2C batch size.
- Open `$RUN/test/head_to_head.png` for the full held-out heatmap. The same folder contains `outcomes.csv` with one row per attempted battle. In WSL, `explorer.exe "$(wslpath -w "$RUN/test")"` opens the test folder. Validation results stay in `$RUN/val/`.
- [`evaluate.py`](../src/policy_gradient/evaluate.py) uses the [shared battle loop and heatmap](../src/dqn/eval_matrix.py). The full comparison runs 7 learners × 4 opponents × 500 games. For a shorter comparison of REINFORCE and A2C (4,000 games), add `--models-only`.

<details>
<summary>Train individual policies or reuse saved weights</summary>

To train each method separately, replace the training command above with the two commands below. Use an empty `RUN` directory. [`main.py`](../src/dqn/main.py) defaults to DQN when you omit `--algorithm`.

```bash
python src/dqn/main.py --algorithm reinforce --data "$DATA" --run_dir "$RUN/reinforce" \
    --episodes 20000 --seed 0 --batch_episodes 16 --learning_rate 0.0003
python src/dqn/main.py --algorithm a2c --data "$DATA" --run_dir "$RUN/a2c" \
    --episodes 20000 --seed 0 --workers 4 --steps 8 --gae-lambda 0.95 --learning_rate 0.0003
```

For existing checkpoints, set the two paths below to your saved files. The original `actor_critic.pth` is the REINFORCE checkpoint. Both policies share a network layout, so either policy-gradient selector can load both files for `--play`.

```bash
REINFORCE="$RUN/reinforce/reinforce_with_baseline.pth"
A2C="$RUN/a2c/a2c.pth"

# Play against the original opponent of each validation position
python src/dqn/main.py --algorithm reinforce --play --data "$DATA" --split val --episodes 500 \
    --weights "$REINFORCE" "$A2C"

# Generate the full held-out heatmap in a fresh output directory
COMPARE=$(mktemp -d runs/pg-compare-XXXXXX)
python "$PG" --stage test --run_dir "$COMPARE" --eval-episodes 500 \
    --reinforce-weights "$REINFORCE" --a2c-weights "$A2C"
```

</details>

<details>
<summary>Include a trained DQN in the heatmap</summary>

Set `DQN` to your checkpoint. The evaluator detects joint and q(s, a) networks from the weights. Older `ac:` labels also work for policy-gradient checkpoints.

```bash
REINFORCE="$RUN/reinforce/reinforce_with_baseline.pth"
A2C="$RUN/a2c/a2c.pth"
DQN=runs/dqn/final_weights.pth
OUT=$(mktemp -d runs/pg-vs-dqn-XXXXXX)
python src/policy_gradient/evaluate.py --data "$DATA" --split val --episodes 500 \
    --learners "reinforce:$REINFORCE" "a2c:$A2C" "$DQN" bc sh mbp random random_policy \
    --opponents bc sh mbp random --label "reinforce:$REINFORCE=REINFORCE + baseline" \
    --label "a2c:$A2C=A2C" --label "$(realpath --relative-to=. "$DQN")=DQN" \
    --outcomes "$OUT/outcomes.csv" --figure "$OUT/head_to_head.png"
```

</details>

<details>
<summary>Redraw the full test heatmap from saved outcomes</summary>

[`plot_results.py`](../src/policy_gradient/plot_results.py) checks that the learners faced the same trial schedule. The first command uses the [14,000 held-out games](results/policy_gradient_test.csv) saved in the repository. With the project environment active and `VGC_BENCH_ROOT` set, you can run it without unpacking the datasets, training models or playing battles.

```bash
python src/policy_gradient/plot_results.py --split test --outcomes docs/results/policy_gradient_test.csv \
    --figure runs/policy_gradient_test.png

# Redraw the test figure from your own run
python src/policy_gradient/plot_results.py --split test --outcomes "$RUN/test/outcomes.csv" \
    --figure "$RUN/test/redrawn.png"
```

</details>

## Results

The heatmap compares **7 policies on the held-out test set**. Rows show the policy on the learner's side. Columns show the 4 vgc-bench opponents. Each cell reports the win rate over the same 500 trials, and **Mean** averages the 4 win rates.

![Held-out win rates for REINFORCE, A2C and five baselines against four vgc-bench opponents](figures/policy_gradient_test.png)

The 5 baseline rows are the 4 vgc-bench agents and a policy that samples uniformly from legal joint actions. **BC** is the vgc-bench expert. The [BC clone](behaviour_cloning.md) has separate weights.

| Held-out opponent | REINFORCE with baseline | A2C |
|---|---:|---:|
| BC | 193/500 (38.6%) | 220/500 (44.0%) |
| SimpleHeuristics | 209/500 (41.8%) | 220/500 (44.0%) |
| MaxBasePower | 262/500 (52.4%) | 272/500 (54.4%) |
| Random | 355/500 (71.0%) | 385/500 (77.0%) |
| **All four** | **1,019/2,000 (50.95%)** | **1,097/2,000 (54.85%)** |

- **A2C ranked third and REINFORCE fourth** in this evaluation. Both finished behind BC (58.15%) and SimpleHeuristics (58.05%) and ahead of MaxBasePower (49.35%).
- **A2C won 78 more held-out games than REINFORCE** (+3.90 percentage points). Its largest gains were against Random (+6.0 points) and BC (+5.4 points).
- Both policies won fewer than half their games against BC and SimpleHeuristics.
- On validation, REINFORCE led A2C (55.45% vs 53.80%). The ranking reversed on the held-out set. We evaluated one checkpoint per method, so the results do not establish which method performs better across training seeds.

<details>
<summary>Held-out positions, checkpoints and uncertainty</summary>

- The 2,002 held-out positions came from fresh battles with the same 4 teams. We found no overlap with the 20,005 development records when comparing replay logs and saved-state hashes.
- Reset seeds 1–500 sampled 447 distinct positions with replacement. Every pairing used the same position and learner side for each seed. The evaluator counts ties and turn-limit truncations as non-wins and excludes simulator errors.
- We kept the 4,000 recorded games for the two trained policies and ran 10,000 games for the 5 baselines on the same test schedule. All [14,000 games](results/policy_gradient_test.csv) ended in a win or loss. Each restored starting state matched its saved checksum.
- The paired bootstrap gave a 95% interval of +1.3 to +6.5 percentage points for A2C's advantage over REINFORCE. We resampled the 447 record IDs with replacement 20,000 times (NumPy seed 2026), keeping all trials of each position together across learners and opponents.
- The SHA-256 prefixes of the evaluated checkpoints are `9cba43af41f8` (REINFORCE) and `86596f81ecbd` (A2C). Retraining and stochastic opponent decisions can change the scores.

</details>

## AI / Assignment Usage

- We used AI to help debug both trainers, integrate them with the shared evaluator and other implementations, and format and polish the documentation.
