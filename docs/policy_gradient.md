# Policy gradient methods (`src/policy_gradient/`)

We train REINFORCE with a learned baseline and synchronous Advantage Actor-Critic (A2C) from scratch in the [endgame env](endgame_env.md). Each episode starts from a saved 2v2 position against the original opponent.

**A2C won 54.85%** of its held-out games across the 4 vgc-bench opponents, compared with **50.95% for REINFORCE**.

## Method

### Network and updates

Both methods use the [joint DQN](dqn.md) encoder. [`PolicyValueNetwork`](../src/dqn/Agent.py) has two shared ReLU layers (512 → 256) and outputs 625 joint-action logits and one state value $V(s_t)$. We mask illegal actions, sample during training and choose the highest-scoring legal action during evaluation.

The two methods differ in how they estimate the advantage $\hat{A}_t$ and the value target $y_t$.

- **[REINFORCE with a learned baseline](../src/policy_gradient/reinforce_with_baseline.py)** collects 16 episodes per update. We compute the discounted return $G_t$ backwards through each episode and use $y_t = G_t$ and $\hat{A}_t = G_t - V(s_t)$. We bootstrap only if the 30-turn limit cuts a battle short.
- **[A2C](../src/policy_gradient/a2c.py)** collects up to 8 decisions from each of 4 parallel workers before one shared update. Generalized advantage estimation (GAE) combines TD errors $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$ within each rollout. We use $y_t = V(s_t) + \hat{A}_t$ and bootstrap from the last state of unfinished battles.

Both trainers average the [same loss](../src/policy_gradient/policy_value.py) over the decisions in each batch. The policy term treats the advantage as a constant. The squared error trains the value estimate, and the entropy bonus encourages exploration.

```math
L = \mathbb{E}_t\left[-\log \pi(a_t \mid s_t)\,\mathrm{stopgrad}(\hat{A}_t) + c_V \bigl(y_t - V(s_t)\bigr)^2 - c_H H\bigl(\pi(\cdot \mid s_t)\bigr)\right]
```

### Hyperparameters

Defaults in [`Hyperparameters.py`](../src/dqn/Hyperparameters.py).

| hyperparameter | value |
|---|---|
| episodes | 20,000 per method, seed 0 |
| reward | +1 win, −1 loss, 0 otherwise, HP shaping off |
| optimizer | Adam, learning rate 3e-4, max gradient norm 0.5 |
| discount γ | 0.99 during training, undiscounted win rate for evaluation |
| loss coefficients | value $c_V = 0.5$, entropy $c_H = 0.01$ |
| A2C trace decay λ | 0.95 |

## How to run

[Unpack the data](data_extraction.md#existing-dataset) in both `data/endgames/reg_ma_4teams/` and `data/endgames/reg_ma_4teams_test/`. Keep `TEST_SET` in the test folder. Run these Bash commands from the repository root with the DQN environment active and `VGC_BENCH_ROOT` set.

```bash
PG=src/policy_gradient/run_experiment.py
RUN=runs/pg-seed0

# Train both policies in a fresh directory, then compare them on validation
python "$PG" --run_dir "$RUN" --episodes 20000 --workers 4 --seed 0 --eval-episodes 500

# Evaluate the frozen policies and all 5 baselines on the held-out set
python "$PG" --stage test --run_dir "$RUN" --eval-episodes 500
```

- Use `--stage train` or `--stage val` to run either step separately. For a single method, use [`main.py`](../src/dqn/main.py) with `--algorithm reinforce` or `--algorithm a2c`.
- Each evaluation writes `head_to_head.png` and `outcomes.csv` under `$RUN/val/` or `$RUN/test/`. Add `--models-only` to omit the baseline rows.

You can also redraw the test heatmap directly from the [saved outcomes](results/policy_gradient_test.csv).

```bash
python src/policy_gradient/plot_results.py --split test --outcomes docs/results/policy_gradient_test.csv \
    --figure runs/policy_gradient_test.png
```

## Results

All 7 policies played the same 500 held-out trials per opponent (14,000 games total). BC is the vgc-bench expert. The random legal-action baseline samples uniformly from the learner's legal joint actions.

| Held-out opponent | REINFORCE with baseline | A2C |
|---|---:|---:|
| BC | 193/500 (38.6%) | 220/500 (44.0%) |
| SimpleHeuristics | 209/500 (41.8%) | 220/500 (44.0%) |
| MaxBasePower | 262/500 (52.4%) | 272/500 (54.4%) |
| Random | 355/500 (71.0%) | 385/500 (77.0%) |
| **All four** | **1,019/2,000 (50.95%)** | **1,097/2,000 (54.85%)** |

![Held-out win rates for REINFORCE, A2C and five baselines](figures/policy_gradient_test.png)

- A2C ranked third and REINFORCE fourth, behind BC and SimpleHeuristics and ahead of MaxBasePower.
- A2C won 78 more games (+3.90 percentage points). Its largest gains were against Random (+6.0 points) and BC (+5.4 points).
- REINFORCE led on validation (55.45% vs 53.80%). With one training seed per method, the ranking may change across runs.

## AI / Assignment Usage

- We used AI to help debug the trainers, integrate them with the project evaluator and edit the documentation.
