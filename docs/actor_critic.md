# Actor-critic and synchronous A2C

We trained two on-policy agents to choose a joint move for both active Pokémon. Each battle starts from a saved 2v2 position. During training, the opponent is the agent that originally played the other side of that checkpoint.

## Held-out results

Each learner played 500 games against each of the four opponents. The table gives wins and learner-side win rates.

| Opponent | Episodic actor-critic | Synchronous A2C |
| --- | ---: | ---: |
| Behaviour Cloning | 193/500 (38.6%) | 220/500 (44.0%) |
| SimpleHeuristics | 209/500 (41.8%) | 220/500 (44.0%) |
| MaxBasePower | 262/500 (52.4%) | 272/500 (54.4%) |
| Random | 355/500 (71.0%) | 385/500 (77.0%) |
| **All four** | **1,019/2,000 (50.95%)** | **1,097/2,000 (54.85%)** |

A2C won 78 more games on the same schedule, a gain of 3.90 percentage points. A paired bootstrap over starting positions gave a 95% interval of +1.3 to +6.5 points. We evaluated one frozen checkpoint per method, so the interval describes variation across test positions for these two policies.

![Held-out win rates for A2C and episodic actor-critic against the four opponents](figures/actor_critic_test.png)

The test collection contains 2,002 positions from fresh battles with the same four teams. We checked its replay logs and saved-state hashes against all 20,005 development records and found zero overlaps. Reset seeds 1–500 sampled with replacement, giving 447 distinct positions. Every pairing used the same position and learner side for each seed. All 4,000 games finished in a win or loss, and every restored starting state matched its saved checksum. The individual outcomes include the reset seed, record ID and side for each game. [Battle results (CSV)](results/actor_critic_test.csv)

## Method

Both agents use the same network. The input is the 2,170-value observation from the endgame environment. We embed ability, item and move IDs and pass those embeddings and the remaining features through two ReLU layers of widths 512 and 256. The output gives 625 joint-action logits and a scalar state value. During training the actor samples from the legal actions. During evaluation it picks the legal action with the highest logit. [Environment and action encoding](endgame_env.md)

| | Episodic actor-critic | Synchronous A2C |
| --- | --- | --- |
| Data per update | Collect 16 completed battles in one environment. | Four CPU workers each collect up to eight decisions with the same policy, then the learner makes one update. |
| Actor advantage | Discounted return minus the critic's state value. | Generalized advantage estimation (GAE) with λ = 0.95, computed within each worker's rollout. |
| Critic target | Discounted return. | Value estimate plus the GAE advantage. |

Both use a discount of 0.99, Adam with a learning rate of 0.0003, a squared value-loss weight of 0.5, an entropy bonus of 0.01 and gradient clipping at norm 0.5. A finished battle has zero future value. At the 30-turn limit, both trainers bootstrap from the critic's estimate of the final state.

## Training and evaluation

Run from the repository root in the project Python environment with `VGC_BENCH_ROOT` pointing to the vgc-bench checkout. Unpack both archives once. Keeping the test JSONL beside its tracked `TEST_SET` marker lets the evaluator recognise the held-out folder. [Data setup](data_extraction.md)

```bash
DATA=data/endgames/reg_ma_4teams
TEST=data/endgames/reg_ma_4teams_test
gzip -dk "$DATA/endgames.jsonl.gz" "$TEST/endgames.jsonl.gz"
```

Train on the development corpus. Both trainers use its hashed training split and reserve about 5% for validation. These commands use 20,000 completed episodes and seed 0. Each run writes its weights and a `training.csv` log. A2C also writes per-episode rewards to `episodes.csv`.

```bash
python src/dqn/actor_critic.py --data "$DATA" --episodes 20000 --seed 0 \
    --batch_episodes 16 --run_dir runs/ac0
python src/dqn/a2c.py --data "$DATA" --episodes 20000 --seed 0 \
    --workers 4 --steps 8 --gae-lambda 0.95 --run_dir runs/a2c0
```

To compare settings during development, use the validation split. If you already have trained checkpoints, set `AC` and `A2C` to their paths and start here. Both weight files use the evaluator's `ac:` prefix. The files used for the table have SHA-256 prefixes `9cba43af41f8` (actor-critic) and `86596f81ecbd` (A2C).

```bash
AC=runs/ac0/actor_critic.pth
A2C=runs/a2c0/a2c.pth
python src/dqn/eval_matrix.py --data "$DATA" --split val --episodes 500 \
    --learners "ac:$AC" "ac:$A2C" --opponents bc sh mbp random
```

For final reporting, evaluate the frozen weights on the full marked test folder. The command creates a new output directory for the heatmap and one CSV row per battle. The reset schedule is reproducible. Opponents can sample moves, so win totals can vary between runs.

```bash
mkdir -p runs
OUT=$(mktemp -d runs/ac-test-XXXXXX)
python src/dqn/eval_matrix.py --data "$TEST" --split test --episodes 500 \
    --learners "ac:$AC" "ac:$A2C" --opponents bc sh mbp random \
    --label "ac:$AC=Actor-critic" --label "ac:$A2C=A2C" \
    --outcomes "$OUT/outcomes.csv" --figure "$OUT/win_rates.png"
```

## AI usage

We used AI assistance to implement the two trainers, integrate them with the project evaluator, check the held-out results and prepare the figure and documentation.
