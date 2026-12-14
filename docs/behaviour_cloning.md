# Behaviour cloning (`src/bc/`)

We copy the moves of a vgc-bench expert with supervised learning, in the same [endgame env](endgame_env.md) and with the same network as the [DQN](dqn.md).

**Best model:** the clone of BC trained on won episodes only. On the held-out test set it wins **61.6%** head-to-head across the 4 vgc-bench opponents, above BC itself (58.4%), SimpleHeuristics (58.1%) and the best DQN (51.5%). It is the start point of [BC + PPO self-play](bc_selfplay.md), which improves on it.

## Method

### Demonstrations (`collect_demos.py`)

- The expert plays the learner side of the **train** endgames, against the agent that originally played the other side (the same setup as DQN training).
- At each decision we save the state (2,170 floats), the expert's joint action (0–624) and the legal-action mask, plus the outcome of the episode so we can keep only the won episodes.
- The expert's order is mapped to a joint action with `DoublesEnv.order_to_action`. A check decodes each label again and compares it with the order: 0 mismatches in all of the data.

| Expert | Decisions (60,000 episodes) | Expert win rate | Decisions in won episodes |
|---|---:|---:|---:|
| BC (vgc-bench) | 147,299 | 0.551 | 79,125 |
| SimpleHeuristics | 124,236 | 0.537 | 66,895 |

### Training (`train_bc.py`)

- **Network:** the joint DQN network (input → 512 → 256 → 625). The 625 outputs are logits, not Q-values, and the policy takes the legal action with the highest logit. `--qsa` trains the q(s, a) network instead.
- **Loss:** cross-entropy over the legal actions only (illegal logits are set to −1e9).
- **Early stopping:** 10% of the episodes (not decisions) are held out, and the epoch with the lowest held-out loss is saved as `final_weights.pth`.
- The weights are in the DQN format, so `main.py --play`, `eval_matrix.py` and the planner load a clone like any DQN.

| hyperparameter | value |
|---|---|
| demos | 60,000 train episodes per expert |
| optimizer | Adam, learning rate 5e-4, weight decay 1e-5 |
| batch size | 256 |
| epochs | 30, best epoch kept |

## How to run

```bash
# all stages: collect demos (2 experts x 60k episodes), train 4 clones, evaluate on 500 validation endgames
bash src/bc/run_bc_experiment.sh <DATA_DIR> <OUT_DIR>

# one stage only: collect | train | eval. QSA=1 trains q(s, a) clones instead
bash src/bc/run_bc_experiment.sh <DATA_DIR> <OUT_DIR> train

# a single clone
python src/bc/collect_demos.py --data <DATA_DIR> --expert bc --episodes 60000 --workers 10 --out_dir <OUT_DIR>/demos_bc
python src/bc/train_bc.py --demos <OUT_DIR>/demos_bc --run_dir <OUT_DIR>/bc_bc_wins --only_wins

# held-out test set (final numbers only): unzip it with its TEST_SET marker, then run the 4 clones and the vgc-bench agents
mkdir -p <TEST_DIR> && touch <TEST_DIR>/TEST_SET
gunzip -c data/endgames/reg_ma_4teams_test/endgames.jsonl.gz > <TEST_DIR>/endgames.jsonl
python src/dqn/eval_matrix.py --data <TEST_DIR> --split test \
    --learners <OUT_DIR>/bc_bc_wins/final_weights.pth <OUT_DIR>/bc_bc/final_weights.pth <OUT_DIR>/bc_sh/final_weights.pth <OUT_DIR>/bc_sh_wins/final_weights.pth bc sh mbp random random_policy \
    --figure docs/figures/bc_reg_ma_4teams/head_to_head_bc_test.png
```

- `EPISODES`, `WORKERS` and `EVAL_EPISODES` change the defaults (60000, 10, 500).
- **Time** (WSL2, 16 cores): collection 470 s (BC) and 283 s (SH) with 10 workers, about 35 s to train each clone on a GPU, about 3 min for the eval. The test eval takes about 75 s per learner (we ran one process per learner in parallel).

## Results

Validation (500 endgames per opponent) was used to compare the clones. Then the 4 clones and the vgc-bench agents played the same 500 endgames of the held-out test set against each opponent, in one eval run.

| Clone | Val accuracy | Mean win rate (val) | Mean win rate (test) |
|---|---:|---:|---:|
| BC, won episodes only | 0.405 | **0.650** | **0.616** |
| BC, all episodes | 0.408 | 0.638 | 0.589 |
| SH, won episodes only | 0.968 | 0.612 | 0.577 |
| SH, all episodes | 0.983 | 0.592 | 0.581 |
| *BC (vgc-bench)* | | 0.626 | 0.584 |
| *SimpleHeuristics* | | 0.595 | 0.581 |
| *MaxBasePower* | | | 0.495 |

![Head-to-head win rate with the BC clones (test)](figures/bc_reg_ma_4teams/head_to_head_bc_test.png)

- Every clone beats every DQN by a wide margin (DQNs are at 0.45–0.53 on test).
- Like the other rows in [dqn.md](dqn.md), the clones are 1–5 pp lower on test than on validation, about as much as the vgc-bench agents (1–4 pp).
- The vgc-bench rows are 0.7–1.5 pp higher than in [dqn.md](dqn.md). The battles have random damage rolls and BC samples its moves, so two runs on the same endgames differ by about this much.
- Each clone plays at about the level of its expert. A clone can't learn much more than its expert shows it, so the expert sets the limit of BC.
- SimpleHeuristics is deterministic, so its clone copies it almost exactly (98% accuracy). The BC agent samples its moves, so no model can predict them every time and accuracy stays at about 41%. The clone of BC still plays as well as BC or slightly better, likely because it takes the argmax instead of sampling.
- Training on won episodes only gives +1–2 pp on validation. On test it gives +2.7 pp for the clone of BC and −0.4 pp for the clone of SH. Both are near the noise (about ±1.1 pp for a mean over 2,000 games).
- The clone of BC (wins only) is the best clone on both splits, and the only one clearly above its expert on test (+3.2 pp).
- The q(s, a) network gives the same results within the noise (0.663 for BC wins only, 0.633 for BC on validation).

## BC clone → Double DQN

Since a clone has the DQN format, we tried it as the warm start of a Double DQN, to see if TD learning can add skill on top of the expert's moves.

- **Problem: logits are not Q-values.** Their scale and offset are arbitrary (MSE 4.76 to the real returns; a constant guess gives 0.97). A TD update only moves the action that was taken, so the greedy action gets pulled into [−1, 1] and another action with a high logit takes over. The clone's policy breaks.
- **Q calibration (`calibrate_q.py`):** before the DQN, the clone is trained offline on its own demos toward the discounted return of each demo episode, plus a DQfD large-margin loss (Hester et al. 2018) that keeps its greedy action. After 20 epochs the MSE is 0.69 and the greedy action matches the clone in 90% of states.
- **Demo margin loss (`--demo_lambda`):** the same margin loss on the demos, added to the TD loss during DQN training.

| Run (20,000 episodes, Double DQN) | Start | Mean win rate (val), episode 0 → 20,000 |
|---|---|---:|
| A: scratch | random weights | – → 0.508 |
| B: naive | raw clone, lr 1e-4, ε 0.1 → 0.01 | 0.638 → 0.581 |
| C: calibrated | Q-calibrated clone, as B | 0.653 → 0.566 |
| D: calibrated + demo loss | as C, plus margin loss (λ = 1, margin 0.1) | 0.653 → **0.652** |

On the test set, run D gets 0.577, about the same as the clone of BC (0.589).

![Greedy win rate versus training episode](figures/bc_reg_ma_4teams/dqn_eval_progress.png)

```bash
# calibrate, train runs A-D, evaluate (needs demos_bc and bc_bc from run_bc_experiment.sh)
bash src/bc/run_bc_dqn.sh <DATA_DIR> <OUT_DIR>
```

- `main.py` options for these runs: `--init_weights`, `--learning_rate`, `--epsilon_start`, `--demo_dir`, `--demo_label_weights`, `--demo_lambda`, `--demo_margin` (joint network only). The defaults change nothing.
- **The BC start helps a lot:** all warm starts end at 0.57–0.65, against 0.51 from scratch.
- **But the DQN never improves on the clone.** B and C lose 6–9 pp, half of it in the first 2,000 episodes. D only holds its start level, since the margin loss keeps it near the clone.
- Likely causes: sparse reward over about 2.7 decisions per episode, very noisy returns (damage rolls, crits, speed ties), and only about 50,000 transitions for 625 actions, so most actions are never tried and their Q-values stay unreliable.
- This is why the next step is a policy-gradient method that starts directly from the clone's policy and needs no Q-values: [BC + PPO self-play](bc_selfplay.md).

## AI / Assignment Usage:

- AI was used to format the documents and refactor the code to make them more organized
