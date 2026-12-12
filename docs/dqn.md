# DQN

We train a DQN online in the [endgame env](endgame_env.md), against the agent that originally played the other side of each checkpoint.

**Best model:** q(s, a) Double DQN. On the held-out test set, run 7 (slower ε decay, picked on validation) wins **51.5%** head-to-head across the 4 vgc-bench opponents and run 6 wins 52.8%, a tie within noise. Both are above MaxBasePower (48.7%), but below SimpleHeuristics (57.4%) and BC (56.9%).

## Method

### TD(0) bootstrapping

Each transition (s, a, r, s') from the replay buffer is trained toward a one-step TD(0) target: the immediate reward plus the discounted value of the next state, estimated by the network itself. 

- **DQN:** `y = r + γ · max_a' Q_target(s', a')`
- **Double DQN** (`--double_dqn`): the online net picks the next action and the target net scores it, `y = r + γ · Q_target(s', argmax_a' Q_online(s', a'))`. 

### Network

The input is the state from the [endgame env](endgame_env.md).

- **Joint DQN (default):** an MLP, input → 512 → 256 → 625, with ReLU, giving one Q-value per joint action (1.6M params). Illegal actions are masked out before the argmax.
- **q(s, a) (`--qsa`):** the action is an input too. The first layer is `Linear(state, 512) + Linear(action, 512)`, followed by ReLU → 256 → ReLU → 1 (1.5M params). Only legal actions are ever scored.

### Hyperparameters

Defaults in `src/dqn/Hyperparameters.py`. The best model (run 7, tuned on validation set) has:

| hyperparameter | value |
|---|---|
| episodes | 20,000 (about 2.9 decisions each) |
| optimizer | Adam, learning rate 5e-4 |
| discount γ | 0.99 |
| batch size | 64 |
| replay buffer | 20,000 transitions |
| learning starts | after 1,000 transitions, then one SGD step per env step |
| target network sync | every 500 env steps |
| ε-greedy | starts at 0.99, × 0.9997 per episode (run 7: 0.99977), floor 0.01 |
| gradient clipping | max norm 2.0 |
| reward | +1 win, −1 loss (sparse) |
| embedding dim | 16 |
| seed | 0 (run 7: 1) |

## How to run

Q-network variants (pass the same flag to `--play` and `eval_matrix.py`):

- default: one output per joint action (625), with illegal actions masked.
- `--per_mon`: one Q head per Pokémon (2 × 25 outputs).
- `--qsa`: a q(s, a) network. The action is an input, and only legal actions are scored.

Other flags: `--double_dqn`, `--hp_shaping λ` for dense reward of hp.

```bash
# train the best configuration, ~40 min on 1 CPU core
python src/dqn/main.py --data <DATA_DIR> --qsa --double_dqn --seed 1 --epsilon_decay 0.99977 --run_dir <RUN_DIR>

# evaluate checkpoints greedily on 500 validation endgames (for choosing checkpoints and settings)
python src/dqn/main.py --play --qsa --data <DATA_DIR> --run_dir <RUN_DIR> --weights <RUN_DIR>/final_weights.pth

# head-to-head: every policy vs every opponent on 500 endgames of the held-out test set (final numbers only)
python src/dqn/eval_matrix.py --qsa --data <TEST_DIR> --split test \
    --learners <RUN_DIR>/final_weights.pth random_policy random mbp sh bc \
    --figure docs/figures/head_to_head_reg_ma_4teams.png
```

## Results

In the head-to-head eval, each policy's final weights play the same 500 endgames of the held-out test set against each fixed opponent. Each cell is ±~2.2 pp, so treat differences under about 4 pp as noise.

- **Splits.** The training data has a train split and a 5% validation split, chosen by a hash of the checkpoint id (1,011 of 20,005). All of the run-to-run choices were made on validation, so its numbers are optimistic. The test set is a separate collection of 2,002 endgames with another seed (same 4 teams, fresh battles, no overlap). It was only used for this figure. The old validation figure is in git history.
- **Validation vs test.** Most rows are lower on test, by up to 7 pp. That includes the untuned vgc-bench agents (BC −6.8 pp, SimpleHeuristics −2.3 pp), so much of the drop comes from a harder draw of positions, not from overfitting. The validation pick dropped the most of the q(s, a) runs: run 7 lost 5.8 pp, while run 6 lost 0.3 pp. Run 7 led run 6 by 4.2 pp on validation and trails it by 1.3 pp on test. That is what choosing on validation does to a close comparison.

![Head-to-head win rate](figures/head_to_head_reg_ma_4teams.png)

- DQN, Double DQN, HP shaping and per-mon heads all converge to a similar policy as MaxBasePower.

- The q(s,a) network improved it (0.52–0.53 on test vs 0.45–0.50 for the joint-action DQNs), as the model can now see the move as an embedding and does not need to waste capacity learning how to map the move to an arbitrary index from 0-625. It is above MaxBasePower but still about 5 pp below SimpleHeuristics and BC.

### Run 7 (the validation pick): training curves

The moving-average reward rises from about −0.5 to about 0 and levels off after about 13k episodes. TD loss stays small throughout.

![Run 7 reward vs episode](figures/dqn_reg_ma_4teams_ddqn_qsa_seed1_eps/Reward_vs_Episode.png)

![Run 7 loss](figures/dqn_reg_ma_4teams_ddqn_qsa_seed1_eps/Learning_Curve.png)

## AI / Assignment Usage:

- Majority of DQN implementation was borrowed from tutorial/assignments

- AI was used to help polish documentation and create the nice plots.