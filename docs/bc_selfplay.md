# BC + PPO self-play (BCSP, `src/selfplay/`)

We start from the [BC clone](behaviour_cloning.md) of the vgc-bench BC agent and fine-tune it with PPO in the [endgame env](endgame_env.md), against itself, its older snapshots and the vgc-bench agents. This is the endgame version of the vgc-bench BCSP agent (BC + self-play).

**Best model:** `sp_pool` (opponent pool, 500k episodes). On validation it wins **70.6%** across the 4 vgc-bench opponents, +6.8 pp over its start clone, and 64.2% on the held-out test set (+5.8 pp). The q(s, a) version (`sp_pool_qsa`, 200k episodes) is the same on validation (70.6%) and is the prior of the [world-model planner](world_model_planning.md), 64.7% on test.

## Method (`train_selfplay.py`)

- **Policy:** the clone network itself. Its logits give a softmax over the legal actions. PPO needs no Q-values, so the logit problem of [BC → DQN](behaviour_cloning.md#bc-clone--double-dqn) does not occur.
- **Value network:** a copy of the clone's layers with a new 1-output head (`QSAValue` for q(s, a)). It is pre-trained for 3 epochs on the discounted returns of the BC demos (MSE 0.52; a constant guess gives 0.97), and the first 2 iterations update only the value net.
- **Rollouts:** CPU worker processes, each with its own `EndgameEnv` on the train endgames, play the current policy with sampled actions.
- **Opponents:** each episode draws an opponent from a mix:
    - `self`: the current policy
    - `past`: a random older snapshot (one every 10 iterations; the first one is the clone)
    - `bc`, `sh`, `mbp`, `random`: the vgc-bench agents; `orig`: the agent of the original battle
- **Opponent player** (`src/endgame_env/net_player.py`): plays a `.pth` policy with the same encoding, mask and action decoding as the env learner. The clone vs itself gives exactly 0.500 (150–150). `eval_matrix.py` also takes a `.pth` as an opponent this way.
- **KL penalty (optional, `--kl_coef`):** adds KL(π ‖ π_clone) over the legal actions, to keep the policy near the clone.

| hyperparameter | value |
|---|---|
| episodes | 500,000, 2,048 per iteration (about 5,400 decisions) |
| PPO | clip 0.2, 4 epochs, minibatch 512, entropy bonus 0.001 |
| GAE | γ 0.99, λ 0.95 |
| optimizer | Adam, learning rate 1e-4 (policy and value) |
| gradient clipping | max norm 0.5 |
| snapshots for `past` | every 10 iterations |

## How to run

```bash
# the 4 runs below one after the other, then their eval (needs demos_bc and bc_bc from run_bc_experiment.sh)
bash src/selfplay/run_selfplay.sh <DATA_DIR> <OUT_DIR>
# q(s, a) version of sp_pool only, from the q(s, a) clone (QSA=1 run_bc_experiment.sh)
QSA=1 RUNS=sp_pool WORKERS=4 THREADS=8 bash src/selfplay/run_selfplay.sh <DATA_DIR> <OUT_DIR>

# a single run
python src/selfplay/train_selfplay.py --data <DATA_DIR> --init_weights <OUT_DIR>/bc_bc/final_weights.pth --run_dir <OUT_DIR>/sp_pool \
    --opponents self=0.4,past=0.3,bc=0.15,sh=0.15 --lr 1e-4 --value_demos <OUT_DIR>/demos_bc --workers 10
```

- **Time:** about 40 min per joint run of 500k episodes with 13 workers (about 210 episodes/s). The GPU is not needed: the sim sets the speed, and a joint update takes about 1.5 s per iteration. The q(s, a) update is about 40× slower (60–80 s per iteration), since every legal pair is scored separately.
- **Memory:** each worker needs about 0.9 GB (Python + the Node sim). Don't use more than 10 workers on a 16 GB machine.

## Results

Each checkpoint plays the same 500 validation endgames per opponent, greedy. The noise of a 4-opponent mean is about ±1.1 pp.

| Run | Opponent mix | KL | 0 (clone) | 100k | 250k | 500k | Test |
|---|---|---:|---:|---:|---:|---:|---:|
| `sp_pool` | 40% self, 30% past, 15% BC, 15% SH | 0 | 0.638 | 0.699 | 0.701 | **0.706** | 0.642 |
| `sp_self_kl` | 100% self | 0.1 | 0.638 | 0.679 | 0.690 | 0.704 | 0.664 |
| `sp_pool_kl` | as `sp_pool` | 0.1 | 0.638 | 0.688 | 0.689 | 0.697 (400k) | |
| `sp_self` | 100% self | 0 | 0.638 | 0.664 | 0.685 | 0.693 | |
| `sp_pool_qsa` | as `sp_pool`, q(s, a) | 0 | 0.633 | 0.691 | 0.706 (200k) | | 0.647 |

![Greedy win rate of the self-play runs versus training episode](figures/bc_reg_ma_4teams/sp_eval_progress.png)

![Head-to-head win rate with the self-play policies (validation)](figures/bc_reg_ma_4teams/head_to_head_selfplay.png)

- **Self-play improves the clone,** by +5.5 to +6.8 pp on validation. It is the first method in this project that beats the clone. The gain is against all 4 agents and largest against SH and MBP, and each final policy wins 57–58% against its own start clone.
- **The 4 variants end within the noise of each other.** The pool learns fastest (0.699 at 100k vs 0.664 for pure self-play), and most of the gain comes in the first 100k–250k episodes.
- **On test** the gain holds: +5.8 pp (`sp_pool`) and +8.0 pp (`sp_self_kl`) over the clone of BC (0.584). `sp_self_kl` is above `sp_pool` there, but the 2.2 pp gap is not significant (about 1.5 standard errors), so we keep the validation pick.
- **Pure self-play did not collapse.** The KL penalty keeps the policy closer to the clone (KL 0.33 vs 1.36) with more entropy, but does not change the final win rate.
- **Why PPO works where the DQN failed:** it changes the policy directly with a clipped step, so the Q-value scale doesn't matter, and parallel workers allow 25× more episodes (500k vs 20k) in about the same time.
- **q(s, a):** `sp_pool_qsa` matches the joint `sp_pool` (0.706 at 200k on validation). The run stopped at 244k episodes because the machine ran out of memory, so its 500k result is unknown. Its 200k checkpoint is the BCSP prior of the planner.

![Greedy win rate of sp_pool_qsa versus training episode](figures/bc_qsa_reg_ma_4teams/sp_eval_progress_qsa.png)

## How good can a policy be? (`max_win_rate.py`, `search_eval.py`)

Some endgames are lost from the start, so we estimated how much room is left above BCSP. Both scripts use the same 500 validation (endgame, side) pairs per opponent as `eval_matrix.py`.

- **Unwinnable endgames (`max_win_rate.py`):** for each pair, 200 games with fresh dice and 4 learner modes (`sp_pool` greedy, sampled at T = 1 and T = 2, uniform random). A pair is unwinnable if all 200 games are lost (win probability below about 2%). Only **2.7%** are (14 vs BC, 31 vs SH, 9 vs MBP, 0 vs Random). The best of the 4 modes per pair gets 0.713, barely above `sp_pool` greedy (0.702).
- **Search player (`search_eval.py`):** at each decision, the top 8 candidates of `sp_pool` are played out in 128 copies of the battle with fresh dice (successive halving), with `sp_pool` greedy for the rest of the game, and the best one is played. The copies are made by replaying the battle's input log in a new sim, reseeded.

| Opponent | `sp_pool` greedy | Search player | Difference |
|---|---:|---:|---:|
| BC | 0.616 | 0.710 | +0.094 |
| SH | 0.644 | 0.780 | +0.136 |
| MBP | 0.704 | 0.814 | +0.110 |
| Random | 0.860 | 0.886 | +0.026 |
| **Mean** | **0.706** | **0.797** | **+0.091** |

- The search does not know the future dice, so it is a real policy, and the best possible win rate on validation is at least about 0.78 (0.797 minus the noise).
- Inside its copies, the opponent is the real opponent agent, so the search knows the opponent's policy exactly. This is the best case for any opponent model. The [world-model planner](world_model_planning.md) has to model the opponent instead, and gets 0.739 on test with the mixture, so there is still some room left for better opponent modelling.

```bash
python src/selfplay/max_win_rate.py --data <DATA_DIR> --policy <OUT_DIR>/sp_pool/final_weights.pth --out <OUT_DIR>/max_win_rate.npz   # about 31 min, 10 workers
python src/selfplay/search_eval.py --data <DATA_DIR> --policy <OUT_DIR>/sp_pool/final_weights.pth --top_k 8 --budget 128 \
    --episodes 1 500 --out <OUT_DIR>/search.npz                                                                                # about 42 min, 10 workers
```

## AI / Assignment Usage:

- AI was used to format the documents and refactor the code to make them more organized
