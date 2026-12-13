# World-model planning from a BCSP prior (`src/planning/`)

## Idea

- The endgame MDP is fully known except for the opponent's policy:
    - The Showdown sim is the dynamics model. It is stochastic: damage rolls, crits, accuracy and secondary effects.
    - A learned policy is the model of the opponent: the BCSP policy itself, or a Bayesian mixture of agents (`--mixture`).
    - The sim and the opponent model together make a world model.
- At each real decision, the planner:
    1. starts from a prior (BCSP),
    2. plays candidate first actions in copies of the sim against the opponent model, with fresh dice,
    3. updates the prior with the returns, in the style of MPPI.
- This is what a player does: think about what the other player will probably do, and pick the move that works best against it.

## Idea 2: mixture of experts & belief state (`--mixture`)

- Instead of a static opponent model (e.g. BCSP, our best agent), keep a belief over a mixture of agents and update it as the opponent plays. This is similar to the idea in RefPlan (https://arxiv.org/abs/2506.06261).
- Initialize the belief over the agents, e.g. 50% BCSP, 20% SH, etc.
- Smooth each agent's action probabilities with a hyperparameter ε, so a surprising move can't send an agent's weight to 0.
- After each real opponent move, update the weight of each agent with Bayes' rule and renormalize so the weights sum to 1.
- Inside the planner, the opponent is assumed to be a single agent (argmax or sampled from the belief) for the whole rollout, to keep the branching factor under control.

## Method (`src/planning/wm_planner.py`)

At a learner decision of `EndgameEnv`:

1. **Prior.** π0 = softmax(prior scores) over our legal joint actions. The candidates are the top-k of π0 (`--top_k`).
2. **Opponent model.**
    - q(b) is the opponents policy, over their legal actions b.
    - We try the top `--opp_mass` of the opponent policy's probability (default=90%), renomralized. 
3. **Sweeps.**
    - A sweep of candidate a from our players policy is one rollout for each b in the top 90%.
4. **Rollout.**
    - Fork the sim at the decision and play (a, b).
    - Then the prior (greedy by default) plays against the opponent model (sampled) until the end. The return is ±1 from our side.
5. **MPPI iterations** (`--iters`).
    - The first iteration gives each candidate `--init_sweeps` sweeps, default=2.
    - Then we update our sampling policy by π_i(a) ∝ π0(a)^β · exp(Q̃(a)/λ), MPPI rule to max expected reward and minimize KL divergence to the prior.
    - Choose our next a from this, and try all opponent actions (b), and repeat.
6. **Estimates.**
    - Q̂(a, b) is the mean return of the cell.
    - Q̃ shrinks Q̂ toward a prior value with hyperparameter κ. The prior value is the mean return of all rollouts so far.
    - Q̃(a) = Σ_b q(b) Q̃(a, b): the average return of each action, weighed by the probabiltiy of the opponent doing it.
7. **Action.**
    - The argmax of score(a) = Q̃(a), the best response to the opponent model.
    - `--select mppi` uses β log π0(a) + score(a)/λ instead, so the prior also counts in the final choice.
    - `--act sample` samples from a softmax instead of the argmax.

## Forking the sim (`sim_bridge.js`, `local_sim.py`)

- **Sim side.** Showdown can save and restore the full engine state (`Battle.toJSON` / `Battle.fromJSON`, `sim/state.ts`), including the pending requests. The bridge has two operations:
    - `snapshot`: save the state of a battle.
    - `fork`: build a new battle from a snapshot and reseed it (`>reseed`).
    - The copy keeps the log position, so it sends only the messages from after the fork.
- **Python side.** `LocalBattle.fork()`:
    - copies both players' poke-env battles (a pickle round trip),
    - registers the copies under the fork's tag,
    - and gives both sides to the caller (no automatic orders).
- **Cleanup.** `close_fork()` frees the fork and keeps poke-env's battle-count queue balanced.

### Speed (WSL2, 1 core per worker)

| Step | Time |
|:---|---:|
| Snapshot | 1.0 ms |
| Fork (sim clone + pickle copies of both poke-env battles) | 3.3 ms |
| Replay fork | 20 ms |
| Copy of both poke-env battles: pickle / deepcopy | 1.5 / 6.3 ms |
| Scoring one state: joint / q(s, a) / q(s, a) content | 0.9 / 1.4 / 1.9 ms |
| Rollout to the end (clone fork), q(s, a) prior and opponent model | about 15 ms (67–74 rollouts/s per worker) |
| Rollout to the end (replay fork) | about 30 ms (33 rollouts/s) |

At budget 96, a decision takes about 1.5–2.5 s on one core.

## Usage

```bash
# planner vs the prior played greedy, paired on the same eval games (the pairs of eval_matrix.py)
python src/planning/plan_eval.py --data <DATA_DIR> --prior <BCSP>.pth --budget 96 --top_k 6 \
    --episodes 1 200 --workers 3 --out <OUT_DIR>/plan_b96.npz
#   --mixture bcsp bc sh mbp random      adaptive opponent model (default: the prior, a self-model)
#   --select mppi                        the final choice also weighs the prior
#   --opponents bc sh mbp random bcsp    also play the prior itself (BCSP, greedy) as the opponent
```

- The npz holds, for each opponent, the games (ep, greedy win, planner win) and one row per planner decision (`dec_<opp>`, columns in `dec_cols`):
    - the legal actions, candidates and opponent support,
    - the rollouts and the time,
    - whether the planner overrode the prior's argmax,
    - Q̃ of the chosen action and of the prior's argmax.

## Results

### Hyperparameter tuning

- Hyperparameters were tuned on the validation set, specifically the top k, epsilon, kappa, etc. They were chosen as: budget 96 rollouts per decision, top 6 candidates, 3 MPPI iterations, opponent support of mass 0.9 (at most 4 actions), rollouts to the end, λ = 0.1, β = 1, κ = 1. 
- We do note that these were underexplored because the search space of hyperparams is large. An extension might be using optuna. However, performance was not super sensitive to different hyperparameters.

The planner is evaluated with `plan_eval.py` on the held-out test set (2,002 endgames held out, 500 vs each of the 4 vgc bench opponents).

- **Prior:** the q(s, a) BCSP (`sp_pool_qsa`, checkpoint 200k, see [bc_selfplay.md](bc_selfplay.md)).
- **Opponent models:**
    - **Self-model:** the opponent is assumed to play like the prior (BCSP).
    - **Mixture** (`--mixture bcsp bc sh mbp random`): uniform start (0.2 each), ε = 0.05, reset at the start of each endgame.
- **Cost:** about 70 min (self-model) and 80 min (mixture) with 3 workers; about 2.5 s per decision on 1 core.

![Head-to-head win rate on the test set: planners, best BC approach (BCSP), best DQN, baselines](figures/head_to_head_bcsp_planner_test.png)

Table 1: Win rate on the 500 test pairs per opponent (2000 in total)

| Opponent | Greedy (BCSP 200k) | Planner, self-model | Planner, mixture | Mixture − self-model |
|:---|---:|---:|---:|---:|
| BC | 0.530 | 0.598 | 0.644 | +0.046 |
| SH | 0.594 | 0.652 | 0.716 | +0.064 |
| MBP | 0.662 | 0.708 | 0.764 | +0.056 |
| Random | 0.802 | 0.816 | 0.834 | +0.018 |
| **Mean** (4 vgc-bench opponents) | **0.647** | **0.694** | **0.739** | **+0.046** |
| BCSP (the greedy prior as the opponent) | 0.488 | 0.642 | 0.600 | −0.042 |

- The self-model planner gains +4.7 points over greedy.
- The mixture planner gains +9.3 points over greedy (0.647 → 0.739), and is the best policy on the test set vs the vgc-bench agents.
- However, the mixture does worse than the self-model against BCSP itself (0.600 vs 0.642, −4.2 points; −4.0 on validation). This makes sense: against BCSP, the self-model's assumption is exactly right, while the mixture no longer assumes BCSP purely as the prior (it starts at 0.2 weight).
- The planners override the prior's argmax in 17% (self-model) and 18% (mixture) of the ~4,670 test decisions.

## AI usage:

- Used heavily in the javascript/IPC/forking code, since I am not super knowledgeable on that.
- Used in the documentation to come up with the runtime estimates and the figure for win rate performance.