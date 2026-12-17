# ECE1508Project

We train RL agents to play 2v2 Pokémon endgames: each side has 2 non-fainted Pokémon left, both on the field, so no switching.

Pipeline: collect endgame checkpoints from vgc-bench agents → wrap them in a gym env (`endgame_env`) → train and evaluate various RL approaches (DQN, 
actor-critic, behaviour cloning, behaviour cloning with PPO self-play and 
an offline world model with online planning).

We use the benchmark repository vgc-bench (link here: https://github.com/cameronangliss/vgc-bench). This needs to be cloned for our code to work, and set VGC_BENCH_ROOT to its path.

## 0. Pokémon VGC Background

A short primer on how a doubles battle works (turns, speed, damage, typing, mega evolution, items). Read [docs/pokemon_rules.md](docs/pokemon_rules.md).

## 1. Basic setup

### a. Data collection

vgc-bench agents play each other on a local Showdown sim, and we save a checkpoint the first time a game reaches a 2v2. Read [docs/data_extraction.md](docs/data_extraction.md) for how to run it, how long it takes and how to unpack the existing dataset.

### b. Endgame env

A gymnasium env that restores a random checkpoint and lets the learner play it out against the original opponent, with no Showdown server. Read [docs/endgame_env.md](docs/endgame_env.md) for the state, action and reward spaces, plus a sample of how to use our env API.

## 2. Methods

### a. DQN

DQN variants trained on the endgames, from a plain joint-action DQN to a q(s, a) Double DQN that beats MaxBasePower and nearly matches SimpleHeuristics. Read [docs/dqn.md](docs/dqn.md) for training and evaluation commands, a win-rate comparison of all DQN approaches, and the best model's figures.

### b. Policy gradient methods

Both policies learn from scratch to choose a legal joint move. REINFORCE with a learned baseline uses the return from each battle. Advantage Actor-Critic (A2C) estimates advantages from short rollouts in four parallel environments and updates the policy synchronously. Across 500 held-out games per opponent, the saved REINFORCE and A2C policies won **50.95%** and **54.85%**, respectively. See [docs/policy_gradient.md](docs/policy_gradient.md) for training commands and results.

### c. Behaviour cloning

A classifier with the same network as the DQN, trained to copy the moves of a vgc-bench expert (BC or SimpleHeuristics) on the train endgames. The best clone (of BC, won episodes only) is better than both experts and far better than every DQN. Starting a Double DQN from the clone does not improve on it. Read [docs/behaviour_cloning.md](docs/behaviour_cloning.md) for the demo collection, training and evaluation commands, and the clone → DQN experiments.

### d. Behaviour cloning + PPO self-play

BCSP: the BC clone is fine-tuned with PPO against itself, older snapshots of itself and the vgc-bench agents. It is the first method that improves on the clone (+6–7 pp), and its q(s, a) version is the prior of the world-model planner (section e). Read [docs/bc_selfplay.md](docs/bc_selfplay.md) for the method, commands, results, and an estimate of the best possible win rate on these endgames.

### e. World model planning

Decision-time planning on top of the BCSP policy (behaviour cloning + PPO self-play, section d). The Showdown sim (forked at each decision) and a model of the opponent's policy together form a world model. At each decision the planner takes the prior's top candidate actions, plays each one out to the end of the game in forked sims against the opponent model, and picks the action with the best average return (MPPI-style updates of the prior). The opponent model is either BCSP itself or a Bayesian belief over a mixture of agents that is updated as the opponent plays. Read [docs/world_model_planning.md](docs/world_model_planning.md) for the method, the sim forking, usage and timing.

## 3. Results

We compared 15 policies against four vgc-bench opponents, with 500 held-out test endgames per matchup. The world-model planner with the mixture opponent model had the highest mean win rate (**74%**), followed by the planner with the BCSP self-model (**69%**) and the BCSP prior without planning (**65%**).

![Test win rates for 15 policies against BC, SimpleHeuristics, MaxBasePower and Random (poke-env), ranked by mean win rate](docs/figures/relative_policy_performance_updated.webp)

In a [separate matchup against BCSP](docs/world_model_planning.md), the self-model planner outperformed the mixture planner (64.2% vs. 60.0%) because its opponent model matched BCSP exactly.
