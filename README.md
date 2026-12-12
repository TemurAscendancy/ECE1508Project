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

### b. Actor-critic

On the held-out 2v2 test set, synchronous A2C won **54.85%** of its games across four opponents and episodic actor-critic won **50.95%**. Both scored above 50% against MaxBasePower and Random. See the [actor-critic results and training commands](docs/actor_critic.md).

### c. Behaviour cloning

DOCUMENTATION TODO

### d. Behaviour cloning + PPO self-play

DOCUMENTATION TODO

### e. World model planning

DOCUMENTATION TODO
