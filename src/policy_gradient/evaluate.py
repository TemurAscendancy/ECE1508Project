"""Compare policy-gradient checkpoints with existing agents using the project's battle loop."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

src = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(src), str(src / "dqn")]
from Agent import Agent, DQN, is_qsa_state, make_policy_net
from DQL import DQL, EndgameDataset, EndgameEnv
from Hyperparameters import Hyperparameters
from eval_matrix import agent_spec, play, player_names, players, save_figure
from net_player import add_net_opponent, opponent_key
from policy_gradient.heldout import check_test_pool, read_schedule
from policy_gradient.policy_value import PreselectedDataset, new_policy


def checkpoint_path(name):
    # Accept older learner labels as well as plain .pth paths, including Windows drive letters.
    return name.split(":", 1)[1] if name.startswith(("reinforce:", "a2c:", "ac:")) else name


def checkpoint_label(name):
    """Preserve learner prefixes and paths on a different Windows drive."""
    if name in player_names or checkpoint_path(name) != name:
        return name
    try:
        return os.path.relpath(name)
    except ValueError:
        return name


def load_network(env, name):
    state = torch.load(checkpoint_path(name), map_location="cpu", weights_only=True)
    features = env.observation_space.shape[0]
    if is_qsa_state(state):
        return make_policy_net(state, env.actions, features).eval(), True, False

    outputs = state["network.4.weight"].shape[0]
    per_mon = outputs == 2 * env.actions.slot_actions
    if outputs == env.actions.n_actions + 1:
        net = new_policy(env)
    else:
        net = DQN(2 * env.actions.slot_actions if per_mon else env.actions.n_actions, features)
    net.load_state_dict(state)
    return net.eval(), False, per_mon


def net_opponent(env, path):
    name = f"net:{os.path.abspath(checkpoint_path(path))}"
    if opponent_key("p1", name) not in env.opponents:
        net, _, per_mon = load_network(env, path)
        if per_mon:
            raise ValueError("Per-Pokémon heads are supported only on the learner side")
        add_net_opponent(env, name, net, greedy=True)
    return {"name": name}


class TrialEnv(EndgameEnv):
    """Supply the scheduled reset when the shared evaluator plays one game."""
    trial = None

    def reset(self, *, seed=None, options=None):
        if self.trial is not None:
            seed, options = self.trial
        return super().reset(seed=seed, options=options)


class Comparison(DQL):
    """Use the same encoded observations and legal-action selection as DQL.play."""

    def __init__(self, hp, data):
        torch.manual_seed(hp.seed)
        np.random.seed(hp.seed)
        self.hp = hp
        self.env = TrialEnv(data, max_turns=hp.max_turns, ally_targets=hp.ally_targets)
        self.agent = Agent(self.env, hp)

    def load_learner(self, name):
        net, self.hp.qsa, self.hp.per_mon = load_network(self.env, name)
        self.agent.onlineDQN = net.to(self.agent.device)

    def compare(self, learner, spec, scenarios, rng, audit):
        counts = Counter()
        for seed, options in scenarios:
            # play() numbers resets from one. Run one scheduled game at a time
            # to retain the individual outcome without changing the shared loop.
            self.env.trial = seed, options
            result = play(self, learner, spec, 1, rng)
            counts.update(result)
            if audit is not None:
                outcome = next(iter(result))
                position = ("", "") if outcome == "error" else (self.env.record_id, self.env.side)
                mode = "seeded" if options is None else "fixed"
                audit.writerow([learner, self.env.opponent["name"], seed, *position, mode, outcome])
        return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--learners", nargs="+", required=True, help="baseline names or .pth files (also accepts reinforce:PATH, a2c:PATH and ac:PATH)")
    p.add_argument("--opponents", nargs="+", default=list(players))
    p.add_argument("--data", default="~/vgc_endgames_ma")
    p.add_argument("--split", choices=("val", "test"), help="default val; use test with the team's marked test folder")
    p.add_argument("--test-data", help="preselected test checkpoints (.jsonl file or directory); --data is the development corpus")
    p.add_argument("--test-scenarios", help="official schedule CSV: seed for seeded resets, or seed,record_id,side for fixed trials")
    p.add_argument("--outcomes", help="write each attempted battle, its starting scenario and outcome to a new CSV")
    p.add_argument("--episodes", type=int, help="default 500, or the number of rows in --test-scenarios")
    p.add_argument("--figure", help="output path for the win-rate heatmap")
    p.add_argument("--label", action="append", default=[], metavar="LEARNER=NAME")
    args = p.parse_args()
    labels = dict(kv.split("=", 1) for kv in args.label)
    if args.episodes is not None and args.episodes < 1:
        p.error("--episodes must be positive")
    if args.test_data and args.split == "val":
        p.error("--test-data selects the test split")
    if args.test_scenarios and not (args.test_data or args.split == "test"):
        p.error("--test-scenarios requires --split test or --test-data")
    attempts = args.episodes or 500

    torch.set_num_threads(1)
    split = "test" if args.test_data else (args.split or "val")
    hp = Hyperparameters(data_dir=args.data)
    hp.change(eval_split=split)
    development = scenarios = None
    if args.test_data:
        data = PreselectedDataset(args.test_data)
        development = EndgameDataset(args.data)
    else:
        data = EndgameDataset(args.data, split=split)
    if not len(data):
        p.error(f"No {split} records in {data.data_dir}")

    if args.test_scenarios:
        scenarios = read_schedule(args.test_scenarios, data)
        if args.episodes is not None and args.episodes != len(scenarios):
            p.error("--episodes must match the number of supplied test scenarios")
        attempts = len(scenarios)
    else:
        scenarios = [(seed, None) for seed in range(1, attempts + 1)]
    metadata = f"split={split} attempts={attempts}"
    if split == "test":
        pool_hash = check_test_pool(data, development)
        protocol = hashlib.sha256((pool_hash + json.dumps(scenarios, sort_keys=True)).encode()).hexdigest()
        metadata += f" protocol={protocol}"

    with ExitStack() as stack:
        audit = None
        if args.outcomes:
            audit = csv.writer(stack.enter_context(open(args.outcomes, "x", newline="", encoding="utf8")))
            audit.writerow(["learner", "opponent", "seed", "record_id", "side", "reset_mode", "outcome"])
        dql = Comparison(hp, data)
        stack.callback(dql.env.close)
        rng = np.random.default_rng(123)
        results = {}
        specs = {}
        for name in players:
            if name in args.learners or name in args.opponents:
                try:
                    specs[name] = agent_spec(name, data)
                except ValueError:
                    if development is None:
                        raise
                    specs[name] = agent_spec(name, development)
        for learner in args.learners:
            spec = None
            if learner in players:
                spec = specs[learner]
            elif learner != "random_policy":
                dql.load_learner(learner)
            name = checkpoint_label(learner)
            for opp in args.opponents:
                if opp in players:
                    dql.env.opponent = specs[opp]
                    opp_name = opp
                else:
                    dql.env.opponent = net_opponent(dql.env, opp)
                    opp_name = checkpoint_label(opp)
                t = time.time()
                out = dql.compare(learner, spec, scenarios, rng, audit)
                n = sum(out.values()) - out["error"]
                if n == 0:
                    raise RuntimeError(f"All {attempts} battles failed for {name} against {opp}")
                print(f"RESULT learner={name} opponent={opp_name} win_rate={out['win'] / n:.3f} "
                      f"{dict(out)} ({time.time() - t:.0f}s) {metadata}", flush=True)
                results[(name, opp_name)] = out["win"] / n
    if args.figure:
        save_figure(results, args.figure, labels, attempts, split)


if __name__ == "__main__":
    main()
