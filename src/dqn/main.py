
# DQN on 2v2 VGC endgames. template Code is borrowed from assignment 3
# train w/ python src/dqn/main.py
# eval: python src/dqn/main.py --play

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse

from Hyperparameters import Hyperparameters
from DQL import DQL

if __name__ == '__main__':
    # Only explicit policy-gradient runs use the separate trainer and its options.
    import sys
    if any(arg == "--algorithm" or arg.startswith("--algorithm=") for arg in sys.argv[1:]):
        from pathlib import Path
        selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        selector.add_argument("--algorithm", choices=("dqn", "reinforce", "a2c"))
        selection, remaining = selector.parse_known_args()
        if selection.algorithm != "dqn":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from policy_gradient.cli import main
            main(selection.algorithm, remaining)
            raise SystemExit
        sys.argv[1:] = remaining

    p = argparse.ArgumentParser()
    p.add_argument("--play", action="store_true", help="evaluate saved weights instead of training")
    p.add_argument("--weights", nargs="+")
    p.add_argument("--data", default="~/vgc_endgames_ma")
    p.add_argument("--episodes", type=int, help="num_episodes (train) or num_test_episodes (play)")
    p.add_argument("--max_records", type=int)
    p.add_argument("--learning_starts", type=int)
    p.add_argument("--run_dir")
    p.add_argument("--hp_shaping", type=float,
                   help="lambda for the HP-difference shaping reward (0 = sparse +-1)")
    p.add_argument("--double_dqn", action="store_true", help="use the Double DQN target")
    p.add_argument("--per_mon", action="store_true",
                   help="one Q head per pokemon (2 x 25 actions) instead of the 625 joint actions")
    p.add_argument("--qsa", action="store_true",
                   help="q(s, a) network: the action is an input, only the legal actions are scored")
    p.add_argument("--seed", type=int, help="seed for torch, numpy and the env's first reset (default 0)")
    # Warm start from behaviour cloning (see docs/behaviour_cloning.md)
    p.add_argument("--init_weights", help="start the online and target DQN from this .pth (e.g. a BC clone)")
    p.add_argument("--learning_rate", type=float)
    p.add_argument("--epsilon_start", type=float)
    p.add_argument("--epsilon_decay", type=float,
                   help="per-episode epsilon decay (default 0.9997: 0.99 -> 0.01 after ~15k episodes)")
    p.add_argument("--demo_dir", help="demo shards for the DQfD margin loss")
    p.add_argument("--demo_label_weights", help=".pth whose greedy action labels the demo states")
    p.add_argument("--demo_lambda", type=float, help="weight of the margin loss (0 = off)")
    p.add_argument("--demo_margin", type=float)
    args = p.parse_args()
    if args.qsa and args.per_mon:
        p.error("--qsa and --per_mon can't be combined")
    if args.demo_lambda and not (args.demo_dir and args.demo_label_weights):
        p.error("--demo_lambda needs --demo_dir and --demo_label_weights")
    if args.demo_lambda and args.qsa:
        p.error("the demo margin loss works with the joint 625-output network only, not with --qsa")

    hyperparameters = Hyperparameters(data_dir=args.data)
    # hyperparameters.change(epsilon_decay=.999)
    if args.episodes is not None:
        hyperparameters.change(**{("num_test_episodes" if args.play else "num_episodes"): args.episodes})
    if args.max_records is not None:
        hyperparameters.change(max_records=args.max_records)
    if args.learning_starts is not None:
        hyperparameters.change(learning_starts=args.learning_starts)
    if args.hp_shaping is not None:
        hyperparameters.change(hp_shaping=args.hp_shaping)
    if args.double_dqn:
        hyperparameters.change(double_dqn=True)
    if args.per_mon:
        hyperparameters.change(per_mon=True)
    if args.qsa:
        hyperparameters.change(qsa=True)
    if args.seed is not None:
        hyperparameters.change(seed=args.seed)
    if args.epsilon_decay is not None:
        hyperparameters.change(epsilon_decay=args.epsilon_decay)
    if args.run_dir is not None:
        hyperparameters.change(run_dir=os.path.abspath(args.run_dir))
    if args.init_weights is not None:
        hyperparameters.change(init_weights=args.init_weights)
    if args.learning_rate is not None:
        hyperparameters.change(learning_rate=args.learning_rate)
    if args.epsilon_start is not None:
        hyperparameters.change(epsilon_start=args.epsilon_start)
    if args.demo_dir is not None:
        hyperparameters.change(demo_dir=args.demo_dir)
    if args.demo_label_weights is not None:
        hyperparameters.change(demo_label_weights=args.demo_label_weights)
    if args.demo_lambda is not None:
        hyperparameters.change(demo_lambda=args.demo_lambda)
    if args.demo_margin is not None:
        hyperparameters.change(demo_margin=args.demo_margin)

    train = not args.play

    # Run
    DRL = DQL(hyperparameters, train_mode=train) # Define the instance
    # Train
    if train:
        DRL.train()
    else:
        DRL.play(args.weights)
