"""Options shared by the REINFORCE and A2C entry points."""
import argparse
from pathlib import Path

from Hyperparameters import PolicyGradientHyperparameters


def main(algorithm, argv=None):
    p = argparse.ArgumentParser(description=f"Train or evaluate a {algorithm} policy on 2v2 endgames.")
    data = p.add_mutually_exclusive_group()
    data.add_argument("--data", default="~/vgc_endgames_ma", help="folder of endgame checkpoints")
    data.add_argument("--train-data", help="preselected training JSONL or folder")
    p.add_argument("--run_dir", type=Path)
    p.add_argument("--episodes", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--max_records", type=int)
    p.add_argument("--hp_shaping", type=float)
    p.add_argument("--learning_rate", "--lr", type=float)
    p.add_argument("--gamma", dest="discount_factor", type=float, help="discount (default 0.99)")
    if algorithm == "reinforce":
        p.add_argument("--batch_episodes", type=int, help="battles per update (default 16)")
    else:
        p.add_argument("--workers", type=int, help="simulator processes (default 4)")
        p.add_argument("--steps", type=int, help="rollout length per worker (default 8)")
        p.add_argument("--gae-lambda", type=float, help="trace decay (default 0.95)")
    p.add_argument("--play", action="store_true", help="evaluate saved policy-gradient weights")
    p.add_argument("--weights", nargs="+")
    p.add_argument("--split", choices=("val", "test"))
    args = p.parse_args(argv)

    hp = PolicyGradientHyperparameters(algorithm, args.train_data or args.data)
    if args.run_dir:
        hp.change(run_dir=str(args.run_dir.expanduser().resolve()))
    if args.episodes is not None:
        if args.episodes < 1:
            p.error("--episodes must be positive")
        hp.change(**{("num_test_episodes" if args.play else "num_episodes"): args.episodes})
    if args.max_records is not None and args.max_records < 1:
        p.error("--max_records must be positive")
    for key in ("seed", "max_records", "hp_shaping", "learning_rate", "discount_factor",
                "batch_episodes", "workers", "steps", "gae_lambda"):
        value = getattr(args, key, None)
        if value is not None:
            hp.change(**{key: value})

    if args.play:
        if args.train_data:
            p.error("--train-data is for training only")
        from DQL import DQL
        from policy_gradient.policy_value import new_policy
        hp.change(eval_split=args.split or "val")
        evaluator = DQL(hp, train_mode=False)
        # DQL.play loads each checkpoint into this network and uses its masked logits.
        evaluator.agent.onlineDQN = new_policy(evaluator.env).to(evaluator.agent.device)
        evaluator.play(args.weights)
        return

    if args.split or args.weights:
        p.error("--split and --weights require --play")
    if args.train_data:
        hp.change(train_split=None)
    if min(hp.workers, hp.steps, hp.batch_episodes, hp.learning_rate) <= 0:
        p.error("Supply positive rollout sizes, batch sizes and learning rate")
    if not 0 <= hp.gae_lambda <= 1 or not 0 <= hp.discount_factor <= 1:
        p.error("--gamma and --gae-lambda must be in [0, 1]")
    if Path(hp.RL_load_path).exists():
        p.error(f"Checkpoint already exists at {hp.RL_load_path}. Choose a fresh --run_dir")
    if algorithm == "reinforce":
        from policy_gradient.reinforce_with_baseline import train
    else:
        from policy_gradient.a2c import train
    train(hp)
