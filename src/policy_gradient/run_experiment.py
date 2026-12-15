"""Train both policies and compare them on the same 2v2 positions."""
import argparse
import subprocess
import sys
from pathlib import Path

src = Path(__file__).resolve().parents[1]
dqn = src / "dqn"
sys.path.insert(0, str(dqn))
from Hyperparameters import PolicyGradientHyperparameters


def main():
    defaults = PolicyGradientHyperparameters(algorithm="a2c")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "train", "val", "test"), default="all",
                        help="all trains both methods and evaluates on validation only")
    parser.add_argument("--data", type=Path, help="override the repository dataset for this stage")
    parser.add_argument("--episodes", type=int, default=defaults.num_episodes)
    parser.add_argument("--eval-episodes", type=int, default=defaults.num_test_episodes)
    parser.add_argument("--seed", type=int, default=defaults.seed, help="training seed (default 0)")
    parser.add_argument("--gamma", type=float, help="training discount (default 0.99)")
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--models-only", action="store_true", help="omit the five baseline rows")
    parser.add_argument("--reinforce-weights", type=Path, help="existing checkpoint for val or test")
    parser.add_argument("--a2c-weights", type=Path, help="existing checkpoint for val or test")
    args = parser.parse_args()
    train = args.stage in ("train", "all")
    if train and (args.reinforce_weights or args.a2c_weights):
        parser.error("Use --stage val or --stage test to evaluate existing weights")
    if args.gamma is not None and (not train or not 0 <= args.gamma <= 1):
        parser.error("--gamma must be in [0, 1] and is only used for training")
    if min(args.episodes, args.eval_episodes, args.workers) < 1:
        parser.error("Episode and worker counts must be positive")

    split = "test" if args.stage == "test" else "val"
    folder = "reg_ma_4teams_test" if split == "test" else "reg_ma_4teams"
    data = args.data or src.parent / "data" / "endgames" / folder
    if not any(data.glob("*.jsonl")):
        parser.error(f"Unpack {data}/endgames.jsonl.gz first (see docs/policy_gradient.md)")
    if (data / "TEST_SET").exists() != (split == "test"):
        parser.error("--stage test requires the folder marked TEST_SET. Training and validation require development data.")

    root = args.run_dir
    out = root / split
    if args.stage != "train" and any((out / name).exists() for name in ("outcomes.csv", "head_to_head.png")):
        parser.error(f"Results already exist in {out}. Choose a fresh output directory")
    if train:
        for method in ("reinforce", "a2c"):
            weights = PolicyGradientHyperparameters(algorithm=method).weights_name + ".pth"
            if any((root / method / name).exists() for name in (weights, "training.csv", "episodes.csv", "config.json")):
                parser.error(f"Training files already exist in {root / method}. Choose a new --run_dir")
        for method in ("reinforce", "a2c"):
            print(f"Training {method} for {args.episodes} episodes", flush=True)
            command = [sys.executable, dqn / "main.py", "--algorithm", method,
                       "--data", data, "--run_dir", root / method,
                       "--episodes", str(args.episodes), "--seed", str(args.seed)]
            if method == "a2c":
                command.extend(["--workers", str(args.workers)])
            if args.gamma is not None:
                command.extend(["--gamma", str(args.gamma)])
            subprocess.run(command, check=True)
    if args.stage == "train":
        return

    # Explicit labels also work for older runs saved as actor_critic.pth.
    reinforce = args.reinforce_weights or root / "reinforce" / "reinforce_with_baseline.pth"
    a2c = args.a2c_weights or root / "a2c" / "a2c.pth"
    for path in (reinforce, a2c):
        if not path.is_file():
            parser.error(f"Missing checkpoint {path}")
    if reinforce.samefile(a2c):
        parser.error("Choose different checkpoints for REINFORCE and A2C")
    learners = [f"reinforce:{reinforce}", f"a2c:{a2c}"]
    if not args.models_only:
        learners += ["bc", "sh", "mbp", "random", "random_policy"]
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, src / "policy_gradient" / "evaluate.py", "--data", data, "--split", split,
                    "--episodes", str(args.eval_episodes), "--learners", *learners,
                    "--opponents", "bc", "sh", "mbp", "random",
                    "--label", f"{learners[0]}=REINFORCE + baseline",
                    "--label", f"{learners[1]}=A2C",
                    "--outcomes", out / "outcomes.csv", "--figure", out / "head_to_head.png"],
                   check=True)


if __name__ == "__main__":
    main()
