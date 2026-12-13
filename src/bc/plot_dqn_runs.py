# Compare the training curves of several DQN runs (rewards.npy from DQL.train).

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run_dir=label")
    p.add_argument("--out", required=True)
    p.add_argument("--window", type=int, default=1000)
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for item in args.runs:
        run_dir, _, label = item.partition("=")
        rewards = np.load(Path(run_dir) / "rewards.npy")
        wins = (rewards > 0).astype(float)  # sparse reward: +1 win, -1 loss, 0 truncated
        ma = np.convolve(wins, np.ones(args.window) / args.window, mode="valid")
        ax.plot(np.arange(args.window, args.window + len(ma)), ma, label=label or run_dir)
        blocks = [wins[i:i + 2000].mean() for i in range(0, len(wins), 2000)]
        print(f"{label}: win rate per 2000 episodes " + " ".join(f"{b:.3f}" for b in blocks))
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Win rate (moving average, {args.window} episodes)")
    ax.set_title("Training win rate (train endgames, original opponents, with exploration)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved {args.out}")
