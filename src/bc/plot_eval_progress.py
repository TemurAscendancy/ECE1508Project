# Plot the mean head-to-head win rate of each run at its checkpoints, from the RESULT lines of eval_matrix.py logs. 
# A point without ":EPISODE" is episode 0 (the start point of the run).

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dqn"))
from eval_matrix import read_logs  # noqa: E402


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--logs", nargs="+", required=True)
    p.add_argument("--run", action="append", required=True, metavar="LABEL=PTH[:EPISODE],...")
    p.add_argument("--baseline", action="append", default=[], metavar="LABEL=LEARNER", help="horizontal line, e.g. 'BC (vgc-bench)=bc'")
    p.add_argument("--opponents", nargs="+", default=["bc", "sh", "mbp", "random"], help="the mean uses these opponents only")
    p.add_argument("--title", default="Greedy head-to-head win rate (500 val endgames per opponent)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    results = read_logs(args.logs)

    def mean_of(learner):
        values = [v for (l, o), v in results.items() if l == learner and o in args.opponents]
        if not values:
            raise KeyError(f"no RESULT lines for {learner}")
        return float(np.mean(values))

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for item in args.run:
        label, _, points = item.partition("=")
        xs, ys = [], []
        for point in points.split(","):
            path, _, episode = point.partition(":")
            xs.append(int(episode or 0))
            ys.append(mean_of(path))
        ax.plot(xs, ys, marker="o", label=label)
        print(f"{label}: " + " ".join(f"ep {x}: {y:.3f}" for x, y in zip(xs, ys)))
    for item in args.baseline:
        label, _, learner = item.partition("=")
        y = mean_of(learner)
        ax.axhline(y, color="gray", linestyle="--", linewidth=1)
        ax.text(ax.get_xlim()[1], y, f" {label} {y:.2f}", va="center", fontsize=8, color="gray")
        print(f"{label}: {y:.3f}")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Mean win rate vs BC, SH, MBP, Random")
    ax.set_title(args.title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved {args.out}")
