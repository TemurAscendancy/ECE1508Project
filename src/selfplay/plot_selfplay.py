# Plot the training curves of self-play runs from their history.json: the win rate against each opponent type, the KL to the clone and the policy entropy.

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def smooth(y, k):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", metavar="RUN_DIR=LABEL")
    p.add_argument("--smooth", type=int, default=10, help="moving average over this many iterations")
    p.add_argument("--opponents", nargs="+", default=["bc", "sh", "past", "self"])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    panels = [f"win_{o}" for o in args.opponents] + ["kl_clone", "ent"]
    titles = {"kl_clone": "KL(policy || clone)", "ent": "Policy entropy"}
    fig, axes = plt.subplots(2, (len(panels) + 1) // 2, figsize=(4.2 * ((len(panels) + 1) // 2), 7), dpi=130)
    axes = axes.ravel()
    handles = []
    for i, item in enumerate(args.runs):
        run_dir, _, label = item.partition("=")
        hist = json.loads((Path(run_dir) / "history.json").read_text())
        color = f"C{i}"  # the same color for a run in all panels
        handles.append(plt.Line2D([], [], color=color, label=label or run_dir))
        for ax, key in zip(axes, panels):
            pts = [(h["episodes"], h[key]) for h in hist if key in h]
            if not pts:
                continue
            x, y = zip(*pts)
            k = args.smooth
            ax.plot(np.asarray(x)[k - 1:] if len(y) >= k else x, smooth(y, k), color=color)
    for ax, key in zip(axes, panels):
        ax.set_title(titles.get(key, f"Training win rate vs {key[4:]}"), fontsize=10)
        ax.set_xlabel("Training episode", fontsize=8)
        ax.grid(True, alpha=0.3)
        if key.startswith("win_"):
            ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.suptitle(f"Self-play training (sampled actions, moving average over {args.smooth} iterations)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(args.out)
    print(f"saved {args.out}")
