# Turn a BC clone into a start point for the DQN. 
# The clone's logits are not Q-values, so this script trains them toward the demo returns, 
# with a DQfD margin loss that keeps the clone's greedy action.

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "dqn"))
from Agent import DQN  # noqa: E402
from encoding import ActionSpec  # noqa: E402  (Agent puts endgame_env on the path)
from bc_utils import episode_returns, greedy_labels, load_demos, margin_loss  # noqa: E402


def split_by_episode(episode, val_fraction, seed):
    ids = np.unique(episode)
    rng = np.random.default_rng(seed)
    val_ids = rng.choice(ids, size=int(len(ids) * val_fraction), replace=False)
    is_val = np.isin(episode, val_ids)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def losses(model, data, b, margin, lam):
    x, a_e, g, label, m = (t[b] for t in data)
    q = model(x)
    mse = F.mse_loss(q.gather(1, a_e[:, None]).squeeze(1), g)
    marg = margin_loss(q, label, m, margin)
    agree = (q.masked_fill(~m, -1e9).argmax(1) == label).float().mean()
    return mse, marg, mse + lam * marg, agree


def evaluate(model, data, idx, margin, lam, batch=4096):
    model.eval()
    sums = np.zeros(4)
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            sums += np.array([v.item() for v in losses(model, data, b, margin, lam)]) * len(b)
    model.train()
    return sums / len(idx)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--demos", required=True)
    p.add_argument("--init_weights", required=True, help="the BC clone (train_bc.py final_weights.pth)")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99, help="same as the DQN discount_factor")
    p.add_argument("--margin", type=float, default=0.1)
    p.add_argument("--margin_lambda", type=float, default=1.0)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    demos = load_demos(args.demos)  # all episodes: the values need the losses too
    returns = episode_returns(demos["episode"], demos["outcome"], args.gamma)
    spec = ActionSpec()
    model = DQN(num_actions=spec.n_actions, feature_size=demos["obs"].shape[1]).to(device)
    model.load_state_dict(torch.load(args.init_weights, map_location=device))
    labels = greedy_labels(model, demos["obs"], demos["masks"], device)

    data = (
        torch.as_tensor(demos["obs"], dtype=torch.float32, device=device),
        torch.as_tensor(demos["actions"].astype(np.int64), device=device),
        torch.as_tensor(returns, device=device),
        torch.as_tensor(labels, device=device),
        torch.as_tensor(demos["masks"], dtype=torch.bool, device=device),
    )
    train_idx, val_idx = split_by_episode(demos["episode"], args.val_fraction, args.seed)
    print(f"{len(returns)} demo states, mean return {returns.mean():.3f}, return variance {returns.var():.3f} (= MSE of a constant guess), device {device}")

    # The clone before calibration: its logits are not on the return scale
    mse, marg, total, agree = evaluate(model, data, val_idx, args.margin, args.margin_lambda)
    print(f"epoch 0 (clone logits): val mse {mse:.4f}, margin loss {marg:.4f}, agreement {agree:.3f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = []
    best = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = train_idx[torch.randperm(len(train_idx)).numpy()]
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            loss = losses(model, data, b, args.margin, args.margin_lambda)[2]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
        mse, marg, total, agree = evaluate(model, data, val_idx, args.margin, args.margin_lambda)
        history.append({"epoch": epoch, "val_mse": mse, "val_margin": marg, "val_agreement": agree})
        if total < best:
            best = total
            torch.save(model.state_dict(), run_dir / "final_weights.pth")
        print(f"epoch {epoch}: val mse {mse:.4f}, margin loss {marg:.4f}, agreement with clone {agree:.3f} ({time.time() - t0:.0f}s)", flush=True)

    with open(run_dir / "history.json", "w") as fh:
        json.dump({"history": history, "args": vars(args)}, fh, indent=1)
    print(f"best val loss {best:.4f}, weights in {run_dir / 'final_weights.pth'}")
