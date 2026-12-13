# Behaviour cloning: train the DQN network (or the q(s, a) network with --qsa) as a classifier, with the cross entropy over the legal actions only. 
# The weights have the DQN format, so main.py --play and eval_matrix.py load them like a DQN.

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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "dqn"))
from Agent import DQN, QSA_DQN, policy_logits  # noqa: E402
from encoding import ActionSpec  # noqa: E402  (Agent puts endgame_env on the path)
from bc_utils import load_demos  # noqa: E402  (Agent puts src/bc on the path)


def split_by_episode(episode, val_fraction, seed):
    """
    Whole episodes go to train or val, so val states are not near-copies of train states
    """
    ids = np.unique(episode)
    rng = np.random.default_rng(seed)
    val_ids = rng.choice(ids, size=int(len(ids) * val_fraction), replace=False)
    is_val = np.isin(episode, val_ids)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def evaluate(model, data, idx, batch, device):
    model.eval()
    loss_sum, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            x, a, m = (t[b].to(device) for t in data)
            logits = policy_logits(model, x, m, chunk=1024)
            loss_sum += F.cross_entropy(logits, a, reduction="sum").item()
            correct += (logits.argmax(1) == a).sum().item()
    model.train()
    return loss_sum / len(idx), correct / len(idx)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--demos", required=True, help="folder with shard_*.npz from collect_demos.py")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--only_wins", action="store_true", help="clone the winning episodes only")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_rate", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--qsa", action="store_true", help="q(s, a) network: score each legal action, softmax over the scores")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    demos = load_demos(args.demos, args.only_wins)
    n = len(demos["actions"])
    train_idx, val_idx = split_by_episode(demos["episode"], args.val_fraction, args.seed)
    print(f"{n} samples from {len(np.unique(demos['episode']))} episodes (train {len(train_idx)}, val {len(val_idx)}), device {device}")

    # Small enough (a few hundred MB) to keep on the GPU
    data = (torch.as_tensor(demos["obs"], dtype=torch.float32), torch.as_tensor(demos["actions"].astype(np.int64)), torch.as_tensor(demos["masks"], dtype=torch.bool))
    if device.type == "cuda":
        data = tuple(t.to(device) for t in data)

    spec = ActionSpec()
    if args.qsa:
        model = QSA_DQN(spec, feature_size=demos["obs"].shape[1]).to(device)
    else:
        model = DQN(num_actions=spec.n_actions, feature_size=demos["obs"].shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    # majority-class baseline: always the most common action among the legal ones
    counts = np.bincount(demos["actions"][train_idx], minlength=spec.n_actions)
    val_masks = demos["masks"][val_idx]
    majority = np.where(val_masks, counts[None, :], -1).argmax(1)
    print(f"val accuracy of 'most common legal action': {(majority == demos['actions'][val_idx]).mean():.3f}")

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = train_idx[torch.randperm(len(train_idx)).numpy()]
        loss_sum = 0.0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            x, a, m = (t[b].to(device) for t in data)
            logits = policy_logits(model, x, m)
            loss = F.cross_entropy(logits, a)
            #print("batch loss", loss.item())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            loss_sum += loss.item() * len(b)
        train_loss = loss_sum / len(perm)
        val_loss, val_acc = evaluate(model, data, val_idx, 4096, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if val_loss < best:
            # Early stopping on the val loss: keep the best epoch as final_weights.pth
            best = val_loss
            torch.save(model.state_dict(), run_dir / "final_weights.pth")
        print(f"epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, val acc {val_acc:.3f} ({time.time() - t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), run_dir / "last_weights.pth")
    with open(run_dir / "history.json", "w") as fh:
        json.dump({**history, "args": vars(args), "samples": n}, fh, indent=1)

    epochs = np.arange(1, args.epochs + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(epochs, history["train_loss"], label="train")
    ax[0].plot(epochs, history["val_loss"], label="val")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Cross-entropy loss")
    ax[0].legend()
    ax[1].plot(epochs, history["val_acc"], color="tab:green")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Val accuracy (expert action)")
    for a in ax:
        a.grid(True)
    fig.tight_layout()
    fig.savefig(run_dir / "BC_Learning_Curve.png", dpi=200)
    print(f"best val loss {best:.4f}, weights in {run_dir / 'final_weights.pth'}")
