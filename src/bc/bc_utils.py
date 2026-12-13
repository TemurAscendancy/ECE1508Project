# Shared helpers for the behaviour cloning code. It has no DQN imports, so src/dqn/Agent.py can import it too.

from pathlib import Path

import numpy as np
import torch


def load_demos(demo_dir, only_wins=False):
    """
    All shard_*.npz from collect_demos.py, in order (the decisions of one episode stay together)
    """
    parts = {"obs": [], "actions": [], "masks": [], "episode": [], "outcome": []}
    for path in sorted(Path(demo_dir).expanduser().glob("shard_*.npz")):
        d = np.load(path)
        for k in parts:
            parts[k].append(d[k])
    if not parts["obs"]:
        raise FileNotFoundError(f"no shard_*.npz in {demo_dir}")
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if only_wins:
        keep = out["outcome"] == 1
        out = {k: v[keep] for k, v in out.items()}
    return out


def episode_returns(episode, outcome, gamma):
    """
    Discounted return of each decision. The reward (+1 win, -1 loss, 0 truncated) comes
    with the last decision of the episode, so the return of decision t is gamma^(T-1-t) * outcome
    (the same target that the DQN uses with hp_shaping = 0)
    """
    returns = np.zeros(len(episode), dtype=np.float32)
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    ends = np.r_[starts[1:], len(episode)]
    for s, e in zip(starts, ends):
        steps_left = np.arange(e - s - 1, -1, -1)
        returns[s:e] = outcome[s] * gamma ** steps_left
    return returns


def greedy_labels(model, obs, masks, device, batch=4096):
    """
    The legal action with the highest output, for each demo state
    """
    labels = np.zeros(len(obs), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(obs), batch):
            x = torch.as_tensor(obs[i:i + batch], dtype=torch.float32, device=device)
            m = torch.as_tensor(masks[i:i + batch], dtype=torch.bool, device=device)
            labels[i:i + batch] = model(x).masked_fill(~m, -1e9).argmax(1).cpu().numpy()
    model.train()
    return labels


def margin_loss(q, labels, masks, margin):
    """
    DQfD large-margin loss (Hester et al. 2018): max_a [Q(s,a) + l(a_E,a)] - Q(s,a_E)
    over the legal actions, with l = margin for a != a_E and 0 for a_E.
    It is 0 when the label action is better than all other legal actions by at least the margin
    """
    l = torch.full_like(q, margin)
    l.scatter_(1, labels[:, None], 0.0)
    best = (q + l).masked_fill(~masks, -1e9).max(1).values
    return (best - q.gather(1, labels[:, None]).squeeze(1)).mean()
