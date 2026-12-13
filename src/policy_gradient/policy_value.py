"""Environment setup and on-policy update for REINFORCE and synchronous A2C."""
import json
import random
import zlib
from pathlib import Path

import numpy as np
import torch

from Agent import PolicyValueNetwork
from endgame_env import EndgameDataset, EndgameEnv, test_marker


def seed_process(seed):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PreselectedDataset(EndgameDataset):
    """Read every record from an explicitly selected JSONL file or folder."""

    def __init__(self, path, max_records=None):
        self.data_dir = Path(path).expanduser().resolve()
        if not self.data_dir.is_file():
            super().__init__(self.data_dir, max_records=max_records)
            return
        if self.data_dir.suffix != ".jsonl":
            raise ValueError(f"Expected an uncompressed .jsonl file: {self.data_dir}")
        self.blobs = []
        with self.data_dir.open("rb") as stream:
            for line in stream:
                self.blobs.append(zlib.compress(line))
                if len(self.blobs) == max_records:
                    break


def training_env(hp):
    # --train-data bypasses hashing for a preselected training file. Keep the test
    # marker check even in that case, since a split of None loads every record.
    path = Path(hp.data_dir).expanduser().resolve()
    folder = path.parent if path.is_file() else path
    if hp.train_split is None and (folder / test_marker).exists():
        raise ValueError(f"Cannot train on a held-out test set ({test_marker})")
    if hp.train_split is None:
        data = PreselectedDataset(path, hp.max_records)
    else:
        data = EndgameDataset(path, split=hp.train_split, max_records=hp.max_records)
    if not len(data):
        raise ValueError(f"No training records in {path}")
    return EndgameEnv(data, max_turns=hp.max_turns, hp_shaping=hp.hp_shaping,
                      ally_targets=hp.ally_targets)


def new_policy(env):
    return PolicyValueNetwork(int(env.action_space.n), env.observation_space.shape[0])


def save_config(hp, env):
    """Record the effective training settings for the experiment table."""
    keys = ["algorithm", "seed", "num_episodes", "train_split", "max_turns", "hp_shaping",
            "discount_factor", "learning_rate", "value_coef", "entropy_coef", "max_grad_norm"]
    keys += ["batch_episodes"] if hp.algorithm == "reinforce" else ["workers", "steps", "gae_lambda"]
    config = {key: getattr(hp, key) for key in keys}
    config.update(optimizer="Adam", training_records=len(env.data), data=env.data.data_dir.name)
    if hp.algorithm == "a2c":
        config["workers"] = min(hp.workers, hp.num_episodes)
    with (Path(hp.run_dir) / "config.json").open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")


def update(model, optimizer, samples, hp):
    states, masks, actions, targets = zip(*samples)
    policy, values = model.policy(torch.stack(states), torch.stack(masks))
    # REINFORCE supplies discounted returns. A2C supplies rollout values plus GAE.
    advantages = torch.tensor(targets, dtype=values.dtype) - values
    # detach the advantage so the policy gradient only flows through the log probability
    policy_loss = -(policy.log_prob(torch.tensor(actions)) * advantages.detach()).mean()
    value_loss = advantages.square().mean()
    loss = policy_loss + hp.value_coef * value_loss - hp.entropy_coef * policy.entropy().mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), hp.max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()
