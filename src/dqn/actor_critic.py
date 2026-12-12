"""On-policy advantage actor-critic for the checkpoint endgame environment."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from Agent import DQN


class ActorCritic(DQN):
    """Reuse the DQN embeddings and trunk, with joint-action logits and one value."""

    def __init__(self, env):
        super().__init__(int(env.action_space.n) + 1, env.observation_space.shape[0])

    def forward(self, state):
        output = super().forward(state)
        # one logit per joint move, followed by the critic's estimate V(s)
        return output[..., :-1], output[..., -1]

    def policy(self, state, mask):
        logits, value = self(state)
        legal = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
        if not legal.any(dim=-1).all():
            raise ValueError("No legal action at a learner decision")
        # illegal move pairs get zero probability when the actor samples
        return Categorical(logits=logits.masked_fill(~legal, -torch.inf)), value

    @torch.no_grad()
    def greedy(self, state, mask):
        policy, _ = self.policy(state, mask)
        return policy.logits.argmax(dim=-1).item()


@torch.no_grad()
def collect(env, model, seed, gamma):
    state, info = env.reset(seed=seed)
    trajectory = []
    while True:
        state = torch.as_tensor(state, dtype=torch.float32)
        mask = torch.as_tensor(info["action_mask"], dtype=torch.bool)
        policy, _ = model.policy(state, mask)
        action = policy.sample().item()
        next_state, reward, ended, truncated, info = env.step(action)
        trajectory.append((state, mask, action, reward))
        state = next_state
        if ended or truncated:
            break

    # a finished battle has no future reward; at the turn limit, bootstrap from V(next_state)
    target = 0.0 if ended else model(torch.as_tensor(state, dtype=torch.float32))[1].item()
    samples = []
    # work backwards to get the discounted return for each turn
    for state, mask, action, reward in reversed(trajectory):
        target = reward + gamma * target
        samples.append((state, mask, action, target))
    return samples, bool(info["won"])


def update(model, optimizer, samples):
    states, masks, actions, targets = zip(*samples)
    policy, values = model.policy(torch.stack(states), torch.stack(masks))
    advantages = torch.tensor(targets, dtype=values.dtype) - values
    # a positive advantage makes this action more likely. detach keeps this loss from training the value head directly
    actor_loss = -(policy.log_prob(torch.tensor(actions)) * advantages.detach()).mean()
    critic_loss = advantages.square().mean()
    # fit the critic to the return and encourage exploration among legal moves
    loss = actor_loss + 0.5 * critic_loss - 0.01 * policy.entropy().mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def main():
    from endgame_env import EndgameEnv
    from local_sim import simError

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="original checkpoint corpus; use its hashed train split")
    source.add_argument("--train-data", help="team's preselected training JSONL file or directory; use all its records")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--batch_episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()
    if min(args.episodes, args.batch_episodes, args.lr) <= 0:
        parser.error("episodes, batch_episodes and lr must be positive")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    train_split = None if args.train_data else "train"
    env = EndgameEnv(args.train_data or args.data, split=train_split)
    try:
        model = ActorCritic(env)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        completed = skipped = wins = 0
        batch = []
        with (args.run_dir / "training.csv").open("w", newline="") as stream:
            log = csv.writer(stream)
            log.writerow(["episodes", "total_skipped", "batch_steps", "batch_wins", "loss"])
            while completed < args.episodes:
                try:
                    samples, won = collect(env, model, args.seed + completed + skipped, 0.99)
                except simError as exc:
                    skipped += 1
                    print(f"Skipped battle: {exc}", flush=True)
                    if skipped > max(10, (completed + skipped) // 10):
                        raise
                    continue
                batch.extend(samples)
                completed += 1
                wins += won
                if completed % args.batch_episodes == 0 or completed == args.episodes:
                    # take one on-policy update using the turns from this batch of battles
                    loss = update(model, optimizer, batch)
                    log.writerow([completed, skipped, len(batch), wins, loss])
                    stream.flush()
                    batch.clear()
                    wins = 0
        torch.save(model.state_dict(), args.run_dir / "actor_critic.pth")
    finally:
        env.close()


if __name__ == "__main__":
    main()
