"""Episodic REINFORCE with a learned state-value baseline for 2v2 endgames."""
import csv
import sys
from pathlib import Path

import torch

# Allow running this file directly as well as through src/dqn/main.py.
if not __package__:
    src = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(src), str(src / "dqn")]

from policy_gradient.policy_value import new_policy, save_config, seed_process, training_env, update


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

    # a finished battle has zero future return. Only a turn-limit cutoff bootstraps from V(s_T).
    target = 0.0 if ended else model(torch.as_tensor(state, dtype=torch.float32), with_value=True)[1].item()
    samples = []
    # work backwards for G_t. The policy update uses G_t - V(s_t) as the advantage.
    for state, mask, action, reward in reversed(trajectory):
        target = reward + gamma * target
        samples.append((state, mask, action, target))
    return samples, bool(info["won"])


def train(hp):
    from local_sim import simError

    seed_process(hp.seed)
    run_dir = Path(hp.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    env = training_env(hp)
    try:
        model = new_policy(env)
        save_config(hp, env)
        optimizer = torch.optim.Adam(model.parameters(), lr=hp.learning_rate)
        completed = skipped = wins = 0
        batch = []
        with (run_dir / "training.csv").open("x", newline="") as stream:
            log = csv.writer(stream)
            log.writerow(["episodes", "total_skipped", "batch_steps", "batch_wins", "loss"])
            while completed < hp.num_episodes:
                try:
                    samples, won = collect(env, model, hp.seed + completed + skipped, hp.discount_factor)
                except simError as exc:
                    skipped += 1
                    print(f"Skipped battle: {exc}", flush=True)
                    if skipped > max(10, (completed + skipped) // 10):
                        raise
                    continue
                batch.extend(samples)
                completed += 1
                wins += won
                if completed % 1000 == 0:
                    print(f"REINFORCE episodes {completed}/{hp.num_episodes}, skipped {skipped}", flush=True)
                if completed % hp.batch_episodes == 0 or completed == hp.num_episodes:
                    # take one on-policy update using the turns from this batch of battles
                    loss = update(model, optimizer, batch, hp)
                    log.writerow([completed, skipped, len(batch), wins, loss])
                    stream.flush()
                    batch.clear()
                    wins = 0
        torch.save(model.state_dict(), hp.RL_load_path)
    finally:
        env.close()
    print(f"Saved {hp.RL_load_path} after {completed} episodes")


if __name__ == "__main__":
    from policy_gradient.cli import main
    main(algorithm="reinforce")
