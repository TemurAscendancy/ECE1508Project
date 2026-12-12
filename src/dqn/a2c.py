"""Synchronous CPU A2C with independent Showdown workers and masked actions."""
import argparse
import csv
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing.util import Finalize
from pathlib import Path

import numpy as np
import torch

from actor_critic import ActorCritic, update


def gae_targets(transitions, gamma, lam):
    """Store V + GAE for the shared actor/critic update, stopping at resets."""
    advantage = 0.0
    samples = []
    for state, mask, action, reward, value, next_value, boundary in reversed(transitions):
        # one-step TD error: how much better this turn was than V(state) predicted
        delta = reward + gamma * next_value - value
        # work backwards within this battle; end the trace at a reset or the end of the rollout
        advantage = delta + (0.0 if boundary else gamma * lam * advantage)
        # update() subtracts V(state) from this target to recover the actor's advantage
        samples.append((state, mask, action, value + advantage))
    return samples


class Worker:
    def __init__(self, env, model, seed, stride):
        self.env = env
        self.model = model
        self.seed = seed
        self.stride = stride
        self.state = None

    @torch.no_grad()
    def collect(self, steps, quota, gamma, lam):
        from local_sim import simError

        transitions = []
        outcomes = []
        skipped = 0
        for _ in range(steps):
            if len(outcomes) == quota:
                break
            try:
                if self.state is None:
                    seed = self.seed
                    # workers take turns in the seed sequence, e.g. worker 0 uses 0, 4, 8 with four workers and seed 0
                    self.seed += self.stride
                    self.state, self.info = self.env.reset(seed=seed)
                    self.reward_sum = 0.0
                state = torch.as_tensor(self.state, dtype=torch.float32)
                mask = torch.as_tensor(self.info["action_mask"], dtype=torch.bool)
                policy, value = self.model.policy(state, mask)
                action = policy.sample().item()
                obs, reward, ended, truncated, info = self.env.step(action)
            except simError as exc:
                skipped += 1
                print(f"Skipped battle: {exc}", flush=True)
                # Bootstrap the preceding valid transition but stop its trace here.
                if transitions:
                    transitions[-1][-1] = True
                self.state = None
                continue
            boundary = ended or truncated
            # a true terminal has zero future value; a turn-limit cutoff still bootstraps from the last observation
            next_value = 0.0 if ended else self.model(torch.as_tensor(obs, dtype=torch.float32))[1].item()
            transitions.append([state, mask, action, reward, value.item(), next_value, boundary])
            self.reward_sum += reward
            # keep unfinished battles so the same worker can continue them next rollout
            self.state, self.info = (None if boundary else obs), info
            if boundary:
                outcomes.append((bool(info["won"]), self.reward_sum))
        return gae_targets(transitions, gamma, lam), outcomes, skipped


def init_worker(data, model, seed, stride, train_split="train"):
    from endgame_env import EndgameEnv

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = EndgameEnv(data, split=train_split)
    Finalize(None, env.close, exitpriority=10)
    global worker
    worker = Worker(env, model, seed, stride)


def rollout(*args):
    return worker.collect(*args)


def main():
    from endgame_env import EndgameEnv

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="original checkpoint corpus; use its hashed train split")
    source.add_argument("--train-data", help="team's preselected training JSONL file or directory; use all its records")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.workers, args.steps, args.episodes, args.lr) <= 0 or not 0 <= args.gae_lambda <= 1:
        parser.error("supply positive sizes and lr, and a GAE lambda in [0, 1]")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    # Construct from the same observation/action spaces as the evaluation loader.
    data = args.train_data or args.data
    train_split = None if args.train_data else "train"
    env = EndgameEnv(data, split=train_split)
    try:
        model = ActorCritic(env).share_memory()
    finally:
        env.close()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    workers = min(args.workers, args.episodes)
    remaining = [args.episodes // workers + int(i < args.episodes % workers) for i in range(workers)]
    completed = skipped = total_steps = 0
    with ExitStack() as stack:
        stream = stack.enter_context((args.run_dir / "training.csv").open("x", newline=""))
        episode_file = stack.enter_context((args.run_dir / "episodes.csv").open("x", newline=""))
        log, episodes = csv.writer(stream), csv.writer(episode_file)
        log.writerow(["episodes", "total_skipped", "batch_steps", "batch_wins", "loss"])
        episodes.writerow(["episode", "won", "reward"])
        # each process keeps its own battle simulator and reads the shared policy weights
        pools = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=mp.get_context("spawn"), initializer=init_worker,
            initargs=(data, model, args.seed + i, workers, train_split))) for i in range(workers)]
        while any(remaining):
            jobs = [(i, pool.submit(rollout, args.steps, remaining[i], 0.99, args.gae_lambda))
                    for i, pool in enumerate(pools) if remaining[i]]
            samples = []
            wins = 0
            for i, job in jobs:
                chunk, outcomes, errors = job.result()
                samples.extend(chunk)
                skipped += errors
                remaining[i] -= len(outcomes)
                for won, reward in outcomes:
                    completed += 1
                    wins += won
                    episodes.writerow([completed, int(won), reward])
            if skipped > max(10, (completed + skipped) // 10):
                raise RuntimeError(f"Too many skipped battles: {skipped} after {completed} completions")
            if samples:
                # all workers have returned. update the shared weights once before collecting more turns
                loss = update(model, optimizer, samples)
                total_steps += len(samples)
                log.writerow([completed, skipped, len(samples), wins, loss])
                stream.flush()
                episode_file.flush()
        torch.save(model.state_dict(), args.run_dir / "a2c.pth")
    print(f"Saved a2c.pth after {completed} episodes and {total_steps} transitions")


if __name__ == "__main__":
    main()
