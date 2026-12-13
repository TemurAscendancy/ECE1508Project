"""Synchronous advantage actor-critic (A2C) with GAE for 2v2 endgames."""
import csv
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing.util import Finalize
from pathlib import Path

import torch

# Allow running this file directly as well as through src/dqn/main.py.
if not __package__:
    src = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(src), str(src / "dqn")]

from policy_gradient.policy_value import new_policy, save_config, seed_process, training_env, update


def gae_targets(transitions, gamma, lam):
    """Compute the A2C value targets V(s_t) + GAE within a worker's rollout."""
    advantage = 0.0
    samples = []
    for state, mask, action, reward, value, next_value, boundary in reversed(transitions):
        # the one-step TD error bootstraps from the critic's estimate for the next state
        delta = reward + gamma * next_value - value
        # accumulate TD errors backwards within this battle, stopping the trace at each reset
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
            # a terminal has zero future value. A turn-limit cutoff bootstraps from the last observation.
            next_value = 0.0 if ended else self.model(torch.as_tensor(obs, dtype=torch.float32), with_value=True)[1].item()
            transitions.append([state, mask, action, reward, value.item(), next_value, boundary])
            self.reward_sum += reward
            # keep unfinished battles so the same worker can continue them next rollout
            self.state, self.info = (None if boundary else obs), info
            if boundary:
                outcomes.append((bool(info["won"]), self.reward_sum))
        return gae_targets(transitions, gamma, lam), outcomes, skipped


def init_worker(hp, model, seed, stride):
    seed_process(seed)
    env = training_env(hp)
    Finalize(None, env.close, exitpriority=10)
    global worker
    worker = Worker(env, model, seed, stride)


def rollout(*args):
    return worker.collect(*args)


def train(hp):
    run_dir = Path(hp.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_process(hp.seed)
    # Construct from the same observation/action spaces as the evaluation loader.
    env = training_env(hp)
    try:
        model = new_policy(env).share_memory()
        save_config(hp, env)
    finally:
        env.close()
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.learning_rate)
    workers = min(hp.workers, hp.num_episodes)
    remaining = [hp.num_episodes // workers + int(i < hp.num_episodes % workers) for i in range(workers)]
    completed = skipped = total_steps = 0
    next_report = 1000
    with ExitStack() as stack:
        stream = stack.enter_context((run_dir / "training.csv").open("x", newline=""))
        episode_file = stack.enter_context((run_dir / "episodes.csv").open("x", newline=""))
        log, episodes = csv.writer(stream), csv.writer(episode_file)
        log.writerow(["episodes", "total_skipped", "batch_steps", "batch_wins", "loss"])
        episodes.writerow(["episode", "won", "reward"])
        # each process keeps its own battle simulator and reads the shared policy weights
        pools = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=mp.get_context("spawn"), initializer=init_worker,
            initargs=(hp, model, hp.seed + i, workers))) for i in range(workers)]
        while any(remaining):
            jobs = [(i, pool.submit(rollout, hp.steps, remaining[i], hp.discount_factor, hp.gae_lambda))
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
                loss = update(model, optimizer, samples, hp)
                total_steps += len(samples)
                log.writerow([completed, skipped, len(samples), wins, loss])
                stream.flush()
                episode_file.flush()
                if completed >= next_report:
                    print(f"A2C episodes {completed}/{hp.num_episodes}, skipped {skipped}", flush=True)
                    next_report += 1000
        torch.save(model.state_dict(), hp.RL_load_path)
    print(f"Saved {hp.RL_load_path} after {completed} episodes and {total_steps} transitions")


if __name__ == "__main__":
    from policy_gradient.cli import main
    main(algorithm="a2c")
