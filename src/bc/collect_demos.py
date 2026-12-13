# Collect behaviour cloning demos: an expert (vgc-bench bc / sh / mbp) plays the learner side of the train endgames against the original opponent. 
# Each decision is saved as (obs, joint action, legal mask) with the outcome of its episode.

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "endgame_env"))
sys.path.insert(0, str(here.parent / "dqn"))


def move_of(i):
    """
    poke-env per slot index -> (gimmick, move), None for pass / switch
    """
    if i < 7:
        return None
    gimmick, rest = divmod(i - 7, 20)
    return gimmick, rest // 5


def order_to_joint(order, env):
    """
    The expert's poke-env order -> our joint action index, None if our layout can't express it
    """
    from poke_env.environment import DoublesEnv

    try:
        pe = DoublesEnv.order_to_action(order, env.battle)
    except Exception:
        return None
    slots = []
    for pos in range(2):
        i = int(pe[pos])
        table = env.tables[pos]
        found = None
        for ours, theirs in table.items():
            if theirs == i:
                found = ours
                break
        if found is None and move_of(i) is not None:
            # Same move and gimmick with a target we fold away (e.g. a spread move sent with a target)
            for ours, theirs in table.items():
                if move_of(theirs) == move_of(i):
                    found = ours
                    break
        if found is None:
            return None
        slots.append(found)
    action = slots[0] * env.actions.slot_actions + slots[1]
    if not env.mask[action]:
        return None
    return action


def worker(args, wid, n_episodes, out_path):
    import torch

    torch.set_num_threads(1)
    from encoding import decode, encode_obs
    from endgame_env import EndgameDataset, EndgameEnv
    from eval_matrix import agent_order, agent_spec
    from local_sim import run_sync, simError

    data = EndgameDataset(args.data, split="train", max_records=args.max_records)
    env = EndgameEnv(data, max_turns=args.max_turns)
    spec = dict(agent_spec(args.expert, data))
    if args.deterministic:
        spec["deterministic"] = True

    obs, actions, masks, episode, outcome = [], [], [], [], []
    stats = {"decisions": 0, "unmapped": 0, "folded": 0, "errors": 0, "win": 0, "loss": 0, "trunc": 0}
    t0 = time.time()
    for ep in range(n_episodes):
        steps = []
        try:
            if ep == 0:
                state, info = env.reset(seed=args.seed * 1000 + wid)
            else:
                state, info = env.reset()
            done = False
            truncated = False
            while not done:
                order = agent_order(env, args.expert, spec)
                label = order_to_joint(order, env)
                #print("order", order.message, "label", label)
                stats["decisions"] += 1
                if label is None:
                    stats["unmapped"] += 1
                else:
                    steps.append((state, label, info["action_mask"].copy()))
                    # Sanity check: our label decodes back to the expert's order
                    # (differs only when a target was folded away, see order_to_joint)
                    if decode(label, env.tables, env.battle, env.actions).message != order.message:
                        stats["folded"] += 1
                env.lb.submit(env.side, order.message)
                run_sync(env.advance(), env.loop)
                ended = env.lb.ended
                truncated = not ended and env.battle.turn - env.start_turn >= env.max_turns
                state, info = encode_obs(env.battle), env.info()
                done = ended or truncated
        except simError:
            stats["errors"] += 1
            continue

        if info["won"]:
            result = 1
            stats["win"] += 1
        elif info["won"] is False:
            result = -1
            stats["loss"] += 1
        else:
            result = 0
            stats["trunc"] += 1
        for s, a, m in steps:
            obs.append(s)
            actions.append(a)
            masks.append(m)
            episode.append(wid * 10**7 + ep)
            outcome.append(result)

        if (ep + 1) % 250 == 0:
            print(f"[worker {wid}] {ep + 1}/{n_episodes} episodes, {len(actions)} samples, {time.time() - t0:.0f}s | {stats}", flush=True)

    env.close()
    np.savez_compressed(
        out_path,
        obs=np.array(obs, dtype=np.float32),
        actions=np.array(actions, dtype=np.int16),
        masks=np.array(masks, dtype=np.bool_),
        episode=np.array(episode, dtype=np.int64),
        outcome=np.array(outcome, dtype=np.int8),
    )
    print(f"[worker {wid}] done: {len(actions)} samples in {out_path} | {stats}", flush=True)
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="~/vgc_endgames_ma")
    p.add_argument("--expert", default="bc", choices=["bc", "sh", "mbp", "random"])
    p.add_argument("--deterministic", action="store_true", help="bc expert: take its argmax action")
    p.add_argument("--episodes", type=int, default=20000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max_records", type=int)
    p.add_argument("--max_turns", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    per_worker = [args.episodes // args.workers + (w < args.episodes % args.workers) for w in range(args.workers)]
    jobs = [(args, w, per_worker[w], str(out_dir / f"shard_{w}.npz")) for w in range(args.workers)]

    t0 = time.time()
    # spawn: each worker gets its own event loop thread and node sim
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.starmap(worker, jobs)

    total = {}
    for r in results:
        for k, v in r.items():
            total[k] = total.get(k, 0) + v
    print(f"done in {time.time() - t0:.0f}s: {total}")
    print(f"expert win rate {total['win'] / max(1, total['win'] + total['loss'] + total['trunc']):.3f}, "
          f"unmapped decisions {total['unmapped'] / max(1, total['decisions']):.4f}, "
          f"folded targets {total['folded'] / max(1, total['decisions']):.4f}")
