# Win rate of a search player, a lower bound of the max win rate. 
# At each decision it plays the policy's top-k actions in copies of the battle with new sim seeds (successive halving over --budget games) and picks the best one. 
# The policy also plays greedy on the same games, for a paired comparison.

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "dqn"))
sys.path.insert(0, str(here.parent / "endgame_env"))

OPPONENTS = ("bc", "sh", "mbp", "random")
_W = {}  # per-worker state


def init_worker(args, counter):
    import torch

    torch.set_num_threads(1)
    from Agent import make_policy_net
    from encoding import observation_length
    from endgame_env import EndgameDataset, EndgameEnv

    with counter.get_lock():
        wid = counter.value
        counter.value += 1
    data = EndgameDataset(args.data, split="val")
    env = EndgameEnv(data, max_turns=args.max_turns)
    net = make_policy_net(torch.load(args.policy, map_location="cpu"), env.actions, observation_length)
    net.eval()
    _W.update(env=env, net=net, rng=np.random.default_rng(args.seed * 1000 + wid), wid=wid, branches=0, rollouts=0, rollout_time=0.0, fails=0)


def logits_of(state, mask):
    """
    (625,) action logits of the policy, -1e9 for illegal actions (a q(s, a) network scores only the legal ones)
    """
    import torch
    from Agent import policy_logits

    with torch.no_grad():
        x = torch.as_tensor(state).reshape(1, -1)
        m = torch.as_tensor(np.asarray(mask, dtype=bool)).reshape(1, -1)
        return policy_logits(_W["net"], x, m)[0].numpy().astype(np.float64)


def greedy(state, mask):
    legal = np.flatnonzero(mask)
    return int(legal[np.argmax(logits_of(state, mask)[legal])])


async def refill_queues(players, sizes):
    """
    LocalBattle.close() empties poke-env's _battle_count_queue, which also removes the entry of the real
    battle. poke-env awaits queue.get() when a battle ends, so the real battle would then wait forever.
    """
    for side, player in players.items():
        while player._battle_count_queue.qsize() < sizes[side]:
            player._battle_count_queue.put_nowait(None)


def rollout(env, log, action, opp_spec):
    """
    Copy the current battle with a new sim seed, play the action, then the policy greedy to the end.
    Returns 1 (win), 0 (loss or truncated) or None (sim error)
    """
    from encoding import legal_actions
    from local_sim import LocalBattle, random_seed, run_sync, simError

    real = {"lb": env.lb, "tables": env.tables, "mask": env.mask, "last_hp": env.last_hp}
    side = env.side
    opp_side = "p2" if side == "p1" else "p1"
    fmt = env.data[0]["format"]
    players = {side: env.learners[side], opp_side: env.get_opponent(opp_side, opp_spec, fmt)}
    queue_sizes = {s: p._battle_count_queue.qsize() for s, p in players.items()}
    _W["branches"] += 1
    battle_id = f"w{_W['wid']}b{_W['branches']}"
    reseed = random_seed(random.Random(int(_W["rng"].integers(2**62))))
    branch = None
    t0 = time.time()
    try:
        branch = run_sync(LocalBattle.restore(env.bridge, players, {"format": fmt, "input_log": log}, battle_id, reseed, {side: False, opp_side: True}), env.loop)
        run_sync(branch.prompt(opp_side), env.loop)
        env.lb = branch
        env.tables, env.mask = legal_actions(env.battle, env.actions)
        if not env.mask[action]:
            _W["fails"] += 1
            return None  # the copy differs from the real battle (should not happen)
        state, _, ended, truncated, info = env.step(action)
        while not (ended or truncated):
            state, _, ended, truncated, info = env.step(greedy(state, info["action_mask"]))
        return int(bool(info["won"]))
    except simError:
        _W["fails"] += 1
        return None
    finally:
        if branch is not None:
            try:
                run_sync(branch.close(), env.loop)
            except Exception:
                pass
        run_sync(refill_queues(players, queue_sizes), env.loop)
        env.lb, env.tables, env.mask, env.last_hp = real["lb"], real["tables"], real["mask"], real["last_hp"]
        # The copy hooked the shared players to itself: hook them back to the real battle
        for s, player in env.lb.players.items():
            env.lb._hook(s, player)
            env.lb._set_request_handling(s, env.lb.auto[s])
        _W["rollouts"] += 1
        _W["rollout_time"] += time.time() - t0


def search_action(env, state, mask, opp_spec, top_k, budget):
    """
    Successive halving over the top-k candidates; returns the chosen action
    """
    from local_sim import run_sync

    legal = np.flatnonzero(mask)
    order = legal[np.argsort(-logits_of(state, mask)[legal])]
    cands = list(order if top_k <= 0 else order[:top_k])
    if len(cands) == 1 or budget <= 0:
        return int(cands[0])
    log = run_sync(env.lb.input_log(), env.loop)
    wins = {a: 0 for a in cands}
    games = {a: 0 for a in cands}
    rounds = max(1, int(np.ceil(np.log2(len(cands)))))
    alive = cands
    for r in range(rounds):
        per = max(1, budget // (rounds * len(alive)))
        for a in alive:
            for _ in range(per):
                res = rollout(env, log, int(a), opp_spec)
                #print("rollout", int(a), res)
                if res is not None:
                    wins[a] += res
                    games[a] += 1
        # Keep the better half (ties: the higher policy rank, which comes first in alive)
        score = {a: (wins[a] + 0.5) / (games[a] + 1) for a in alive}
        alive = sorted(alive, key=lambda a: -score[a])[:max(1, (len(alive) + 1) // 2)]
        #print("round", r, {int(a): (wins[a], games[a]) for a in alive})
    return int(alive[0])


def play(env, mode, ep, opp_spec, args):
    """
    One real game on eval pair ep; mode = "greedy" or "search". Returns 1 (win) or 0, None on a sim error
    """
    from local_sim import simError

    try:
        state, info = env.reset(seed=ep)
        done = False
        while not done:
            mask = info["action_mask"]
            if mode == "greedy":
                action = greedy(state, mask)
            else:
                action = search_action(env, state, mask, opp_spec, args.top_k, args.budget)
            state, _, ended, truncated, info = env.step(action)
            done = ended or truncated
        return int(bool(info["won"]))
    except simError:
        return None


def run_task(task):
    from eval_matrix import agent_spec

    opp, eps, args = task
    env = _W["env"]
    spec = agent_spec(opp, env.data)
    env.opponent = spec
    out = []
    t0 = time.time()
    for ep in eps:
        g = play(env, "greedy", ep, spec, args)
        s = play(env, "search", ep, spec, args)
        out.append((ep, g, s))
    return opp, out, time.time() - t0, _W["rollouts"], _W["rollout_time"], _W["fails"]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="~/vgc_endgames_ma")
    p.add_argument("--policy", required=True, help="policy for the candidates and the rollouts (joint or q(s, a) weights)")
    p.add_argument("--top_k", type=int, default=8, help="candidates for each decision (0 = all legal actions)")
    p.add_argument("--budget", type=int, default=128, help="simulated games for each decision")
    p.add_argument("--episodes", nargs=2, type=int, default=[1, 500], metavar=("FIRST", "LAST"), help="eval pairs: env.reset(seed=ep) for ep in FIRST..LAST (eval_matrix uses 1..500)")
    p.add_argument("--opponents", nargs="+", default=list(OPPONENTS))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--max_turns", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true", help="keep the games in --out and play only the others")
    args = p.parse_args()
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(out.with_suffix(".log"), "a")

    def log(text):
        print(text, flush=True)
        log_fh.write(text + "\n")
        log_fh.flush()

    def save(res):
        arr = {}
        for opp in res:
            rows = [(ep, *res[opp][ep]) for ep in sorted(res[opp])]
            arr[opp] = np.array([[ep, -1 if g is None else g, -1 if s is None else s] for ep, g, s in rows]).reshape(-1, 3)
        np.savez(out, **arr)
        return arr

    log(f"args: {vars(args)}")
    eps = list(range(args.episodes[0], args.episodes[1] + 1))
    res = {opp: {} for opp in args.opponents}
    if args.resume and out.exists():
        d = np.load(out)
        for opp in args.opponents:
            if opp in d.files:
                for ep, g, s in d[opp]:
                    res[opp][int(ep)] = (None if g < 0 else int(g), None if s < 0 else int(s))
        log(f"resume: {sum(len(v) for v in res.values())} games already in {out}")
    tasks = []
    for opp in args.opponents:
        todo = [ep for ep in eps if ep not in res[opp]]
        tasks += [(opp, todo[i:i + args.chunk], args) for i in range(0, len(todo), args.chunk)]
    t0 = time.time()
    counter = mp.get_context("spawn").Value("i", 0)
    with mp.get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=(args, counter)) as pool:
        for n, (opp, games, dt, rollouts, rtime, fails) in enumerate(pool.imap_unordered(run_task, tasks), 1):
            for ep, g, s in games:
                res[opp][ep] = (g, s)
            if n % 10 == 0 or n == len(tasks):
                save(res)  # a stopped run keeps these games (--resume)
                done = sum(len(v) for v in res.values())
                log(f"{n}/{len(tasks)} tasks, {done} pairs, {(time.time() - t0) / 60:.1f} min (last task {dt:.0f}s; "
                    f"worker: {rollouts} rollouts, {1000 * rtime / max(rollouts, 1):.0f} ms each, {fails} failed)")
    arr = save(res)
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    means = []
    for opp in args.opponents:
        a = arr[opp]
        ok = (a[:, 1] >= 0) & (a[:, 2] >= 0)
        g, s = a[ok, 1], a[ok, 2]
        d = s - g
        se = d.std(ddof=1) / np.sqrt(len(d))
        log(f"{opp:7s} n {ok.sum()}  greedy {g.mean():.3f}  search {s.mean():.3f}  search - greedy {d.mean():+.3f} (±{1.96 * se:.3f})")
        means.append((g.mean(), s.mean()))
    log(f"mean    greedy {np.mean([m[0] for m in means]):.3f}  search {np.mean([m[1] for m in means]):.3f}")
