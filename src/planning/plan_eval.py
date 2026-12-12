
# get win rate of the world model / scuffed monte caro tree search approach
# # each eval pair (env.reset(seed=ep), the pairs of eval_matrix.py) is played twice by the learner side:
#   greedy  the prior's best legal action (BCSP; joint or q(s, a) network)
#   plan    the planner: prior candidates, rollouts in forks of the sim vs the opponent model, MPPI reweighting
# the opponent model is the prior itself (BCSP self-model), or with --mixture an adaptive Bayesian mixture of agents.
# the real opponents (--opponents) are any of: bc, sh, mbp, random (vgc-bench agents); bcsp (the prior's own weights,
# greedy); or a path to a saved .pth policy (joint or q(s, a), read from the weights), played greedy.

# e.g. python src/planning/plan_eval.py --data <DATA_DIR> --prior <RUN>/final_weights.pth \
#          --budget 96 --top_k 6 --out <OUT_DIR>/plan_b96.npz
#      add --mixture bcsp bc sh mbp random for the adaptive opponent model (a Bayesian mixture of agents, updated with
#      the opponent's real orders of this endgame)
#      --opponents bc sh mbp random bcsp <OTHER>.pth   also plays the prior and another saved policy as the opponent

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# the project folders, for the imports inside the worker functions below. those import torch, poke-env and
# vgc-bench only in the workers, so the main process (which only hands out tasks and saves results) stays small
here = Path(__file__).resolve().parent
for folder in (here, here.parent / "dqn", here.parent / "endgame_env", here.parent / "data_extraction_and_analysis"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

OPPONENTS = ("bc", "sh", "mbp", "random")
DEC_COLS = ("ep", "decision", "n_legal", "n_cands", "n_opp", "rollouts", "errors", "ms", "override", "q_chosen", "q_greedy")
_W = {}  # per-worker state


def make_planner(args, wid):
    from wm_planner import Planner, load_policy

    prior = load_policy(args.prior)
    planner = Planner(
        prior, budget=args.budget, top_k=args.top_k, iters=args.iters, init_sweeps=args.init_sweeps,
        opp_mass=args.opp_mass, opp_max=args.opp_max, opp_first=args.opp_first, rollout_temp=args.rollout_temp,
        opp_temp=args.opp_temp, prior_temp=args.prior_temp, lam=args.lam, beta=args.beta, kappa=args.kappa,
        act=args.act, act_temp=args.act_temp, select=args.select,
        max_turns=args.max_turns, copy_method=args.copy,
        opp_spread=args.opp_spread, generic_evs=args.generic_evs, generic_nature=args.generic_nature,
        seed=args.seed * 1000 + wid,
    )
    return planner


def init_worker(args, counter):
    import torch
    from endgame_env import EndgameDataset, EndgameEnv

    torch.set_num_threads(1)

    with counter.get_lock():
        wid = counter.value
        counter.value += 1
    e_dataset = EndgameDataset(args.data, split=args.split)
    endgame_env = EndgameEnv(e_dataset, max_turns=args.max_turns)
    _W.update(env=endgame_env, planner=make_planner(args, wid), wid=wid, args=args)


def record_choices(player):
    # record for bayesian mixture
    if getattr(player, "_recorded", None) is None:
        orig = player.choose_move

        def choose_move(battle, _orig=orig, _player=player):
            order = _orig(battle)
            _player._recorded.append((battle.turn, getattr(order, "message", None)))
            return order

        player._recorded = []
        player.choose_move = choose_move
    player._recorded.clear()
    return player


def get_mixture(env, planner, side):
    # mixture of experts
    from eval_matrix import agent_spec
    from vgc_bench_agents import make_agent, resolve_spec
    from wm_planner import AgentModel, MixtureModel, PolicyModel

    mixes = _W.setdefault("mixtures", {})
    if side not in mixes:
        args = _W["args"]
        fmt = env.data[0]["format"]
        names, models = [], []
        for name in args.mixture:
            if name == "bcsp":
                models.append(PolicyModel(planner.prior.net, planner.spec, args.opp_temp))  # the prior itself
            else:
                player = make_agent(resolve_spec(agent_spec(name, env.data)), side, fmt, env.loop,
                                    shared_policy=env.bc_policy)
                if name == "bc" and env.bc_policy is None:
                    env.bc_policy = player.policy  # one bc network per worker
                models.append(AgentModel(player, name, planner.spec, n_samples=args.mix_bc_samples))
            names.append(name)
        mixes[side] = MixtureModel(names, models, args.mix_prior, args.mix_eps, planner.spec)
    return mixes[side]


def play(env, planner, mode, ep):
    # returns 1 on win, 0 on loss, None on error
    import torch
    from local_sim import sides, simError
    from net_player import legal_scores
    from wm_planner import other_side, side_needs_move

    torch.manual_seed(ep)
    random.seed(ep)
    np.random.seed(ep)
    rows = []
    mixture = mode == "plan" and bool(_W["args"].mixture)
    if mixture:
        fmt = env.data[0]["format"]
        for s_ in sides: 
            record_choices(env.get_opponent(s_, env.opponent, fmt))
    try:
        state, info = env.reset(seed=ep)
        if mixture:
            opp_side = other_side[env.side]
            opp_player = env.lb.players[opp_side]
            mix = get_mixture(env, planner, opp_side)
            mix.reset()  # evidence only from this endgame
            planner.opp = mix
        done = False
        k = 0
        while not done:
            mask = info["action_mask"]
            if mode == "greedy":
                legal, s = legal_scores(planner.prior.net, state, mask)
                action = int(legal[np.argmax(s)])
            else:
                rngs = (torch.get_rng_state(), random.getstate(), np.random.get_state())
                if mixture:
                    # the components' distributions 
                    if side_needs_move(env.lb, opp_side):
                        mix.prepare(env.lb.battle(opp_side))
                    else:
                        mix.root = None
                    w_before = mix.w.copy()
                action, st = planner.plan(env)
                torch.set_rng_state(rngs[0])
                random.setstate(rngs[1])
                np.random.set_state(rngs[2])
                rows.append([ep, k, st["n_legal"], st["n_cands"], st["n_opp"], st["rollouts"], st["errors"], st["ms"],
                             int(action != st["greedy"]), st["q_chosen"], st["q_greedy"]])
            state, _, ended, truncated, info = env.step(action)
            if mixture:
                # Bayes update with the opponent's real order of the turn just played
                _W["post_rows"].append([ep, k, *w_before])
                if mix.root is not None:
                    msgs = []
                    for t, m in opp_player._recorded:
                        if t == mix.root["turn"]:
                            msgs.append(m)
                    
                    if not msgs:
                        _W["obs"][2] += 1
                    elif mix.observe(msgs[0]):
                        _W["obs"][0] += 1
                    else:
                        _W["obs"][1] += 1
            done = ended or truncated
            k += 1
        return int(bool(info["won"])), rows
    except simError:
        print(f"ep {ep} simError: {state}")
        return None, rows

def run_task(task):
    from eval_matrix import agent_spec, net_opponent

    opp, eps = task
    env, planner = _W["env"], _W["planner"]
    # bcsp: the prior network (greedy); a .pth path: that saved policy (greedy)
    if opp == "bcsp":
        env.opponent = net_opponent(env, _W["args"].prior)
    elif opp.endswith(".pth"):
        env.opponent = net_opponent(env, opp)
    else:
        env.opponent = agent_spec(opp, env.data)
    _W["post_rows"] = []
    _W["obs"] = [0, 0, 0]  # mixture updates: matched, order outside our actions, no recorded order
    out, decs = [], []
    t0 = time.time()
    for ep in eps:
        g, _ = play(env, planner, "greedy", ep)
        s, rows = play(env, planner, "plan", ep)
        out.append((ep, g, s))
        decs += rows
    extra = {"post": _W["post_rows"], "obs": tuple(_W["obs"])}
    return opp, out, decs, time.time() - t0, extra


def summarize(res, decs, opponents, log):
    means = []
    for opp in opponents:
        rows = []
        for (g, s) in res[opp].values():
            if g is not None and s is not None:
                rows.append((g, s))
        if len(rows) == 0:
            continue
        g, s = np.array(rows, dtype=np.float64).T
        d = s - g
        if len(d) > 1:
            se = d.std(ddof=1) / np.sqrt(len(d))
        else:
            se = float("nan")
        line = f"{opp:7s} n {len(d):4d}  greedy {g.mean():.3f}  plan {s.mean():.3f}  plan - greedy {d.mean():+.3f} (±{1.96 * se:.3f})"
        D = np.array(decs[opp]).reshape(-1, len(DEC_COLS))
        if len(D):
            c = {}
            for i, k in enumerate(DEC_COLS):
                c[k] = i
            searched = D[:, c["n_cands"]] > 1
            if searched.any():
                override = D[searched, c["override"]].mean()
            else:
                override = 0.0
            line += (f"  | {len(D)} decisions, {searched.mean():.2f} searched, override {override:.2f}, "
                     f"{D[:, c['ms']].mean() / 1000:.2f} s/decision, "
                     f"{D[:, c['rollouts']].sum() / max(D[:, c['ms']].sum() / 1000, 1e-9):.0f} rollouts/s, "
                     f"{int(D[:, c['errors']].sum())} rollout errors")
        log(line)
        means.append((g.mean(), s.mean()))
    if means:
        greedy_means = []
        plan_means = []
        for pair in means:
            greedy_means.append(pair[0])
            plan_means.append(pair[1])
        log(f"mean    greedy {np.mean(greedy_means):.3f}  plan {np.mean(plan_means):.3f}")


def summarize_posterior(post, obs, names, opponents, log):
    #"""
    #Mean weight of each component before our 1st / 2nd / 3rd decision, per eval opponent
    #"""
    for opp in opponents:
        P = np.array(post[opp], dtype=np.float64).reshape(-1, 2 + len(names))
        if not len(P):
            continue
        m, u, nr = obs[opp]
        log(f"posterior vs {opp}: {m} updates, {u} orders outside our actions, {nr} turns without a recorded order")
        for k in range(3):
            rows = P[P[:, 1] == k, 2:]
            if len(rows):
                parts = []
                for name, weight in zip(names, rows.mean(axis=0)):
                    parts.append(f"{name} {weight:.2f}")
                log(f"    before decision {k + 1} (n {len(rows):4d}): " + "  ".join(parts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="~/vgc_endgames_ma_4teams")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--prior", required=True)
    p.add_argument("--mixture", nargs="+", default=[], choices=("bcsp",) + OPPONENTS, metavar="COMPONENT")
    p.add_argument("--mix_prior", nargs="+", type=float)
    p.add_argument("--mix_eps", type=float, default=0.05)
    p.add_argument("--mix_bc_samples", type=int, default=64)
    p.add_argument("--qsa", action="store_true")
    # search
    p.add_argument("--budget", type=int, default=96)
    p.add_argument("--top_k", type=int, default=6)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--init_sweeps", type=int, default=2)
    p.add_argument("--opp_first", choices=("stratified", "sampled"), default="stratified")
    p.add_argument("--opp_mass", type=float, default=0.9)
    p.add_argument("--opp_max", type=int, default=4)
    p.add_argument("--rollout_temp", type=float, default=0.0)
    p.add_argument("--opp_temp", type=float, default=1.0)
    p.add_argument("--prior_temp", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--act", choices=("argmax", "sample"), default="argmax")
    p.add_argument("--act_temp", type=float, default=0.05)
    p.add_argument("--select", choices=("score", "mppi"), default="score")
    p.add_argument("--copy", choices=("pickle", "deepcopy"), default="pickle")
    p.add_argument("--opp_spread", choices=("true", "generic"), default="true")
    p.add_argument("--generic_evs", type=int, default=11)
    p.add_argument("--generic_nature", default="Serious")
    # eval
    p.add_argument("--episodes", nargs=2, type=int, default=[1, 200], metavar=("FIRST", "LAST"))
    p.add_argument("--opponents", nargs="+", default=list(OPPONENTS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--max_turns", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.data = os.path.expanduser(args.data)
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(out.with_suffix(".log"), "a")

    def log(text):
        print(text, flush=True)
        log_fh.write(text + "\n")
        log_fh.flush()

    names = list(args.mixture)
    # per eval opponent
    res = {}
    decs = {}
    post = {}
    obs = {}
    for opp in args.opponents:
        res[opp] = {}
        decs[opp] = []
        post[opp] = []
        obs[opp] = np.zeros(3, dtype=np.int64)

    def save():
        arr = {}
        for opp in args.opponents:
            # one row per episode: [ep, greedy result, plan result], -1 for a game lost to a sim error
            rows = []
            for ep in sorted(res[opp]):
                g, s = res[opp][ep]
                if g is None:
                    g = -1
                if s is None:
                    s = -1
                rows.append([ep, g, s])
            arr[opp] = np.array(rows).reshape(-1, 3)  # reshape keeps the (0, 3) shape when there are no games yet
            arr[f"dec_{opp}"] = np.array(decs[opp], dtype=np.float64).reshape(-1, len(DEC_COLS))
            if names:
                arr[f"post_{opp}"] = np.array(post[opp], dtype=np.float64).reshape(-1, 2 + len(names))
        arr["dec_cols"] = np.array(DEC_COLS)
        arr["split"] = np.array(args.split)
        if names:
            arr["mix_names"] = np.array(names)
        np.savez(out, **arr)

    log(f"args: {vars(args)}")
    if args.resume and out.exists():
        d = np.load(out)
        if "split" in d.files:
            old_split = str(d["split"])
        else:
            old_split = "val"  # files from before --split are val
        if old_split != args.split:
            raise SystemExit(f"{out} holds {old_split} games; --split is {args.split}")
        for opp in args.opponents:
            if opp in d.files:
                for ep, g, s in d[opp]:
                    if g < 0:
                        g_res = None
                    else:
                        g_res = int(g)
                    if s < 0:
                        s_res = None
                    else:
                        s_res = int(s)
                    res[opp][int(ep)] = (g_res, s_res)
                decs[opp] = d[f"dec_{opp}"].tolist()
                if f"post_{opp}" in d.files:
                    post[opp] = d[f"post_{opp}"].tolist()
        n_games = 0
        for v in res.values():
            n_games += len(v)
        log(f"resume: {n_games} games already in {out}")
    eps = list(range(args.episodes[0], args.episodes[1] + 1))
    tasks = []
    for opp in args.opponents:
        todo = []
        for ep in eps:
            if ep not in res[opp]:
                todo.append(ep)
        for i in range(0, len(todo), args.chunk):
            tasks.append((opp, todo[i:i + args.chunk]))
    t0 = time.time()
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(args, counter)) as pool:
        for n, (opp, games, rows, dt, extra) in enumerate(pool.imap_unordered(run_task, tasks), 1):
            post[opp] += extra["post"]
            obs[opp] += np.array(extra["obs"])
            for ep, g, s in games:
                res[opp][ep] = (g, s)
            decs[opp] += rows
            if n % 5 == 0 or n == len(tasks):
                save()  # a stopped run keeps these games (--resume)
                done = 0
                for v in res.values():
                    done += len(v)
                log(f"{n}/{len(tasks)} tasks, {done} pairs, {(time.time() - t0) / 60:.1f} min (last task {dt:.0f}s)")
    save()
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    summarize(res, decs, args.opponents, log)
    if names:
        summarize_posterior(post, obs, names, args.opponents, log)


if __name__ == "__main__":
    main()
