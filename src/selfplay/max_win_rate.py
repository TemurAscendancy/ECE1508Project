# Count the unwinnable eval endgames and bound the max win rate. Each (endgame, side) pair is played 
# --tries times against each opponent with 4 learner modes (greedy, sampled at T = 1 and T = 2, uniform random), 
# and a pair with 0 wins is unwinnable.

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "dqn"))
sys.path.insert(0, str(here.parent / "endgame_env"))

MODES = ("greedy", "t1", "t2", "uniform")
OPPONENTS = ("bc", "sh", "mbp", "random")
SIDES = ("p1", "p2")
_W = {}  # per-worker state


def eval_pairs(n_records, n_pairs):
    """
    The same (record index, side) pairs as env.reset(seed=ep) in eval_matrix.py (gym seeds with PCG64(SeedSequence(ep)))
    """
    pairs = []
    for ep in range(1, n_pairs + 1):
        rng = np.random.default_rng(ep)
        index = int(rng.integers(n_records))
        side = SIDES[int(rng.integers(2))]
        pairs.append((index, side))
    return pairs


def init_worker(args, counter):
    import torch

    torch.set_num_threads(1)
    from Agent import DQN
    from encoding import ActionSpec, observation_length
    from endgame_env import EndgameDataset, EndgameEnv

    with counter.get_lock():
        wid = counter.value
        counter.value += 1
    data = EndgameDataset(args.data, split="val")
    env = EndgameEnv(data, max_turns=args.max_turns)
    net = DQN(ActionSpec().n_actions, observation_length)
    net.load_state_dict(torch.load(args.policy, map_location="cpu"))
    net.eval()
    _W.update(env=env, net=net, rng=np.random.default_rng(args.seed * 1000 + wid), first=True, wid=wid)


def choose(mode, state, mask, rng):
    import torch

    legal = np.flatnonzero(mask)
    if mode == "uniform":
        return int(rng.choice(legal))
    with torch.no_grad():
        logits = _W["net"](torch.as_tensor(state)).numpy().astype(np.float64)
    if mode == "greedy":
        return int(legal[np.argmax(logits[legal])])
    z = logits[legal] / (2.0 if mode == "t2" else 1.0)
    p = np.exp(z - z.max())
    return int(rng.choice(legal, p=p / p.sum()))


def run_task(task):
    """
    task = (opponent, [(pair id, record index, side), ...], tries) -> wins and games for each pair and mode
    """
    from eval_matrix import agent_spec
    from local_sim import simError

    opp, pairs, tries = task
    env, rng = _W["env"], _W["rng"]
    env.opponent = agent_spec(opp, env.data)
    wins = np.zeros((len(pairs), len(MODES)), dtype=np.int32)
    games = np.zeros((len(pairs), len(MODES)), dtype=np.int32)
    errors = 0
    for k, (pid, index, side) in enumerate(pairs):
        for t in range(tries):
            m = t % len(MODES)
            try:
                options = {"index": index, "side": side}
                if _W["first"]:
                    state, info = env.reset(seed=int(rng.integers(2**31)), options=options)
                    _W["first"] = False
                else:
                    state, info = env.reset(options=options)
                done = False
                while not done:
                    action = choose(MODES[m], state, info["action_mask"], rng)
                    state, _, ended, truncated, info = env.step(action)
                    done = ended or truncated
            except simError:
                errors += 1
                continue
            games[k, m] += 1
            wins[k, m] += bool(info["won"])
    return opp, [p[0] for p in pairs], wins, games, errors


def wilson_upper(k, n, z=1.96):
    """
    95% upper confidence limit of a binomial proportion k / n
    """
    n = np.maximum(n, 1)
    p = k / n
    return np.minimum(1.0, (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def summarize(wins, games, log):
    """
    wins, games: (opponent, pair, mode).
    The bounds of the max win rate (the 500 pairs are a fixed set, so only the game randomness counts):
      lower      = the best achievable estimate (greedy, or the split-half best mode) - 1.96 standard errors
      estimate   = the same value
      luck upper = mean over pairs of the 95% upper limit (Wilson) of the best mode's win frequency:
                   the limit if no strategy is much better than the 4 modes of the search
      hard upper = 1 - unwinnable fraction: perfect play wins every winnable pair every time (ignores luck)
    The split-half "best mode" needs two halves of the games of each mode; the counts cannot separate
    the games, so it draws a random half of the wins (hypergeometric) instead
    """
    rng = np.random.default_rng(0)
    rows = {}
    for o, opp in enumerate(OPPONENTS):
        w, g = wins[o], games[o]
        n_pairs = len(w)
        idx = np.arange(n_pairs)
        total_w = w.sum(1)
        unwinnable = int((total_w == 0).sum())
        always = int((w.sum(1) == g.sum(1)).sum())
        rate = w / np.maximum(g, 1)
        # split-half: half A picks the mode, half B scores it
        ga = g // 2
        wa = rng.hypergeometric(w, np.where(g > 0, g - w, 1), np.maximum(ga, 1)) * (ga > 0)  # guard: no games
        pick = np.argmax(wa / np.maximum(ga, 1), axis=1)
        wb, gb = (w - wa)[idx, pick], (g - ga)[idx, pick]
        pb = wb / np.maximum(gb, 1)
        best_mode = float(pb.mean())
        best_se = float(np.sqrt(np.sum(pb * (1 - pb) / np.maximum(gb, 1))) / n_pairs)
        greedy = rate[:, 0]
        greedy_se = float(np.sqrt(np.sum(greedy * (1 - greedy) / np.maximum(g[:, 0], 1))) / n_pairs)
        if best_mode - 1.96 * best_se > greedy.mean() - 1.96 * greedy_se:
            est, se, src = best_mode, best_se, "best mode"
        else:
            est, se, src = float(greedy.mean()), greedy_se, "greedy"
        top = np.argmax(rate, axis=1)
        luck_upper = float(np.where(total_w == 0, 0.0, wilson_upper(w[idx, top], g[idx, top])).mean())
        # Slack for the unwinnable test: 0 wins in all tries still allows a small win probability
        slack = float(wilson_upper(np.zeros(1), g.sum(1)[:1])[0])
        hard_upper = 1 - unwinnable / n_pairs + unwinnable / n_pairs * slack
        rows[opp] = {
            "unwinnable": unwinnable, "always_won": always, "greedy": float(greedy.mean()), "best_mode": best_mode,
            "lower": est - 1.96 * se, "estimate": est, "luck_upper": luck_upper, "hard_upper": hard_upper,
        }
        log(f"{opp:7s} unwinnable {unwinnable:3d}/{n_pairs}  won in all tries {always:3d}  | greedy {greedy.mean():.3f} "
            f"(±{1.96 * greedy_se:.3f})  best mode split-half {best_mode:.3f} (±{1.96 * best_se:.3f})  | max win rate: "
            f"lower {rows[opp]['lower']:.3f}  estimate {est:.3f} ({src})  luck upper {luck_upper:.3f}  "
            f"hard upper {hard_upper:.3f}  | modes " + " ".join(f"{m} {rate[:, i].mean():.3f}" for i, m in enumerate(MODES)))
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("unwinnable", "greedy", "best_mode", "lower", "estimate", "luck_upper", "hard_upper")}
    log(f"mean    unwinnable {mean['unwinnable']:.1f}  greedy {mean['greedy']:.3f}  best mode {mean['best_mode']:.3f}  | "
        f"max win rate: lower {mean['lower']:.3f}  estimate {mean['estimate']:.3f}  luck upper {mean['luck_upper']:.3f}  "
        f"hard upper {mean['hard_upper']:.3f}")
    # Unwinnable against all 4 opponents
    all4 = int(np.all(wins.sum(2) == 0, axis=0).sum())
    log(f"unwinnable against all 4 opponents: {all4}/{wins.shape[1]}")
    # Distribution of the best mode's win frequency (how much of the outcome is luck)
    best = (wins / np.maximum(games, 1)).max(2)
    edges = [0, 1e-9, 0.1, 0.3, 0.5, 0.7, 0.9, 1 - 1e-9, 1.0001]
    names = ["0", "(0,0.1)", "[0.1,0.3)", "[0.3,0.5)", "[0.5,0.7)", "[0.7,0.9)", "[0.9,1)", "1"]
    for o, opp in enumerate(OPPONENTS):
        counts = np.histogram(best[o], bins=edges)[0]
        log(f"{opp:7s} best-mode win frequency: " + "  ".join(f"{n}: {c}" for n, c in zip(names, counts)))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="~/vgc_endgames_ma")
    p.add_argument("--policy", required=True, help="policy for the greedy / t1 / t2 modes (DQN format)")
    p.add_argument("--pairs", type=int, default=500, help="the first N eval pairs (eval_matrix uses 500)")
    p.add_argument("--tries", type=int, default=200, help="games for each pair and opponent (split over the 4 modes)")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--chunk", type=int, default=5, help="pairs per task")
    p.add_argument("--max_turns", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--summary_only", action="store_true", help="read --out and print the summary")
    args = p.parse_args()
    out = Path(args.out).expanduser().resolve()
    log_fh = open(out.with_suffix(".log"), "a")

    def log(text):
        print(text, flush=True)
        log_fh.write(text + "\n")
        log_fh.flush()

    if args.summary_only:
        d = np.load(out)
        summarize(d["wins"], d["games"], log)
        raise SystemExit

    from endgame_env import EndgameDataset

    n_records = len(EndgameDataset(args.data, split="val"))
    pairs = eval_pairs(n_records, args.pairs)
    log(f"args: {vars(args)}")
    log(f"{n_records} val records, {len(pairs)} pairs, {len(set(pairs))} distinct")
    tasks = []
    for opp in OPPONENTS:
        for i in range(0, len(pairs), args.chunk):
            tasks.append((opp, [(j, *pairs[j]) for j in range(i, min(i + args.chunk, len(pairs)))], args.tries))
    wins = np.zeros((len(OPPONENTS), len(pairs), len(MODES)), dtype=np.int32)
    games = np.zeros_like(wins)
    errors = 0
    t0 = time.time()
    counter = mp.get_context("spawn").Value("i", 0)
    with mp.get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=(args, counter)) as pool:
        for n, (opp, ids, w, g, e) in enumerate(pool.imap_unordered(run_task, tasks), 1):
            o = OPPONENTS.index(opp)
            wins[o, ids] = w
            games[o, ids] = g
            errors += e
            if n % 20 == 0 or n == len(tasks):
                log(f"{n}/{len(tasks)} tasks, {int(games.sum())} games, {errors} errors, {(time.time() - t0) / 60:.1f} min")
                np.savez(out, wins=wins, games=games, pairs=np.array([(i, SIDES.index(s)) for i, s in pairs]))
    np.savez(out, wins=wins, games=games, pairs=np.array([(i, SIDES.index(s)) for i, s in pairs]))
    log(f"done: {int(games.sum())} games in {(time.time() - t0) / 60:.1f} min, {errors} sim errors")
    summarize(wins, games, log)
