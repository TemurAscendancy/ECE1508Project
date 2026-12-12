# eval of each players in the scenarios of the --play in the trained agents.
# this gives us a reference of how good the agent is, because simply playing against one
# another from different starting positions might be misleading. The endgame might already be lopsided.

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import inspect
import json
import re
import time
from collections import Counter
from contextlib import ExitStack
import numpy as np

players = ("bc", "sh", "mbp", "random")
player_names = {
    "bc": "BC",
    "sh": "SimpleHeuristics",
    "mbp": "MaxBasePower",
    "random": "Random (poke-env)",
    "random_policy": "Random legal action",
}
RESULT_RE = re.compile(r"^RESULT learner=(.+?) opponent=(.+?) win_rate=([0-9.]+)")
EVAL_META = re.compile(r"\bsplit=(val|test) attempts=(\d+)(?: protocol=([0-9a-f]+))?")


def agent_spec(name, data, fallback=None):
    # bc needs the checkpoint file from a record's spec, the others are just a name
    if name != "bc":
        return {"name": name}
    for dataset in (data, fallback):
        if dataset is None:
            continue
        for record in dataset:
            for spec in record["agents"].values():
                if spec["name"] == "bc":
                    return spec
    raise ValueError("no bc spec found in the dataset")


def net_opponent(env, path):
    # a .pth policy as a greedy opponent (joint or q(s, a) network, read from the saved weights),
    # registered in the env's opponent cache once; see endgame_env/net_player.py
    import torch
    from Agent import make_policy_net
    from encoding import observation_length
    from net_player import add_net_opponent, opponent_key

    opponents = env.opponents
    actions = env.actions
    name = f"net:{os.path.abspath(path)}"
    if opponent_key("p1", name) not in opponents:
        net = make_policy_net(torch.load(path, map_location="cpu"), actions, observation_length)
        net.eval()
        add_net_opponent(env, name, net, greedy=True)
    return {"name": name}


def agent_order(env, name, spec):
    from local_sim import run_sync

    player = env.get_opponent(env.side, spec, env.data[0]["format"])
    order = player.choose_move(env.battle)
    if inspect.isawaitable(order):
        order = run_sync(order, env.loop)
    return order


def play(dql, learner, spec, n, rng, actor_critic=None, *, scenarios=None, audit=None):
    from local_sim import run_sync, simError
    env = dql.env
    agent = dql.agent
    out = Counter()
    if scenarios is None:
        scenarios = ((seed, None) for seed in range(1, n + 1))
    for seed, options in scenarios:
        record_id = side = ""
        try:
            if options is None:
                state, info = env.reset(seed=seed)
            else:
                state, info = env.reset(seed=seed, options=options)
            if audit is not None:
                record_id, side = info["record_id"], info["learner_side"]
            done = False
            while not done:
                if learner in players:
                    order = agent_order(env, learner, spec)
                    env.lb.submit(env.side, order.message)
                    run_sync(env.advance(), env.loop)
                    b = env.battle
                    ended = env.lb.ended
                    truncated = not ended and b.turn - env.start_turn >= env.max_turns
                    info = env.info()
                else:
                    mask = info["action_mask"]
                    if learner == "random_policy":
                        action = int(rng.choice(np.flatnonzero(mask)))
                    elif actor_critic is not None:
                        # pick the most likely legal joint move for evaluation
                        action = actor_critic.greedy(dql.feature_representation(state), mask)
                    else:
                        action = agent.greedy(dql.feature_representation(state), mask)
                    state, _, ended, truncated, info = env.step(action)
                done = ended or truncated
        except simError:
            outcome = "error"
        else:
            if info["won"]:
                outcome = "win"
            elif info["won"] is False:
                outcome = "loss"
            else:
                outcome = "trunc" if truncated else "tie"
        out[outcome] += 1
        if audit is not None:
            mode = "seeded" if options is None else "fixed"
            audit.writerow([learner, env.opponent["name"], seed, record_id, side, mode, outcome])
    return out


def read_logs(paths, *, legacy_episodes=500, with_metadata=False):
    # {(learner, opponent): win_rate} from RESULT lines, in first-seen order
    results = {}
    protocols = set()
    for path in paths:
        with open(path) as fh:
            for line in fh:
                m = RESULT_RE.match(line)
                if m:
                    meta = EVAL_META.search(line)
                    if meta:
                        split, attempts, protocol = meta.groups()
                        protocols.add((split, int(attempts), protocol))
                    else:
                        # A legacy RESULT line doesn't identify the data used.
                        protocols.add(("unspecified", legacy_episodes, None))
                    results[(m.group(1), m.group(2))] = float(m.group(3))
    if not results:
        raise ValueError(f"no RESULT lines in {paths}")
    if len(protocols) != 1:
        raise ValueError("Cannot combine logs from different splits, test schedules or episode counts")
    split, attempts, _ = protocols.pop()
    return (results, split, attempts) if with_metadata else results


def display_name(learner, labels):
    if learner in labels:
        return labels[learner]
    if learner in player_names:
        return player_names[learner]
    return f"{os.path.basename(os.path.dirname(learner))}/{os.path.splitext(os.path.basename(learner))[0]}"


def save_figure(results, path, labels, episodes, split="val"):
    # heatmap of learner-side win rate; diverging around 0.5 (blue = learner wins more,
    # red = learner loses more, neutral gray = even), rows sorted by mean, a mean column
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb

    learners = list(dict.fromkeys(l for l, _ in results))
    opponents = [o for o in players if any(oo == o for _, oo in results)]
    opponents += [o for o in dict.fromkeys(oo for _, oo in results) if o not in players]  # .pth opponents
    grid = np.array([[results.get((l, o), np.nan) for o in opponents] for l in learners])
    means = np.nanmean(grid, axis=1)
    order = np.argsort(-means)
    grid, means = grid[order], means[order]
    learners = [learners[i] for i in order]
    dqn_rows = [l not in player_names for l in learners]  # trained policies, not baselines

    ink, ink2, muted, surface = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
    cmap = LinearSegmentedColormap.from_list("win", ["#e34948", "#f0efec", "#2a78d6"])
    norm = TwoSlopeNorm(vmin=0.15, vcenter=0.5, vmax=0.85)

    def label_ink(value):
        r, g, b = to_rgb(cmap(norm(value)))
        return "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else ink

    n_rows, n_cols = grid.shape
    fig, ax = plt.subplots(figsize=(1.5 * (n_cols + 1) + 2.6, 0.55 * n_rows + 1.9), dpi=200)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    gap = 0.04  # surface gap between cells
    for i in range(n_rows):
        cells = list(enumerate(grid[i])) + [(n_cols + 0.25, means[i])]  # mean column set apart
        for j, v in cells:
            if np.isnan(v):
                continue
            ax.add_patch(plt.Rectangle((j + gap, i + gap), 1 - 2 * gap, 1 - 2 * gap,
                                       facecolor=cmap(norm(v)), edgecolor="none"))
            mirror = j < n_cols and learners[i] == opponents[j]
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color=label_ink(v), fontweight="bold" if j >= n_cols else "normal",
                    fontstyle="italic" if mirror else "normal")
    ax.set_xlim(0, n_cols + 1.25)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks([j + 0.5 for j in range(n_cols)] + [n_cols + 0.75])
    ax.set_xticklabels([player_names.get(o) or display_name(o, labels) for o in opponents] + ["Mean"], fontsize=9, color=ink2)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(n_rows)])
    ax.set_yticklabels([display_name(l, labels) for l in learners], fontsize=9, color=ink2)
    for tick, is_dqn in zip(ax.get_yticklabels(), dqn_rows):
        if is_dqn:
            tick.set_fontweight("bold")
            tick.set_color(ink)
    ax.tick_params(length=0, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Opponent", fontsize=9, color=muted, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Policy on the learner's side", fontsize=9, color=muted, labelpad=8)
    fig.suptitle("Head-to-head win rate on the same endgames", x=0.02, ha="left",
                 fontsize=12, color=ink, fontweight="bold")
    fig.text(0.02, 0.005,
             f"Win rate on {split} endgames, {episodes} attempted battles per cell. "
             f"Italic = mirror match. Blue = wins more than half, red = loses more.",
             fontsize=7.5, color=muted, ha="left", va="bottom")
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.035, pad=0.02)
    cbar.set_ticks([0.15, 0.3, 0.5, 0.7, 0.85])
    cbar.ax.tick_params(labelsize=8, colors=muted, length=0)
    cbar.outline.set_visible(False)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, facecolor=surface, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--learners", nargs="+")
    p.add_argument("--opponents", nargs="+", default=list(players))
    p.add_argument("--data", default="~/vgc_endgames_ma")
    p.add_argument("--split", choices=("val", "test"), help="default val; use test with the team's marked test folder")
    p.add_argument("--test-data", help="preselected test checkpoints (.jsonl file or directory); --data is the development corpus")
    p.add_argument("--test-scenarios", help="official schedule CSV: seed for seeded resets, or seed,record_id,side for fixed trials")
    p.add_argument("--outcomes", help="write each attempted battle, its starting scenario and outcome to a new CSV")
    p.add_argument("--episodes", type=int, help="default 500, or the number of rows in --test-scenarios")
    p.add_argument("--per_mon", action="store_true", help="the .pth learners use per-pokemon Q heads")
    p.add_argument("--qsa", action="store_true", help="the .pth learners are q(s, a) networks")
    p.add_argument("--figure", help="save the win-rate matrix as a heatmap to this path")
    p.add_argument("--from_logs", nargs="+", help="plot RESULT lines from these logs instead of playing")
    p.add_argument("--label", action="append", default=[], metavar="LEARNER=NAME",
                   help="display name for a learner in the figure, e.g. runs/x/final_weights.pth='Double DQN'")
    args = p.parse_args()
    labels = dict(kv.split("=", 1) for kv in args.label)
    if args.episodes is not None and args.episodes < 1:
        p.error("--episodes must be positive")
    if args.test_data and args.split == "val":
        p.error("--test-data selects the test split")
    if args.test_scenarios and not (args.test_data or args.split == "test"):
        p.error("--test-scenarios requires --split test or --test-data")
    attempts = args.episodes or 500

    if args.from_logs:
        if not args.figure:
            p.error("--from_logs needs --figure")
        if args.test_data or args.test_scenarios or args.outcomes:
            p.error("--from_logs uses the split recorded in each log")
        results, split, attempts = read_logs(args.from_logs, legacy_episodes=attempts, with_metadata=True)
        if args.split:
            if split not in ("unspecified", args.split):
                p.error("--split conflicts with the split recorded in the logs")
            split = args.split
        save_figure(results, args.figure, labels, attempts, split)
        raise SystemExit
    if not args.learners:
        p.error("--learners is required unless --from_logs is given")

    import torch
    from Hyperparameters import Hyperparameters
    from DQL import DQL, EndgameDataset

    torch.set_num_threads(1)
    hp = Hyperparameters(data_dir=args.data)
    split = "test" if args.test_data else (args.split or "val")
    hp.change(per_mon=args.per_mon, qsa=args.qsa, eval_split=split)
    test = development = scenarios = None
    metadata = f"split={split} attempts={attempts}"
    if split == "test":
        from heldout import check_test_pool, read_schedule
        if args.test_data:
            test = EndgameDataset(args.test_data)
            development = EndgameDataset(args.data)
        else:
            test = EndgameDataset(args.data, split="test")
        pool_hash = check_test_pool(test, development)
        if args.test_scenarios:
            scenarios = read_schedule(args.test_scenarios, test)
            if args.episodes is not None and args.episodes != len(scenarios):
                p.error("--episodes must match the number of supplied test scenarios")
            attempts = len(scenarios)
        else:
            scenarios = [(seed, None) for seed in range(1, attempts + 1)]
        protocol = hashlib.sha256((pool_hash + json.dumps(scenarios, sort_keys=True)).encode()).hexdigest()
        metadata = f"split=test attempts={attempts} protocol={protocol}"
        print(f"Test pool: {len(test)} checkpoints, ordered pool SHA256={pool_hash}", flush=True)

    with ExitStack() as stack:
        audit = None
        if args.outcomes:
            audit = csv.writer(stack.enter_context(open(args.outcomes, "x", newline="")))
            audit.writerow(["learner", "opponent", "seed", "record_id", "side", "reset_mode", "outcome"])
        dql = DQL(hp, train_mode=False, test_data=test)
        stack.callback(dql.env.close)
        data = dql.env.data
        rng = np.random.default_rng(123)
        results = {}
        specs = {name: agent_spec(name, data, development) for name in players
                 if name in args.learners or name in args.opponents}
        for learner in args.learners:
            spec = None
            actor_critic = None
            if learner in players:
                spec = specs[learner]
            elif learner.startswith("ac:"):
                # both actor-critic trainers use the same network; strip the ac: prefix to get the weights path
                from actor_critic import ActorCritic
                actor_critic = ActorCritic(dql.env).to(dql.agent.device)
                actor_critic.load_state_dict(torch.load(learner[3:], map_location=dql.agent.device))
                actor_critic.eval()
            elif learner != "random_policy":
                dql.agent.onlineDQN.load_state_dict(torch.load(learner, map_location=dql.agent.device))
                dql.agent.onlineDQN.eval()
            name = learner if spec or learner == "random_policy" or actor_critic is not None else os.path.relpath(learner)
            for opp in args.opponents:
                if opp in players:
                    dql.env.opponent = specs[opp]
                    opp_name = opp
                else:
                    dql.env.opponent = net_opponent(dql.env, opp)
                    opp_name = os.path.relpath(opp)
                t = time.time()
                out = play(dql, learner, spec, attempts, rng, actor_critic, scenarios=scenarios, audit=audit)
                n = sum(out.values()) - out["error"]
                if n == 0:
                    raise RuntimeError(f"All {attempts} battles failed for {name} against {opp}")
                print(f"RESULT learner={name} opponent={opp_name} win_rate={out['win'] / n:.3f} "
                      f"{dict(out)} ({time.time() - t:.0f}s) {metadata}", flush=True)
                results[(name, opp_name)] = out["win"] / n
    if args.figure:
        save_figure(results, args.figure, labels, attempts, split)
