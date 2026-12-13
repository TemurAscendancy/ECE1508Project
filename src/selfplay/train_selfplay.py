# PPO self-play on the 2v2 endgames, from a BC clone (CPU only).

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "dqn"))
sys.path.insert(0, str(here.parent / "bc"))
from Agent import DQN, QSA_DQN, QSAValue, policy_logits  # noqa: E402  (Agent puts endgame_env on the path)
from encoding import ActionSpec, observation_length  # noqa: E402
from bc_utils import episode_returns, load_demos  # noqa: E402

FIXED = ("bc", "sh", "mbp", "random")
N_ACTIONS = ActionSpec().n_actions


def parse_mix(text):
    names, weights = [], []
    for part in text.split(","):
        name, _, w = part.partition("=")
        if name not in ("self", "past", "orig") + FIXED:
            raise ValueError(f"unknown opponent {name!r}")
        names.append(name)
        weights.append(float(w))
    weights = np.array(weights) / np.sum(weights)
    return names, weights


def make_policy(qsa=False):
    if qsa:
        return QSA_DQN(ActionSpec(), feature_size=observation_length)
    return DQN(num_actions=N_ACTIONS, feature_size=observation_length)


def make_value(init_weights, qsa=False):
    """
    The clone's embeddings and hidden layers, with a new 1-output head
    """
    state = torch.load(init_weights, map_location="cpu")
    if qsa:
        value = QSAValue(ActionSpec(), feature_size=observation_length)
        state = {k: v for k, v in state.items() if not k.startswith("head.3.")}
    else:
        value = DQN(num_actions=1, feature_size=observation_length)
        state = {k: v for k, v in state.items() if not k.startswith("network.4.")}
    missing, unexpected = value.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    return value


# ---------------------------------------------------------------- workers

def worker_main(wid, args, conn):
    import torch

    torch.set_num_threads(1)
    from endgame_env import EndgameDataset, EndgameEnv
    from eval_matrix import agent_spec
    from local_sim import simError
    from net_player import add_net_opponent, net_logits, pick_action

    data = EndgameDataset(args.data, split="train")
    env = EndgameEnv(data, max_turns=args.max_turns)
    policy, past = make_policy(args.qsa), make_policy(args.qsa)
    policy.eval()
    past.eval()
    add_net_opponent(env, "self", policy, seed=args.seed * 1000 + wid + 500)
    add_net_opponent(env, "past", past, seed=args.seed * 1000 + wid + 700)
    specs = {name: agent_spec(name, data) for name in FIXED}
    specs.update({"self": {"name": "self"}, "past": {"name": "past"}, "orig": None})
    rng = np.random.default_rng(args.seed * 1000 + wid)
    loaded_past = None
    first = True

    while True:
        msg = conn.recv()
        if msg is None:
            break
        state_dict, n_episodes, mix, snapshots = msg
        policy.load_state_dict(state_dict)
        names, weights = mix
        obs, actions, masks, ep_ids, outcomes, opps = [], [], [], [], [], []
        errors = 0
        for ep in range(n_episodes):
            opp = names[rng.choice(len(names), p=weights)]
            if opp == "past":
                path = snapshots[int(rng.integers(len(snapshots)))]
                if path != loaded_past:
                    past.load_state_dict(torch.load(path, map_location="cpu"))
                    loaded_past = path
            env.opponent = specs[opp]
            steps = []
            try:
                if first:
                    state, info = env.reset(seed=args.seed * 1000 + wid)
                    first = False
                else:
                    state, info = env.reset()
                done = False
                while not done:
                    mask = info["action_mask"].astype(bool)
                    logits = net_logits(policy, state, mask)
                    action = pick_action(logits, mask, False, rng)
                    steps.append((state, action, mask))
                    state, reward, ended, truncated, info = env.step(action)
                    done = ended or truncated
            except simError:
                errors += 1
                continue
            outcome = 1 if info["won"] else -1 if info["won"] is False else 0
            for s, a, m in steps:
                obs.append(s)
                actions.append(a)
                masks.append(m)
                ep_ids.append(ep)
                outcomes.append(outcome)
            opps.append((opp, outcome))
        conn.send({
            "obs": np.array(obs, dtype=np.float32).reshape(-1, observation_length),
            "actions": np.array(actions, dtype=np.int64),
            "masks": np.array(masks, dtype=bool).reshape(-1, N_ACTIONS),
            "episode": np.array(ep_ids, dtype=np.int64) + wid * 10**6,
            "outcome": np.array(outcomes, dtype=np.float32),
            "opps": opps,
            "errors": errors,
        })
    env.close()


# ---------------------------------------------------------------- learner

def masked_log_probs(net, obs, masks):
    # chunk: a q(s, a) net scores every legal (state, action) pair, so large no-grad batches go in parts
    return F.log_softmax(policy_logits(net, obs, masks, chunk=1024), dim=1)


def gae(values, outcome, episode, gamma, lam):
    """
    Reward = outcome at the last decision of each episode, 0 before; the value after the end is 0
    """
    adv = np.zeros_like(values)
    last = np.r_[episode[1:] != episode[:-1], True]
    running = 0.0
    for t in range(len(values) - 1, -1, -1):
        if last[t]:
            delta = outcome[t] - values[t]
            running = delta
        else:
            delta = gamma * values[t + 1] - values[t]
            running = delta + gamma * lam * running
        adv[t] = running
    return adv, adv + values


def pretrain_value(value, args, log):
    demos = load_demos(args.value_demos)
    returns = episode_returns(demos["episode"], demos["outcome"], args.gamma)
    obs = torch.as_tensor(demos["obs"])
    target = torch.as_tensor(returns)
    opt = torch.optim.Adam(value.parameters(), lr=args.value_lr * 3)
    n = len(target)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.value_pretrain_epochs):
        perm = rng.permutation(n)
        total = 0.0
        for i in range(0, n, 512):
            idx = torch.as_tensor(perm[i:i + 512])
            loss = F.mse_loss(value(obs[idx]).squeeze(-1), target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        log(f"value pre-train epoch {epoch + 1}: mse {total / n:.4f} (constant guess {target.var().item():.4f})")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="~/vgc_endgames_ma")
    p.add_argument("--init_weights", required=True, help="BC clone (DQN format)")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--opponents", default="self=1", help="opponent mix, e.g. self=0.4,past=0.3,bc=0.15,sh=0.15")
    p.add_argument("--episodes", type=int, default=500000)
    p.add_argument("--episodes_per_iter", type=int, default=2048)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--threads", type=int, default=12, help="torch threads for the update")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--value_lr", type=float, default=1e-4)
    p.add_argument("--ppo_epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--ent_coef", type=float, default=0.001)
    p.add_argument("--kl_coef", type=float, default=0.0, help="weight of KL(pi || pi_clone)")
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--value_demos", help="demo dir: pre-train the value net on its Monte Carlo returns")
    p.add_argument("--value_pretrain_epochs", type=int, default=3)
    p.add_argument("--value_warmup_iters", type=int, default=2, help="first iterations: value update only")
    p.add_argument("--snapshot_every", type=int, default=10, help="iterations between snapshots for 'past'")
    p.add_argument("--ckpt_every", type=int, default=50000, help="episodes between policy checkpoints")
    p.add_argument("--max_turns", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--qsa", action="store_true", help="the clone is a q(s, a) network (train_bc.py --qsa)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    run_dir = Path(args.run_dir).expanduser().resolve()
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    log_fh = open(run_dir / "train.log", "a")

    def log(text):
        print(text, flush=True)
        log_fh.write(text + "\n")
        log_fh.flush()

    log(f"args: {vars(args)}")
    mix = parse_mix(args.opponents)
    policy = make_policy(args.qsa)
    policy.load_state_dict(torch.load(args.init_weights, map_location="cpu"))
    clone = make_policy(args.qsa)
    clone.load_state_dict(torch.load(args.init_weights, map_location="cpu"))
    clone.eval()
    for prm in clone.parameters():
        prm.requires_grad_(False)
    value = make_value(args.init_weights, args.qsa)
    if args.value_demos:
        pretrain_value(value, args, log)
    pi_opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    v_opt = torch.optim.Adam(value.parameters(), lr=args.value_lr)

    snapshots = [str(Path(args.init_weights).resolve())]
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for w in range(args.workers):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker_main, args=(w, args, child), daemon=True)
        proc.start()
        conns.append(parent)
        procs.append(proc)

    history = []
    episodes_done = 0
    next_ckpt = args.ckpt_every
    it = 0
    t_start = time.time()
    try:
        while episodes_done < args.episodes:
            t0 = time.time()
            n_iter = min(args.episodes_per_iter, args.episodes - episodes_done)
            per_worker = [n_iter // args.workers + (w < n_iter % args.workers) for w in range(args.workers)]
            state_dict = {k: v.detach().clone() for k, v in policy.state_dict().items()}
            for conn, n in zip(conns, per_worker):
                conn.send((state_dict, n, mix, snapshots))
            results = [conn.recv() for conn in conns]
            t_collect = time.time() - t0

            batch = {k: np.concatenate([r[k] for r in results]) for k in ("obs", "actions", "masks", "episode", "outcome")}
            opps = [o for r in results for o in r["opps"]]
            errors = sum(r["errors"] for r in results)
            episodes_done += n_iter

            obs = torch.as_tensor(batch["obs"])
            actions = torch.as_tensor(batch["actions"])
            masks = torch.as_tensor(batch["masks"])
            n = len(actions)
            with torch.no_grad():
                values = torch.cat([value(obs[i:i + 4096]).squeeze(-1) for i in range(0, n, 4096)]).numpy()
                logp_old = torch.cat([masked_log_probs(policy, obs[i:i + 4096], masks[i:i + 4096]) .gather(1, actions[i:i + 4096, None]).squeeze(1) for i in range(0, n, 4096)])
            adv, returns = gae(values, batch["outcome"], batch["episode"], args.gamma, args.gae_lambda)
            adv_t = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32)
            returns_t = torch.as_tensor(returns, dtype=torch.float32)

            update_policy = it >= args.value_warmup_iters
            stats = {"pg": [], "v": [], "ent": [], "kl_clone": [], "kl_old": [], "clipfrac": []}
            for _ in range(args.ppo_epochs):
                perm = torch.randperm(n)
                for i in range(0, n, args.minibatch):
                    idx = perm[i:i + args.minibatch]
                    o, m, a = obs[idx], masks[idx], actions[idx]
                    v_loss = F.mse_loss(value(o).squeeze(-1), returns_t[idx])
                    v_opt.zero_grad()
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(value.parameters(), args.max_grad_norm)
                    v_opt.step()
                    stats["v"].append(v_loss.item())

                    logp_all = masked_log_probs(policy, o, m)
                    logp = logp_all.gather(1, a[:, None]).squeeze(1)
                    log_ratio = logp - logp_old[idx]
                    ratio = log_ratio.exp()
                    pg = -torch.min(ratio * adv_t[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * adv_t[idx]).mean()
                    #print("pg", pg.item(), "ratio", ratio.min().item(), ratio.max().item())
                    prob = logp_all.exp()
                    ent = -(prob * logp_all).masked_fill(~m, 0).sum(1).mean()
                    with torch.no_grad():
                        clone_logp = masked_log_probs(clone, o, m)
                    kl_clone = (prob * (logp_all - clone_logp)).masked_fill(~m, 0).sum(1).mean()
                    loss = pg - args.ent_coef * ent + args.kl_coef * kl_clone
                    if update_policy:
                        pi_opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                        pi_opt.step()
                    stats["pg"].append(pg.item())
                    stats["ent"].append(ent.item())
                    stats["kl_clone"].append(kl_clone.item())
                    stats["kl_old"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > args.clip).float().mean().item())

            rec = {"iter": it, "episodes": episodes_done, "decisions": n, "errors": errors,
                   "t_collect": round(t_collect, 1), "t_update": round(time.time() - t0 - t_collect, 1),
                   "policy_updated": update_policy}
            rec.update({k: float(np.mean(v)) for k, v in stats.items()})
            for name in mix[0]:
                res = [o for opp, o in opps if opp == name]
                if res:
                    rec[f"win_{name}"] = float(np.mean([o == 1 for o in res]))
                    rec[f"n_{name}"] = len(res)
            history.append(rec)
            wins = " ".join(f"{k[4:]} {v:.3f}" for k, v in rec.items() if k.startswith("win_"))
            log(f"it {it} ep {episodes_done} | win {wins} | pg {rec['pg']:+.4f} v {rec['v']:.4f} "
                f"ent {rec['ent']:.3f} kl_clone {rec['kl_clone']:.4f} kl_old {rec['kl_old']:.4f} "
                f"clip {rec['clipfrac']:.3f} | {n} dec, {errors} err | collect {rec['t_collect']}s "
                f"update {rec['t_update']}s | total {(time.time() - t_start) / 60:.1f} min")

            it += 1
            if it % args.snapshot_every == 0:
                path = run_dir / "snapshots" / f"iter_{it}.pth"
                torch.save(policy.state_dict(), path)
                snapshots.append(str(path))
            if episodes_done >= next_ckpt:
                torch.save(policy.state_dict(), run_dir / f"ckpt_{next_ckpt}.pth")
                next_ckpt += args.ckpt_every
            if it % 10 == 0:
                with open(run_dir / "history.json", "w") as fh:
                    json.dump(history, fh)
    finally:
        for conn in conns:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for proc in procs:
            proc.join(timeout=30)

    torch.save(policy.state_dict(), run_dir / "final_weights.pth")
    torch.save(value.state_dict(), run_dir / "value.pth")
    with open(run_dir / "history.json", "w") as fh:
        json.dump(history, fh)
    log(f"done: {episodes_done} episodes in {(time.time() - t_start) / 60:.1f} min")
