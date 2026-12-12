# the only unknown in our MDP is the policy of the opponent.
# we know the dynamics model (showdown sim), so if we learn a model
# of the opponents policy, it is like a world model
# then, we can use model-based RL (planning with MPPI, search, etc.) to
# find the best policy.
# policy iteration / value iteration takes too long, so we do a one-step
# search with the next rollouts being chosen using an MPPI style update of the prior.
#
# at decision time of the learner we have (under tuned settings):
# 1. prior, softmax over legal joint actions. Retrieved from a policy network (BCSP)
#    without any world model or MC search wed just sample from this guy
# 2. opponent model (i.e. the world model). This is learned offline, and is either a policy network (BCSP)
#    or a mixture of experts, i.e. a weighted combination of policy networks. 
#    Together with the env, this is our 'world model' that we search/plan in.
# 3. sweep of candidate action a, where we try the top 90% probability actions (max=4) from opponent
#    with this action twice. We do this for our top 6 actions. This gives ~48 rollouts, and we get a
#    action value estimate for each. Note after this, assume the rollout is deterministic for both players.
#    Return 1 for win and -1 for loss.
# 4. Shrink return estimates to mean return so far using kappa (default=1), 
#    Q~(a,b) = (R + kappa * mean_return) / (N + kappa)
# 5. Then we average over the opponent's actions to get Q~(a) = sum_b q(b) Q~(a,b)
#    i.e. you weight the sample by how likely the opponent is to play that action.
# 6. Then we use MPPI to update our sampling policy. pi(a) ~ pi0(a)^beta * exp(Q~(a) / lambda).
# or if you want to use logs because you dont like multiplying: log pi(a) = beta log pi0(a) + Q~(a) / lambda.
#    lambda is set to 0.1, beta is 1. Idea: sample more promising actions without ignoring the prior.
# 6. act in the real world, either by sampling or argmax. Then throw away the plan and start again!

# note: this is probably a stupid way to do this, but I study world modeling and interpreted this as a world model.
# MCTS is probably better... but i dont know how to do that :D

# note: assume the hidden stats of the opponents pokemon as generic, an extension would be to make a belief
# state over that and update it.

# ok, idea #2! mixture of experts.
# assume some experts: BCSP, MBP, SH, random, etc. 
# assume a prior over which expert the opponent is, e.g. 50% BCSP, 25% MBP, 25% SH.

# first smooth the experts' distributions with eps of uniform: 
# p~_k = (1 - eps) p_k + eps / n_legal, so one surprising move can't drop a weight to zero.
# opponent dist is q(b) = sum_k w_k p~_k(b), and you do the same as above, but after the first move
# assume the opponent is one of the experts, drawn from the expert weights
# plan as before, then after the real action is observed, update the weights using Bayes rule: 
# w_k <- w_k p~_k(b) and normalize.

import inspect
import random
import sys




import time
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent
for p in (here.parent / "dqn", here.parent / "endgame_env", here.parent / "data_extraction_and_analysis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from Agent import QSA_DQN, make_policy_net  
from encoding import ActionSpec, decode, encode_obs, legal_actions, observation_length  # noqa: E402
from local_sim import random_seed, run_sync, sides, simError  # noqa: E402
from net_player import legal_scores

other_side = {"p1": "p2", "p2": "p1"}
def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    p = np.exp(z - z.max())
    return p / p.sum()

def load_policy(path, spec=None):
    spec = spec or ActionSpec()
    net = make_policy_net(torch.load(path, map_location="cpu"), spec, observation_length)
    net.eval()
    return net


class PolicyModel:

    # class for our prior and opponent world model policy.
    def __init__(self, net, spec, temp=1.0):
        self.net = net
        self.spec = spec
        self.temp = temp
        self.qsa = isinstance(net, QSA_DQN)

    def scores(self, battle):
        tables, mask = legal_actions(battle, self.spec)
        if not mask.any():
            return tables, mask, np.zeros(0, dtype=np.int64), np.zeros(0)
        legal, s = legal_scores(self.net, encode_obs(battle), mask)
        return tables, mask, legal, s

    def dist(self, battle, temp=None):
        tables, mask, legal, s = self.scores(battle)
        if len(legal) == 0:
            return tables, legal, s
        if temp is None:
            t = self.temp
        else:
            t = temp
        if t <= 0:
            p = np.zeros(len(legal))
            p[np.argmax(s)] = 1.0
        else:
            p = softmax(s / t)
        return tables, legal, p

    def choose(self, battle, rng, temp=None):
        tables, legal, p = self.dist(battle, temp)
        if len(legal) == 0:
            return None, tables
        if p.max() < 1:
            action = int(legal[rng.choice(len(legal), p=p)])
        else:
            action = int(legal[np.argmax(p)])
        return action, tables


class AgentModel:
    # wrapper class over vgc bench agent 

    def __init__(self, player, name, spec, n_samples=32):
        self.player, self.name, self.spec, self.n_samples = player, name, spec, n_samples

    def message(self, battle):
        order = self.player.choose_move(battle)
        if inspect.isawaitable(order):
            raise RuntimeError("AgentModel needs a player with a synchronous choose_move")
        return order.message

    def dist(self, battle, temp=None):
        tables, mask = legal_actions(battle, self.spec)
        legal = np.flatnonzero(mask).astype(np.int64)
        if len(legal) == 0:
            return tables, legal, np.zeros(0)
        if self.name == "random":
            return tables, legal, np.full(len(legal), 1.0 / len(legal))
        index = {}
        for i, a in enumerate(legal):
            index[decode(int(a), tables, battle, self.spec).message] = i
        # sampled: bc always n_samples; the others stop after 4 identical orders (sh is deterministic in doubles,
        # but mbp picks a random opponent target for each move: up to 4 orders)
        counts = np.zeros(len(legal))
        seen = set()
        n = 0
        while n < self.n_samples:
            msg = self.message(battle)
            n = n+ 1
            seen.add(msg)
            i = index.get(msg)
            if i is not None:
                counts[i] += 1
            if self.name != "bc" and n == 4 and len(seen) == 1:
                break
        if counts.sum() == 0:
            return tables, legal, np.full(len(legal), 1.0 / len(legal))
        avg = counts / counts.sum()
        return tables, legal, avg


class MixtureModel:

    # A discrete Bayesian mixture over models of the opponent: RefPlan's averaging over a latent, with the latent
    # = which agent the opponent is, and an exact posterior.
    # components: AgentModel (a vgc-bench agent's own policy) or PolicyModel (one of our nets), prior weights.
    # Each component is smoothed with eps of uniform: p~_k = (1 - eps) p_k + eps / n_legal, so one surprising move
    # can't drop a weight to zero.
    #   prepare(battle): the components' distributions at an opponent decision (once per turn, reused below)
    #   dist: q(b) = sum_k w_k p~_k(b), the root support of the planner
    #   identity(b, rng): the component that plays the opponent for the rest of a rollout, k ~ w_k p~_k(b)
    #   observe(message): Bayes update w_k <- w_k p~_k(b) with the opponent's real order at the prepared turn
    # Evidence only from the endgame: reset() at the start of each game


    def __init__(self, names, models, prior=None, eps=0.05, spec=None):
        self.names, self.models = list(names), list(models)
        k = len(self.models)
        if prior is None:
            self.prior = np.full(k, 1.0 / k)
        else:
            self.prior = np.asarray(prior, np.float64) / np.sum(prior)
        self.eps = eps
        self.spec = spec or ActionSpec()
        self.reset()

    def reset(self):
        self.w = self.prior.copy()
        self.root = None

    def prepare(self, battle):
        key = (battle.battle_tag, battle.turn)
        if self.root is not None and self.root["key"] == key:
            return self.root
        tables, mask = legal_actions(battle, self.spec)
        legal = np.flatnonzero(mask).astype(np.int64)
        n = len(legal)
        P = np.full((len(self.models), max(n, 1)), 1.0 / max(n, 1))
        pos = {}
        for i, a in enumerate(legal):
            pos[int(a)] = i
        if n:
            for k, m in enumerate(self.models):
                _, lk, pk = m.dist(battle)
                row = np.zeros(n)
                for a, p in zip(lk, pk):
                    row[pos[int(a)]] += p
                if row.sum() > 0:
                    P[k] = row / row.sum()
            P = (1 - self.eps) * P + self.eps / n
        index = {}
        for i, a in enumerate(legal):
            index[decode(int(a), tables, battle, self.spec).message] = i
        self.root = dict(key=key, turn=battle.turn, tables=tables, legal=legal, pos=pos, P=P, index=index)
        return self.root

    def dist(self, battle, temp=None):
        r = self.prepare(battle)
        if len(r["legal"]) == 0:
            return r["tables"], r["legal"], np.zeros(0)
        return r["tables"], r["legal"], self.w @ r["P"]

    def identity(self, b, rng):
        post = self.w.copy()
        if b is not None and self.root is not None and int(b) in self.root["pos"]:
            post = post * self.root["P"][:, self.root["pos"][int(b)]]
        post /= post.sum()
        return self.models[int(rng.choice(len(post), p=post))]

    def observe(self, message):
        # update using bayes rule
        if self.root is not None:
            i = self.root["index"].get(message)
        else:
            i = None
        if i is None:
            return False
        self.w = self.w * self.root["P"][:, i]
        self.w /= self.w.sum()
        return True


class WorldModel:
    
    #Copies of the real battle at the current decision, played by explicit orders for both sides:
    # showdown battle.tojson / fromjson in the bridge + copies of both poke-env battles (localbattle.fork)
    

    def __init__(self, env, copy_method="pickle", override=None):
        self.env = env
        self.copy_method = copy_method
        self.override = override  # what the player can't see of the opponent, see LocalBattle.fork
        self.n = 0

    def begin(self):
        self.env.lb.snapshot()

    def end(self):
        # the forks hooked the shared (passive) players to themselves: hook them back to the real battle
        root = self.env.lb
        for s, player in root.players.items():
            root._hook(s, player)
            root._set_request_handling(s, root.auto[s])

    async def fork(self, seed):
        env = self.env
        self.n += 1
        players = {}  # passive players: the planner gives every order
        for s in sides:
            players[s] = env.learners[s]
        battle_id = f"{env.lb.battle_id}f{self.n}"
        return await env.lb.fork(players, battle_id, seed, self.copy_method, self.override)


def side_needs_move(lb, side):
    req = lb.requests()[side]
    return bool(req) and not req.get("wait")


async def play_out(lb, side, first_orders, choose, max_turns=30):

    # play a fork of a battle with orders for the first turn, then deterministic
    # keep to max turns, return ended or cut
    start = lb.battle(side).turn
    orders = first_orders
    while True:
        for s, msg in orders.items():
            if msg is not None:
                lb.submit(s, msg)
        if not await lb.send_pending():
            raise simError(f"fork {lb.battle_id} stuck")
        if lb.ended:
            return "ended"
        if not lb.round_fresh:
            raise simError(f"fork {lb.battle_id}: no new request after the orders")
        turns = lb.battle(side).turn - start
        if turns >= max_turns:
            return "cut"
        orders = {}
        for s in sides:
            if side_needs_move(lb, s):
                orders[s] = choose(lb, s)

# the big boy
# note these hyperparams arent super tuned, an extension could be to use optuna
# or some other tuner to squeeze the maximal performance out of this
class Planner:
    def __init__(self, prior, spec=None, budget=96, top_k=6, iters=3, init_sweeps=2,
                 opp_mass=0.9, opp_max=4, opp_first="stratified", rollout_temp=0.0, opp_temp=1.0,
                 prior_temp=1.0, lam=0.1, beta=1.0, kappa=1.0,
                 act="argmax", act_temp=0.05, select="score", max_turns=30,
                 copy_method="pickle", opp_spread="true", generic_evs=11,
                 generic_nature="Serious", seed=0):
        self.spec = spec or ActionSpec()
        self.prior = PolicyModel(prior, self.spec, prior_temp)
        self.opp = PolicyModel(prior, self.spec, opp_temp)  # self-model; plan_eval swaps in a MixtureModel
        self.budget, self.top_k, self.iters, self.init_sweeps = budget, top_k, iters, init_sweeps
        self.opp_mass, self.opp_max, self.opp_first = opp_mass, opp_max, opp_first
        self.rollout_temp = rollout_temp
        self.lam, self.beta, self.kappa = lam, beta, kappa
        self.act, self.act_temp = act, act_temp
        # "score": Q~(a) alone; "mppi": beta log pi0 + score / lambda (the prior counts too)
        self.select = select  
        self.max_turns = max_turns
        self.copy_method = copy_method
        # "true": the forks keep the opponent's real spreads and hp; "generic": the spread an observer assumes
        # (generic_evs in every stat, e.g. 11 x 6 = the 66 stat points of this format; neutral nature)
        self.opp_spread = opp_spread
        evs = {}
        for stat in ("hp", "atk", "def", "spa", "spd", "spe"):
            evs[stat] = generic_evs
        self.generic = {"evs": evs, "nature": generic_nature}
        self.rng = np.random.default_rng(seed)

    def _choose(self, lb, s, side, opp_model=None):
        battle = lb.battle(s)
        # a mixture gives each rollout one of its components
        if opp_model is None:
            om = self.opp
        else:
            om = opp_model
        if s == side:
            action, tables = self.prior.choose(battle, self.rng, self.rollout_temp)
        elif isinstance(om, AgentModel):
            return om.message(battle)  # the agent copy picks its order as is (switches included)
        elif isinstance(om, MixtureModel):
            raise ValueError("a rollout needs one component of the mixture (MixtureModel.identity)")
        else:
            action, tables = om.choose(battle, self.rng)
        if action is None:
            # not a move choice (e.g. a switch after revival blessing), as EndgameEnv.advance
            return lb.players[s].choose_random_doubles_move(battle).message
        return decode(action, tables, battle, self.spec).message

    async def _rollout(self, world, side, a, b, seed, opp_model=None):
        lb = await world.fork(seed)
        try:
            opp = other_side[side]
            first = {}
            for s, act in ((side, a), (opp, b)):
                if not side_needs_move(lb, s):
                    continue
                battle = lb.battle(s)
                tables, mask = legal_actions(battle, self.spec)
                if act is None or not mask[act]:
                    if act is not None:
                        raise simError(f"action {act} of {s} not legal in the fork")
                    first[s] = self._choose(lb, s, side, opp_model)
                else:
                    first[s] = decode(act, tables, battle, self.spec).message
            how = await play_out(lb, side, first, lambda l, s: self._choose(l, s, side, opp_model),
                                 self.max_turns)
            battle = lb.battle(side)
            if how == "ended":
                if battle.won:
                    return 1.0
                elif battle.lost:
                    return -1.0
                else:
                    return 0.0
            # somehow we hit max turns, were yall stalling?
            # im not confident enough to assert
            return 0.0  
        finally:
            await lb.close_fork()

    def plan(self, env):
        #"""
        #The action to play now in env (the learner's side), and the stats of the search

        t0 = time.time() # real game has a time limit, so lets not take hours here
        # asad todo: add a time limit where it collapses everything?
        # thats a lot of work... lets just use less samples for now :D
        side = env.side
        opp = other_side[side]
        _, mask, legal, s0 = self.prior.scores(env.battle)
        greedy = int(legal[np.argmax(s0)])
        stats = {"greedy": greedy, "n_legal": len(legal), "n_cands": 1, "n_opp": 0, "rollouts": 0,
                 "errors": 0, "q_chosen": np.nan, "q_greedy": np.nan, "ms": 0.0}
        if self.top_k <= 0:
            k = len(legal)
        else:
            k = min(self.top_k, len(legal))
        order = np.argsort(-s0, kind="stable")[:k]
        cands = legal[order]
        logp0 = np.log(softmax(s0 / self.prior.temp))[order]
        if len(cands) == 1 or self.budget <= 0:
            stats.update(action=greedy, ms=1000 * (time.time() - t0))
            return greedy, stats

        # opponent support at the root
        opp_battle = env.lb.battle(opp)
        if side_needs_move(env.lb, opp):
            _, ol, oq = self.opp.dist(opp_battle)
        else:
            ol, oq = np.zeros(0, dtype=np.int64), np.zeros(0)
        if len(ol) == 0:
            support, qw = [None], np.ones(1)  
        elif self.opp_first == "stratified":
            idx = np.argsort(-oq, kind="stable")
            n = int(np.searchsorted(np.cumsum(oq[idx]), self.opp_mass) + 1)
            idx = idx[:max(1, min(n, self.opp_max))]
            support = []
            for opp_action in ol[idx]:
                support.append(int(opp_action))
            qw = oq[idx] / oq[idx].sum()
        else:
            support, qw = [None], np.ones(1)  # b ~ q in each rollout (the opponent model's own sampling)
        M = len(support)
        if self.opp_first == "stratified":
            stats["n_opp"] = M
        else:
            stats["n_opp"] = len(ol)

        C = len(cands)
        total = max(C, self.budget // M)  # sweeps
        R = np.zeros((C, M))  # sum of returns per cell
        N = np.zeros((C, M))  # rollouts per cell
        seeds = []

        def seed_of(k):
            while len(seeds) <= k:
                seeds.append(random_seed(random.Random(int(self.rng.integers(2**62)))))
            return seeds[k]

        sweeps = np.zeros(C, dtype=np.int64)
        if self.opp_spread == "generic":
            override = dict(self.generic, side=opp)
        else:
            override = None
        world = WorldModel(env, self.copy_method, override)
        world.begin()
        rollouts = errors = 0

        mixture = isinstance(self.opp, MixtureModel)
        idents = {}  # mixture: (sweep, j, b) -> the component that plays the opponent in those rollouts

        def run_sweeps(ci, n):
            nonlocal rollouts, errors
            a = int(cands[ci])
            for _ in range(n):
                sw = int(sweeps[ci])
                seed = seed_of(sw)
                for j, b in enumerate(support):
                    if b is None and self.opp_first != "stratified" and len(ol):
                        b = int(ol[self.rng.choice(len(ol), p=oq)])
                    om = None
                    if mixture:
                        key = (sw, j, b)
                        if key not in idents:
                            idents[key] = self.opp.identity(b, self.rng)
                        om = idents[key]
                    try:
                        g = run_sync(self._rollout(world, side, a, b, seed, om), env.loop)
                    except simError:
                        errors += 1
                        continue
                    R[ci, j] += g
                    N[ci, j] += 1
                    rollouts += 1
                sweeps[ci] += 1

        def q_tilde():
            # each cell is shrunk to the mean return of all rollouts so far, with kappa pseudo-rollouts
            m = R.sum() / max(N.sum(), 1)
            return (R + self.kappa * m) / (N + self.kappa)

        try:
            first = max(1, min(self.init_sweeps, total // C))
            for ci in range(C):
                run_sweeps(ci, first)
            left = total - int(sweeps.sum())
            for it in range(1, self.iters):
                if left <= 0:
                    break
                n_it = left // (self.iters - it)
                #mppi/trpo update rule
                pi = softmax(self.beta * logp0 + (q_tilde() @ qw) / self.lam)
                alloc = self.rng.multinomial(n_it, pi)
                for ci in np.flatnonzero(alloc):
                    run_sweeps(ci, int(alloc[ci]))
                left -= n_it
        finally:
            world.end() # my favourite function call

        Qc = q_tilde()  # (C, M)
        mean = Qc @ qw
        score = mean  # Q~(a): the best response to the opponent model
        if self.select == "mppi": # max expectation and minimize KL divergence, oh MPPI
            key, temp = self.beta * logp0 + score / self.lam, 1.0
        else:
            key, temp = score, self.act_temp
        if self.act == "argmax":
            ci = int(np.argmax(key))
        else:
            ci = int(self.rng.choice(C, p=softmax(key / temp)))
        action = int(cands[ci])
        gi = int(np.flatnonzero(cands == greedy)[0])
        stats.update(action=action, n_cands=C, rollouts=rollouts, errors=errors, q_chosen=float(mean[ci]),
                     q_greedy=float(mean[gi]), ms=1000 * (time.time() - t0),
                     pi=softmax(self.beta * logp0 + mean / self.lam), cands=cands, mean=mean, score=score)
        return action, stats
