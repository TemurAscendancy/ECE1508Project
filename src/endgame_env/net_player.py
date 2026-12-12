# a poke-env player that picks its moves with one of our policy networks
# works for either the 625 output or q(s,a)-> 1 output, but not used rn for 625 version.
# legal action, see dqn/Agent.py policy_logits; e.g. a BC clone or a PPO policy).
# used as the self-play opponent (src/selfplay/train_selfplay.py) and as a .pth opponent in eval_matrix.py.
#
# usage: add_net_opponent(env, "self", net) once, then env.opponent = {"name": "self"} before env.reset().
# the env keeps opponents by (side, name), so it never builds these players itself.

import asyncio
import hashlib
import itertools
import json
import random
import numpy as np
import torch



from poke_env.player import Player
from poke_env.ps_client import AccountConfiguration

from encoding import decode, encode_obs, legal_actions
from local_sim import side_usernames, sides
from Agent import policy_logits,QSA_DQN,DQN

def opponent_key(side, name):
    # side, name, deterministic
    return (side, name, False)


def net_logits(network, obs, mask):

    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        m = torch.as_tensor(np.asarray(mask, dtype=bool)).reshape(1, -1)
        return policy_logits(network, x, m)[0].numpy()


def legal_scores(net, obs, mask):

    #(legal actions, their scores) for one state, without the 625-wide layout.
    #q(s, a) network: scores only the legal (state, action) pairs (the state part runs once).
    #Joint network: its outputs at the legal actions. The same values as net_logits at the legal actions


    legal = np.flatnonzero(np.asarray(mask, dtype=bool))
    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        if isinstance(net, QSA_DQN):
            actions = torch.as_tensor(legal, dtype=torch.long)
            scores = net(x, torch.zeros_like(actions), actions)
        else:
            scores = net(x)[0, torch.as_tensor(legal, dtype=torch.long)]
    return legal, scores.numpy().astype(np.float64)


def pick_action(logits, mask, greedy, rng):
    # sample or argmax from policy logits
    logits = np.where(np.asarray(mask, dtype=bool), logits.astype(np.float64), -np.inf)
    if greedy:
        return int(np.argmax(logits))
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return int(rng.choice(len(p), p=p))


class NetPlayer(Player):
    def __init__(self, net, spec, greedy=False, seed=None, **kwargs):
        super().__init__(**kwargs)
        self.net = net  # can be swapped between episodes (e.g. an older snapshot)
        self.spec = spec
        self.greedy = greedy
        self.rng = np.random.default_rng(seed)

    def choose_move(self, battle):
        tables, mask = legal_actions(battle, self.spec)
        if not mask.any():
            # special case, e.g. revival blessing?
            return self.choose_random_doubles_move(battle)
        logits = net_logits(self.net, encode_obs(battle), mask)
        action = pick_action(logits, mask, self.greedy, self.rng)
        #print(battle.battle_tag, battle.turn, action, logits[action])
        return decode(action, tables, battle, self.spec)


def add_net_opponent(env, name, net, greedy=False, seed=None):
    fmt = env.data[0]["format"]
    for side in sides:
        env.opponents[opponent_key(side, name)] = NetPlayer(
            net,
            env.actions,
            greedy=greedy,
            seed=seed,
            account_configuration=AccountConfiguration(side_usernames[side], None),
            battle_format=fmt,
            log_level=40,
            max_concurrent_battles=0,
            accept_open_team_sheet=True,
            start_listening=False,
            loop=env.loop,
        )
