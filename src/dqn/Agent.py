import sys
from pathlib import Path

import torch
import numpy as np
import torch.nn as nn
import gymnasium as gym
from collections import deque

from Hyperparameters import Hyperparameters

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "endgame_env"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bc"))
from encoding import categorical_idx, observation_length, vocab


class Replay_Buffer():
    """
    Experience Replay Buffer to store experiences
    (same as assignment 3, plus the legal-action mask of the next state)
    """
    def __init__(self, size, device):


        self.device = device

        self.size = size # size of the buffer

        self.states = deque(maxlen=size)
        self.actions = deque(maxlen=size)
        self.next_states = deque(maxlen=size)
        self.rewards = deque(maxlen=size)
        self.terminals = deque(maxlen=size)
        self.next_masks = deque(maxlen=size)


    def store(self, state, action, next_state, reward, terminal, next_mask):
        """
        Store experiences to their respective queues
        """
        self.states.append(state)
        self.actions.append(action)
        self.next_states.append(next_state)
        self.rewards.append(reward)
        self.terminals.append(terminal)
        self.next_masks.append(next_mask)


    def sample(self, batch_size):
        """
        Sample from the buffer
        """
        indices = np.random.choice(len(self), size=batch_size, replace=False)
        states = torch.stack([torch.as_tensor(self.states[i], dtype=torch.float32, device=self.device) for i in indices]).to(self.device)
        actions = torch.as_tensor([self.actions[i] for i in indices], dtype=torch.long, device=self.device)
        next_states = torch.stack([torch.as_tensor(self.next_states[i], dtype=torch.float32, device=self.device) for i in indices]).to(self.device)
        rewards = torch.as_tensor([self.rewards[i] for i in indices], dtype=torch.float32, device=self.device)
        terminals = torch.as_tensor([self.terminals[i] for i in indices], dtype=torch.bool, device=self.device)
        next_masks = torch.as_tensor(np.stack([self.next_masks[i] for i in indices]), dtype=torch.bool, device=self.device)

        return states, actions, next_states, rewards, terminals, next_masks


    def __len__(self):
        return len(self.terminals)


class DQN(nn.Module):
    """
    The Deep Q-Network (DQN) model

    The observation holds 24 categorical ids (ability, item, move1-4 for each of
    the 4 active Pokemon, see encoding.categorical_idx). Those go through
    nn.Embedding lookup tables (the move table is shared by the 4 move slots);
    the embeddings are concatenated with the remaining continuous features and
    fed to an MLP that outputs one Q-value per joint action.
    """

    def __init__(self, num_actions, feature_size, embed_dim = 16):
        super(DQN, self).__init__()
        cont_idx = np.setdiff1d(np.arange(feature_size), categorical_idx)
        self.register_buffer("cat_idx", torch.as_tensor(categorical_idx, dtype=torch.long), persistent=False)
        self.register_buffer("cont_idx", torch.as_tensor(cont_idx, dtype=torch.long), persistent=False)

        self.ability_emb = nn.Embedding(vocab["ability"], embed_dim)
        self.item_emb = nn.Embedding(vocab["item"], embed_dim)
        self.move_emb = nn.Embedding(vocab["move"], embed_dim)

        in_size = len(categorical_idx) * embed_dim + len(cont_idx)
        self.network = nn.Sequential(
            nn.Linear(in_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions)
        )

    def state_features(self, x):
        # x: (feature_size,) or (batch, feature_size)
        ids = x[..., self.cat_idx].long().reshape(*x.shape[:-1], 4, 6)  # 4 mons x (ability, item, move1-4)
        emb = torch.cat([
            self.ability_emb(ids[..., 0:1]),
            self.item_emb(ids[..., 1:2]),
            self.move_emb(ids[..., 2:6]),
        ], dim=-2)                                                         # (..., 4, 6, embed_dim)
        emb = emb.flatten(start_dim=-3)                                    # (..., 24 * embed_dim)
        return torch.cat([emb, x[..., self.cont_idx]], dim=-1)

    def forward(self, x):
        return self.network(self.state_features(x))


class QSA_DQN(DQN):
    
    # q(s, a) network: the action is an input and the output is one scalar
    # should help model, as it currently wastes capacity learning how to map each move to an arbitrary index.
    # action features per pokemon:
    #     i) static features (9): is_pass, move slot one-hot (4), target one-hot (foe a, foe b, ally) (3), mega
    #     ii) move embedding (embed_dim): move_emb of the actual move in that slot (read from the state), 0 for pass

    def __init__(self, spec, feature_size, embed_dim = 16):
        nn.Module.__init__(self)
        cont_idx = np.setdiff1d(np.arange(feature_size), categorical_idx)
        self.register_buffer("cat_idx", torch.as_tensor(categorical_idx, dtype=torch.long), persistent=False)
        self.register_buffer("cont_idx", torch.as_tensor(cont_idx, dtype=torch.long), persistent=False)

        self.ability_emb = nn.Embedding(vocab["ability"], embed_dim)
        self.item_emb = nn.Embedding(vocab["item"], embed_dim)
        self.move_emb = nn.Embedding(vocab["move"], embed_dim)

        # static per-slot action table, (slot_actions, 9), and the move slot of each action (-1 = pass)
        self.slot_actions = spec.slot_actions
        static = np.zeros((spec.slot_actions,9), dtype=np.float32)
        move_slot = np.full(spec.slot_actions,-1, dtype=np.int64)
        static[0, 0] = 1
        for idx in range(1, spec.slot_actions):
            mega, rest = divmod(idx -1, 4*spec.n_cols)
            move, col = divmod(rest, spec.n_cols)
            static[idx, 1+ move] = 1
            static[idx, 5+ col] = 1
            static[idx, 8] = mega
            move_slot[idx] = move
        self.register_buffer("static_feats", torch.as_tensor(static), persistent=False)
        self.register_buffer("move_slot", torch.as_tensor(move_slot), persistent=False)

        slot_in = embed_dim + 9

        state_in = len(categorical_idx) * embed_dim + len(cont_idx)
        action_in = 2 * slot_in
        self.state_layer = nn.Linear(state_in, 512)
        self.action_layer = nn.Linear(action_in, 512, bias=False)
        self.head = nn.Sequential(nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def action_features(self, x, state_idx, actions):
        # move ids of our 2 active mons: (B, 2, 4)
        ids = x[..., self.cat_idx].long().reshape(x.shape[0], 4, 6)[:, :2, 2:6]
        feats = []
        for slot, a in enumerate((actions // self.slot_actions, actions % self.slot_actions)):
            m = self.move_slot[a]
            move_id = ids[state_idx, slot, m.clamp(min=0)]
            move = self.move_emb(move_id) * (m >= 0).unsqueeze(-1).float()
            feats += [self.static_feats[a], move]
        return torch.cat(feats, dim=-1)

    def forward(self, x, state_idx, actions):
        # x: (B, feature_size)
        # state_idx, actions: (N,) = (row of x, joint action) pairs -> (N,)
        h_s = self.state_layer(self.state_features(x))
        h = h_s[state_idx] + self.action_layer(self.action_features(x, state_idx, actions))
        return self.head(h).squeeze(-1)


class QSAValue(QSA_DQN):
    """
    V(s) for PPO from a q(s, a) clone: the clone's embeddings, state_layer and first head layer
    (512 -> 256), with a new 256 -> 1 output instead of the action input. Load a QSA_DQN state dict
    with strict=False (head.3, the clone's output layer, is not used)
    """

    def __init__(self, spec, feature_size, embed_dim = 16):
        super().__init__(spec, feature_size, embed_dim)
        self.value_out = nn.Linear(256, 1)

    def forward(self, x):
        h = self.state_layer(self.state_features(x))
        return self.value_out(self.head[:3](h))      # ReLU, Linear(512, 256), ReLU


def policy_logits(net, x, masks, chunk=None):
    if not isinstance(net, QSA_DQN):
        return net(x).masked_fill(~masks, -1e9)
    if chunk is not None and x.shape[0] > chunk:
        parts = []
        for start in range(0, x.shape[0], chunk):
            end = start + chunk
            part = policy_logits(net, x[start:end], masks[start:end])
            parts.append(part)
        return torch.cat(parts)
    rows, actions = masks.nonzero(as_tuple=True)
    scores = net(x, rows, actions)
    dense = torch.full(masks.shape, -1e9, dtype=scores.dtype, device=scores.device)
    return dense.index_put((rows, actions), scores)


def is_qsa_state(state_dict):
    return "state_layer.weight" in state_dict


def make_policy_net(state_dict, spec, feature_size):

    #Build the network a saved policy needs 
    #and load the weights into it

    if not is_qsa_state(state_dict):
        network = DQN(spec.n_actions, feature_size)
    else:
        network = QSA_DQN(spec, feature_size)
    network.load_state_dict(state_dict)
    return network


class Agent:
    """
    Implementing Agent DQL Algorithm
    """

    def __init__(self, env:gym.Env, hyperparameters:Hyperparameters, device = False):

        # Some Initializations
        if not device:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = device

        # Attention: <self.hp> contains all hyperparameters that you need
        # Checkout the Hyperparameter Class
        self.hp = hyperparameters


        self.epsilon = self.hp.epsilon_start
        self.loss_list = []
        self.current_loss = 0
        self.episode_counts = 0

        self.action_space  = env.action_space
        self.feature_space = env.observation_space
        self.replay_buffer = Replay_Buffer(self.hp.buffer_size, device = self.device)

        # Initiate the online and Target DQNs
        # per_mon: one Q head per active pokemon (2 x 25 outputs) instead of one
        # Q-value per joint action (625 outputs), see joint_q / apply_SGD
        num_actions = self.action_space.n
        self.slot_actions = int(round(np.sqrt(num_actions)))
        if self.hp.per_mon:
            num_actions = 2 * self.slot_actions
        feature_size = self.feature_space.shape[0]
        # qsa: q(s, a) network, the action is an input (only legal actions are ever scored)
        if self.hp.qsa:
            make_net = lambda: QSA_DQN(spec=env.actions, feature_size=feature_size)
        else:
            make_net = lambda: DQN(num_actions = num_actions, feature_size = feature_size)
        self.onlineDQN = make_net()
        self.onlineDQN.to(self.device)
        self.targetDQN = make_net()
        self.targetDQN.to(self.device)
        if self.hp.init_weights:
            # Warm start, e.g. from a BC clone or a Q-calibrated clone (src/bc)
            self.onlineDQN.load_state_dict(torch.load(self.hp.init_weights, map_location=self.device))
            print(f"online and target DQN start from {self.hp.init_weights}")
        self.targetDQN.load_state_dict(self.onlineDQN.state_dict())

        self.loss_function = nn.MSELoss()

        # Optional DQfD margin loss on expert demos: keeps the greedy action near the demo labels
        self.demos = None
        if self.hp.demo_lambda > 0:
            self.load_demo_labels(feature_size, num_actions)

        # set the optimizer to Adam and call it <self.optimizer>, i.e., self.optimizer = optim.Adam()
        self.optimizer = torch.optim.Adam(self.onlineDQN.parameters(), lr=self.hp.learning_rate)


    def load_demo_labels(self, feature_size, num_actions):
        """
        Load the demo states and label each one with the greedy action of hp.demo_label_weights
        """
        from bc_utils import greedy_labels, load_demos

        demos = load_demos(self.hp.demo_dir)
        label_net = DQN(num_actions = num_actions, feature_size = feature_size).to(self.device)
        label_net.load_state_dict(torch.load(self.hp.demo_label_weights, map_location=self.device))
        labels = greedy_labels(label_net, demos["obs"], demos["masks"], self.device)
        self.demos = (torch.as_tensor(demos["obs"], dtype=torch.float32, device=self.device), torch.as_tensor(labels, device=self.device), torch.as_tensor(demos["masks"], dtype=torch.bool, device=self.device))
        print(f"margin loss on {len(labels)} demo states from {self.hp.demo_dir} (lambda {self.hp.demo_lambda}, margin {self.hp.demo_margin})")

    def demo_loss(self):
        """
        DQfD large-margin loss on one batch of demo states
        """
        from bc_utils import margin_loss

        obs, labels, masks = self.demos
        idx = torch.randint(len(labels), (self.hp.batch_size,), device=self.device)
        q = self.joint_q(self.onlineDQN(obs[idx]))
        return margin_loss(q, labels[idx], masks[idx], self.hp.demo_margin)


    def joint_q(self, output):
        if not self.hp.per_mon:
            return output
        q = output.reshape(*output.shape[:-1], 2, self.slot_actions)
        return (q[..., 0, :, None] + q[..., 1, None, :]).flatten(start_dim=-2)

    def masked_argmax(self, q_values, mask):
        """
        argmax over the legal actions only (mask: int8/bool array, 1 = legal)
        """
        mask = torch.as_tensor(mask, dtype=torch.bool, device=q_values.device)
        return torch.argmax(q_values.masked_fill(~mask, -float("inf"))).item()

    def qsa_argmax(self, state, mask):
        #q(s, a) network: score only the legal actions, return the best one (0 if none is legal)
        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            return 0
        actions = torch.as_tensor(legal, dtype=torch.long, device=self.device)
        state_idx = torch.zeros_like(actions)
        q = self.onlineDQN(state.reshape(1, -1), state_idx, actions)
        return int(legal[torch.argmax(q).item()])


    def epsilon_greedy(self, state, mask):
        """
        Implement epsilon-greedy policy (over the legal actions)
        """
        # This function should return the action chosen by epsilon greedy algorithm #
        if self.hp.qsa:
            if np.random.rand() < self.epsilon:
                return int(self.action_space.sample(mask=mask))
            with torch.no_grad():
                return self.qsa_argmax(state, mask)
        with torch.no_grad():
            output = self.joint_q(self.onlineDQN(state)) # should be (num_actions,)
            random_value = np.random.rand()
            if random_value < self.epsilon:
                # uniform over the legal actions
                return int(self.action_space.sample(mask=mask))
            else:
                # return the index of the max legal action value
                return self.masked_argmax(output, mask)

    def greedy(self, state, mask):
        """
        Implement greedy policy (over the legal actions)
        """
        # This function should return the action chosen by greedy algorithm #
        with torch.no_grad():
            if self.hp.qsa:
                return self.qsa_argmax(state, mask)
            output = self.joint_q(self.onlineDQN(state)) # should be (num_actions,)
            return self.masked_argmax(output, mask)



    def apply_SGD(self, ended):
        """
        Train DQN
            ended (bool): Indicates whether the episode meets a terminal state or not. If ended,
            calculate the loss of the episode.
        """

        # Sample from the replay buffer
        states, actions, next_states, rewards, terminals, next_masks = self.replay_buffer.sample(self.hp.batch_size)

        # Q heads: joint = 1 head over the 625 joint actions
        # per_mon = 2 heads (one per pokemon) over its 25 actions. Each pokemon is its own
        # Q-learner on the team reward, its ally's choice is just part of the environment
        # qsa = q(s, a) network, only the legal next actions are scored
        if self.hp.qsa:
            Q_hat, next_target_q_value = self.qsa_targets(states, actions, next_states, next_masks)
            rewards = rewards.unsqueeze(1)
            terminals = terminals.unsqueeze(1)
        elif self.hp.per_mon:
            S = self.slot_actions
            actions = torch.stack([actions // S, actions % S], dim=1)                     # batch_size x 2
            joint_masks = next_masks.reshape(-1, S, S)
            next_masks = torch.stack([joint_masks.any(2), joint_masks.any(1)], dim=1)  # batch_size x 2 x S
        else:
            actions = actions.unsqueeze(1)                                               # batch_size x 1
            next_masks = next_masks.unsqueeze(1)                                         # batch_size x 1 x 625
        if not self.hp.qsa:
            heads = lambda net, x: net(x).reshape(next_masks.shape)                      # batch_size x heads x actions per head
            rewards = rewards.unsqueeze(1)
            terminals = terminals.unsqueeze(1)

            # Compute <Q_hat> using the online DQN
            # states should be batch_size x feature_size, rewards is batch_size x 1, actions is batch_size x heads
            Q_hat = heads(self.onlineDQN, states).gather(2, actions.unsqueeze(2)).squeeze(2) # should be batch_size x heads

            with torch.no_grad():
                # Compute the maximum Q-value (over legal next actions) for off-policy update and call it <next_target_q_value>
                next_target_q = heads(self.targetDQN, next_states) # should be batch_size x heads x actions per head
                if self.hp.double_dqn:
                    # Double DQN: the online DQN picks the best legal next action and the
                    # target DQN evaluates it (reduces the max-operator overestimation)
                    next_online_q = heads(self.onlineDQN, next_states).masked_fill(~next_masks, -1e9)
                    next_actions = torch.argmax(next_online_q, dim=2, keepdim=True)
                    next_target_q_value = next_target_q.gather(2, next_actions).squeeze(2) # should be batch_size x heads
                else:
                    next_target_q = next_target_q.masked_fill(~next_masks, -1e9) # illegal next actions can't be the max
                    next_target_q_value, _ = torch.max(next_target_q, dim=2) # should be batch_size x heads


        next_target_q_value[terminals.expand_as(next_target_q_value)] = 0 # Set Q-value for terminal states to zero (their mask is all zeros)
        # Compute the Q-estimator and call it <y>
        y = rewards + self.hp.discount_factor * next_target_q_value
        loss = self.loss_function(Q_hat, y) # Compute the loss

        # Update the running loss and learned counts for logging and plotting
        self.current_loss += loss.item()
        self.episode_counts += 1

        if ended:
            episode_loss = self.current_loss / self.episode_counts # Average loss per episode
            # Track the loss for final graph
            self.loss_list.append(episode_loss)
            self.current_loss = 0
            self.episode_counts = 0

        if self.demos is not None:
            # The logged loss above stays the TD loss only
            loss = loss + self.hp.demo_lambda * self.demo_loss()

        # Apply backpropagation
        self.optimizer.zero_grad()
        loss.backward()



        # Clip the gradients
        # It's just to avoid gradient explosion
        torch.nn.utils.clip_grad_norm_(self.onlineDQN.parameters(), 2)

        # Update DQN by using the optimizer: <self.optimizer>
        self.optimizer.step()

    def qsa_targets(self, states, actions, next_states, next_masks):
        #q(s, a) network: Q_hat = q(s, a) and the bootstrap value of the next state, max over
        # its legal actions only. Both are batch_size x 1

        B = states.shape[0]
        rows = torch.arange(B, device=self.device)
        Q_hat = self.onlineDQN(states, rows, actions).unsqueeze(1)

        with torch.no_grad():
            # (state row, action) pairs of the legal next actions; terminal masks are all zero
            pair_rows, pair_actions = next_masks.nonzero(as_tuple=True)
            has_legal = next_masks.any(dim=1)
            if self.hp.double_dqn:
                scorer = self.onlineDQN
            else:
                scorer = self.targetDQN
            dense = torch.full(next_masks.shape, -float("inf"), device=self.device)
            if len(pair_rows):
                dense[pair_rows, pair_actions] = scorer(next_states, pair_rows, pair_actions)
            if self.hp.double_dqn:
                # online net picks the best legal next action, target net evaluates it
                next_actions = torch.argmax(dense, dim=1)
                next_value = self.targetDQN(next_states, rows, next_actions)
            else:
                next_value = dense.max(dim=1).values
            next_value = torch.where(has_legal, next_value, torch.zeros_like(next_value))
        return Q_hat, next_value.unsqueeze(1)

    def update_target(self):
        """
        Update the target network
        """
        # Copy the online DQN into target DQN
        self.targetDQN.load_state_dict(self.onlineDQN.state_dict())


    def update_epsilon(self):
        """
        reduce epsilon by the decay factor
        """
        # Gradually reduce epsilon
        self.epsilon = max(0.01, self.epsilon * self.hp.epsilon_decay)


    def save(self, path):
        """
        Save the parameters of the main network to a file with .pth extention
        This can be used for later test of the trained agent
        """
        torch.save(self.onlineDQN.state_dict(), path)


class PolicyValueNetwork(DQN):
    """Reuse the DQN embeddings and trunk for joint-action logits and V(s)."""

    def __init__(self, num_actions, feature_size):
        super().__init__(num_actions + 1, feature_size)

    def forward(self, state, *, with_value=False):
        output = super().forward(state)
        # Training also uses the last output, the scalar state value.
        logits = output[..., :-1]
        return (logits, output[..., -1]) if with_value else logits

    def policy(self, state, mask):
        logits, value = self(state, with_value=True)
        legal = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
        if not legal.any(dim=-1).all():
            raise ValueError("No legal action at a learner decision")
        # illegal move pairs get zero probability
        return torch.distributions.Categorical(logits=logits.masked_fill(~legal, -torch.inf)), value
