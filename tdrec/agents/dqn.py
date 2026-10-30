"""
DQN (Mnih et al., Nature 2015) for KuaiRecFatigueEnv, with the standard stabilisers:
experience replay, a target network (Polyak averaging), Double-DQN targets (van Hasselt et al. 2016),
Huber loss and gradient clipping. Invalid genres are masked both when acting and when bootstrapping.

gamma is the experimental knob. gamma = 0 turns the target into just r, i.e. a neural contextual bandit
that sees exactly the same state, so the gamma sweep isolates the value of planning ahead.

Episode ends: both `terminated` (user left) and `truncated` (max_steps reached, or nothing left to
show) are genuine ends of the session -- time is part of the observation -- so we never bootstrap
past either.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..agent_api import Agent

NEG = -1e9   # finite "minus infinity" for masked Q-values (avoids inf * 0 = nan in the target)


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, n_actions, seed=0):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.next_mask = np.zeros((capacity, n_actions), bool)
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, act, rew, next_obs, done, next_mask):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i], self.next_mask[i] = next_obs, done, next_mask
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.integers(0, self.size, n)
        return (self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx],
                self.done[idx], self.next_mask[idx])


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


class DQNAgent(Agent):
    def __init__(self, obs_dim, n_actions, gamma=0.99, lr=5e-4, hidden=256, batch_size=128,
                 buffer_size=100_000, learn_start=2_000, train_every=1, tau=0.005,
                 eps_start=1.0, eps_end=0.05, double=True, grad_clip=10.0, seed=0):
        torch.manual_seed(seed)
        self.q = QNet(obs_dim, n_actions, hidden)
        self.q_target = QNet(obs_dim, n_actions, hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = ReplayBuffer(buffer_size, obs_dim, n_actions, seed)
        self.rng = np.random.default_rng(seed)
        self.gamma, self.batch_size, self.learn_start = gamma, batch_size, learn_start
        self.train_every, self.tau, self.double, self.grad_clip = train_every, tau, double, grad_clip
        self.eps_start, self.eps_end, self.epsilon = eps_start, eps_end, eps_start
        self.training, self.steps, self.losses = True, 0, []
        self.name = f"DQN (gamma={gamma:g})"

    # -- exploration schedule: call with the fraction of the schedule elapsed (0..1) -----------
    def set_exploration(self, frac):
        self.epsilon = self.eps_start + (self.eps_end - self.eps_start) * min(1.0, max(0.0, frac))

    # -- Agent API -----------------------------------------------------------------------------
    def act(self, obs, info):
        mask = info["action_mask"]
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
        q[~mask] = -np.inf
        return int(np.argmax(q))

    def update(self, obs, action, reward, next_obs, terminated, truncated, info):
        if not self.training:
            return
        done = float(terminated or truncated)
        self.buf.add(obs, action, reward, next_obs, done, info["action_mask"])
        self.steps += 1
        if self.buf.size >= self.learn_start and self.steps % self.train_every == 0:
            self.losses.append(self._learn())

    # -- learning ------------------------------------------------------------------------------
    def _learn(self):
        o, a, r, o2, d, m2 = (torch.as_tensor(x) for x in self.buf.sample(self.batch_size))
        q = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.gamma == 0:
                target = r
            else:
                q2_target = self.q_target(o2)
                neg = torch.full_like(q2_target, NEG)
                if self.double:   # online net picks the action, target net evaluates it
                    a2 = torch.where(m2, self.q(o2), neg).argmax(dim=1, keepdim=True)
                    q2 = q2_target.gather(1, a2).squeeze(1)
                else:
                    q2 = torch.where(m2, q2_target, neg).max(dim=1).values
                target = r + self.gamma * (1.0 - d) * q2
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.opt.step()
        with torch.no_grad():   # Polyak-averaged target network
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.mul_(1.0 - self.tau).add_(self.tau * p)
        return float(loss)

    def save(self, path):
        torch.save({"q": self.q.state_dict(), "gamma": self.gamma}, path)

    def load(self, path):
        state = torch.load(path, map_location="cpu")
        self.q.load_state_dict(state["q"])
        self.q_target.load_state_dict(state["q"])
