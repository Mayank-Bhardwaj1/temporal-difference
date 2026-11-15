"""
DQN (Mnih et al., Nature 2015) for KuaiRecFatigueEnv, with the standard stabilisers:
experience replay, a target network (Polyak averaging), Double-DQN targets (van Hasselt et al. 2016),
Huber loss and gradient clipping. Invalid genres are masked both when acting and when bootstrapping.

Two Q-network architectures:
  "shared"   (default) Q(s, a) = f(state context, features of genre a, learned embedding of a).
             ONE network scores every genre, so what it learns about fatigue and predicted quality in common
             genres transfers to rare ones. With 31 genres of very different sizes this matters: a separate
             output head per genre leaves rarely-chosen genres badly trained and over-valued.
  "standard" the textbook MLP: obs -> one output per action. Kept for comparison.
  "dueling"  shared network + dueling decomposition (Wang et al. 2016): Q = V(s) + A(s, a) - mean_a A(s, a).
             V ("how good is this moment") is computed ONCE per state, so its error is identical for every
             genre and cancels when choosing; only the advantages A decide the action.
  "decomposed" Q = R(s, a) + C(s, a). R is the immediate reward, trained on r_t alone (the clean signal a
             gamma = 0 learner already masters); C is the continuation (everything after this step), a
             dueling network trained on the bootstrapped remainder. The noisy future can no longer drown
             the immediate differences between genres; at gamma = 0, C is trained to 0 and R is the bandit.

Rewards are multiplied by `reward_scale` before learning (Q-values in scaled units; the argmax is unchanged).

Two stabilisers against value divergence at high gamma (the "deadly triad", Sutton & Barto Ch. 11):
  n_step     learn from n real rewards before bootstrapping (see nstep.py); n >= session length = Monte Carlo
  value_max  clip every target to [0, value_max] (rewards are >= 0 and a session's return is bounded, so values
             outside this range are impossible; without the cap, gamma = 0.99 predicted ~1,400 vs a real ~14)

gamma is the experimental knob. gamma = 0 makes the target just r, i.e. a neural contextual bandit that sees
exactly the same state, so the gamma sweep isolates the value of planning ahead.

Episode ends: `terminated` (user left) and `truncated` (max_steps, or nothing left to show) are both genuine
ends of the session -- time is part of the observation -- so we never bootstrap past either.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..agent_api import Agent
from .nstep import NStepBuffer

NEG = -1e9   # finite "minus infinity" for masked Q-values (avoids inf * 0 = nan in the target)


def _mlp(d_in, hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, d_out))


class QNet(nn.Module):
    """Standard DQN head: obs -> Q-value for every action."""
    def __init__(self, obs_dim, n_actions, hidden=256):
        super().__init__()
        self.net = _mlp(obs_dim, hidden, n_actions)

    def forward(self, x):
        return self.net(x)


class SharedQNet(nn.Module):
    """Q(s, a) = MLP([user, fatigue vector, step,  score_a, fatigue_a,  embedding_a]) for every a at once."""
    def __init__(self, obs_slices, n_actions, hidden=256, action_emb=8):
        super().__init__()
        self.sl = {k: (v.start, v.stop) for k, v in obs_slices.items()}
        self.n_actions = n_actions
        d_user = self.sl["user"][1] - self.sl["user"][0]
        self.emb = nn.Embedding(n_actions, action_emb)
        self.net = _mlp(d_user + n_actions + 1 + 2 + action_emb, hidden, 1)

    def _part(self, x, name):
        a, b = self.sl[name]
        return x[:, a:b]

    def _ctx(self, x):
        return torch.cat([self._part(x, "user"), self._part(x, "fatigue"), self._part(x, "step")], dim=1)

    def forward(self, x):
        B, A = x.shape[0], self.n_actions
        ctx = self._ctx(x)
        per_action = torch.stack([self._part(x, "genre_scores"), self._part(x, "fatigue")], dim=2)  # (B, A, 2)
        emb = self.emb.weight.unsqueeze(0).expand(B, A, -1)                                        # (B, A, k)
        inp = torch.cat([ctx.unsqueeze(1).expand(B, A, ctx.shape[1]), per_action, emb], dim=2)     # (B, A, d)
        return self.net(inp).squeeze(-1)                                                           # (B, A)


class DuelingSharedQNet(SharedQNet):
    """Q(s, a) = V(s) + A(s, a) - mean_a A(s, a); A is the shared per-genre network, V sees the state only."""
    def __init__(self, obs_slices, n_actions, hidden=256, action_emb=8):
        super().__init__(obs_slices, n_actions, hidden, action_emb)
        d_user = self.sl["user"][1] - self.sl["user"][0]
        self.v = _mlp(d_user + n_actions + 1, hidden, 1)

    def forward(self, x):
        adv = super().forward(x)                                   # (B, A)
        return self.v(self._ctx(x)) + adv - adv.mean(dim=1, keepdim=True)


class DecomposedQNet(nn.Module):
    """Q(s, a) = R(s, a) + C(s, a): immediate-reward head + dueling continuation head."""
    def __init__(self, obs_slices, n_actions, hidden=256, action_emb=8):
        super().__init__()
        self.r = SharedQNet(obs_slices, n_actions, hidden, action_emb)
        self.c = DuelingSharedQNet(obs_slices, n_actions, hidden, action_emb)

    def forward(self, x, parts=False):
        r, c = self.r(x), self.c(x)
        return (r, c) if parts else r + c


ARCHS = ("shared", "standard", "dueling", "decomposed")


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, n_actions, seed=0):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.next_mask = np.zeros((capacity, n_actions), bool)
        self.disc = np.zeros(capacity, np.float32)      # gamma^n for n-step targets (0 when done)
        self.rew1 = np.zeros(capacity, np.float32)      # immediate reward r_t (for the decomposed net)
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, act, rew, next_obs, done, next_mask, disc, rew1):
        i = self.ptr
        self.rew1[i] = rew1
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i], self.next_mask[i], self.disc[i] = next_obs, done, next_mask, disc
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.integers(0, self.size, n)
        return (self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx],
                self.done[idx], self.next_mask[idx], self.disc[idx], self.rew1[idx])


class DQNAgent(Agent):
    def __init__(self, obs_dim, n_actions, obs_slices=None, arch="shared", gamma=0.99, lr=5e-4,
                 hidden=256, batch_size=128, buffer_size=100_000, learn_start=2_000, train_every=1,
                 tau=0.005, eps_start=1.0, eps_end=0.05, double=True, grad_clip=10.0,
                 reward_scale=0.1, n_step=1, value_max=None, seed=0):
        if arch not in ARCHS:
            raise ValueError(f"arch must be one of {ARCHS}")
        if arch != "standard" and obs_slices is None:
            raise ValueError(f"arch={arch!r} needs obs_slices (pass env.obs_slices)")
        torch.manual_seed(seed)
        net_cls = {"shared": SharedQNet, "dueling": DuelingSharedQNet, "decomposed": DecomposedQNet}
        make = (lambda: QNet(obs_dim, n_actions, hidden)) if arch == "standard" \
            else (lambda: net_cls[arch](obs_slices, n_actions, hidden))
        self.q, self.q_target = make(), make()
        self.q_target.load_state_dict(self.q.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = ReplayBuffer(buffer_size, obs_dim, n_actions, seed)
        self.rng = np.random.default_rng(seed)
        self.arch, self.gamma, self.batch_size, self.learn_start = arch, gamma, batch_size, learn_start
        self.train_every, self.tau, self.double, self.grad_clip = train_every, tau, double, grad_clip
        self.reward_scale = reward_scale
        self.n_step = n_step
        self.nstep = NStepBuffer(n_step, gamma)
        # cap on targets, in the agent's scaled units (value_max is given in reward units)
        self.value_max = None if value_max is None else float(value_max) * reward_scale
        self.eps_start, self.eps_end, self.epsilon = eps_start, eps_end, eps_start
        self.training, self.steps, self.losses = True, 0, []
        self.name = f"DQN (gamma={gamma:g}" + (f", n={n_step}" if n_step > 1 else "") + ")"

    # -- exploration schedule: call with the fraction of the schedule elapsed (0..1) -----------
    def set_exploration(self, frac):
        self.epsilon = self.eps_start + (self.eps_end - self.eps_start) * min(1.0, max(0.0, frac))

    def _q_values(self, obs):
        with torch.no_grad():
            return self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    def value(self, obs, info):
        """Predicted value of the best valid action, in reward units (diagnostic for over-estimation)."""
        q = self._q_values(obs)
        return float(q[info["action_mask"]].max()) / self.reward_scale

    # -- Agent API -----------------------------------------------------------------------------
    def begin_episode(self, obs, info):
        self.nstep.reset()

    def act(self, obs, info):
        mask = info["action_mask"]
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        q = self._q_values(obs)
        q[~mask] = -np.inf
        return int(np.argmax(q))

    def update(self, obs, action, reward, next_obs, terminated, truncated, info):
        if not self.training:
            return
        done = bool(terminated or truncated)
        for o, a, R, o2, d, m2, disc, r0 in self.nstep.push(obs, action, reward * self.reward_scale,
                                                            next_obs, done, info["action_mask"]):
            self.buf.add(o, a, R, o2, float(d), m2, disc, r0)
        self.steps += 1
        if self.buf.size >= self.learn_start and self.steps % self.train_every == 0:
            self.losses.append(self._learn())

    # -- learning ------------------------------------------------------------------------------
    def _learn(self):
        o, a, r, o2, d, m2, disc, r1 = (torch.as_tensor(x) for x in self.buf.sample(self.batch_size))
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
                target = r + disc * (1.0 - d) * q2              # disc = gamma^n (n = 1: plain DQN)
            if self.value_max is not None:
                target = target.clamp(0.0, self.value_max)
        idx = a.unsqueeze(1)
        if self.arch == "decomposed":
            # immediate head learns r_t alone; continuation head learns the rest of the target
            r_pred, c_pred = self.q(o, parts=True)
            loss = (F.smooth_l1_loss(r_pred.gather(1, idx).squeeze(1), r1)
                    + F.smooth_l1_loss(c_pred.gather(1, idx).squeeze(1), target - r1))
        else:
            loss = F.smooth_l1_loss(self.q(o).gather(1, idx).squeeze(1), target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.opt.step()
        with torch.no_grad():   # Polyak-averaged target network
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.mul_(1.0 - self.tau).add_(self.tau * p)
        return loss.item()

    def save(self, path):
        torch.save({"q": self.q.state_dict(), "gamma": self.gamma, "arch": self.arch, "n_step": self.n_step}, path)

    def load(self, path):
        state = torch.load(path, map_location="cpu")
        self.q.load_state_dict(state["q"])
        self.q_target.load_state_dict(state["q"])
