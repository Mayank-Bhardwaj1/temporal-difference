"""
n-step returns for DQN (Sutton & Barto, Ch. 7). Pure Python, no torch, so it can be unit-tested anywhere.

One-step DQN learns from  r_t + gamma * max_a Q(s_{t+1}, a): one real reward, then the network's own
guess. With bootstrapping that guess can run away (the "deadly triad"). n-step targets use n REAL
rewards before bootstrapping:

    G = r_t + gamma r_{t+1} + ... + gamma^(n-1) r_{t+n-1}   +   gamma^n * max_a Q(s_{t+n}, a)

If the episode ends inside the window, the target is just the real (discounted) rewards, no
bootstrap at all. Our sessions are short (~15 steps), so a large n (e.g. 100 = max session length)
gives pure Monte Carlo returns: the TD <-> Monte Carlo trade-off in a single knob.

push() is called once per environment step and returns the transitions that are now complete, as
tuples (obs, action, n_step_return, bootstrap_obs, done, bootstrap_mask, bootstrap_discount, first_reward).
first_reward is r_t alone; the "decomposed" DQN learns it separately from the rest of the return.
"""
from collections import deque


class NStepBuffer:
    def __init__(self, n, gamma):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n, self.gamma = int(n), float(gamma)
        self.window = deque()            # pending (obs, action, reward)

    def reset(self):
        self.window.clear()

    def _discounted_sum(self):
        g, disc = 0.0, 1.0
        for _, _, r in self.window:
            g += disc * r
            disc *= self.gamma
        return g

    def push(self, obs, action, reward, next_obs, done, next_mask):
        self.window.append((obs, action, reward))
        out = []
        if done:
            # the session ended: every pending start state gets its real discounted return, no bootstrap
            while self.window:
                o, a, r0 = self.window[0]
                out.append((o, a, self._discounted_sum(), next_obs, True, next_mask, 0.0, r0))
                self.window.popleft()
        elif len(self.window) == self.n:
            o, a, r0 = self.window[0]
            out.append((o, a, self._discounted_sum(), next_obs, False, next_mask, self.gamma ** self.n, r0))
            self.window.popleft()
        return out
