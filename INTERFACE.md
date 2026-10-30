# Environment and agent interface (frozen; change only by team agreement)

## Episode
One episode = one user's session. `reset()` samples a user from the split (`"train"` or `"test"`),
or pass `options={"user_index": i}`. Seeding: `env.reset(seed=s)` makes the user choice and all exit
draws reproducible.

## Action
`Discrete(G)`: a genre (KuaiRec: G = 31 tags; a video's genre is its first tag). The env serves the user's
best unseen video in that genre by predicted score. `info["action_mask"]` (bool, length G) marks genres
that still have unseen videos for this user. A masked action ends the session with reward 0.

## Observation: float32 vector, use `env.obs_slices`
| slice | size | meaning |
|---|---|---|
| `user` | k (32) | user embedding from the big matrix, standardised per dimension (mean 0, std 1 across users) |
| `fatigue` | G | per-genre fatigue × (1 − rho), in [0, 1] |
| `genre_scores` | G | predicted score of the next video in each genre (0 if none left) |
| `step` | 1 | step / max_steps |

## Reward and dynamics (EnvConfig)
- reward = min(true watch ratio, `reward_cap`) × exp(−beta × f_g), using fatigue *before* this step
- fatigue: f ← rho·f, then f_g += 1
- exit: P(leave) = p0 + (1 − p0) · kappa · (1 − exp(−beta × f_g)) → `terminated=True`
- `truncated=True` at `max_steps` or when no genre has unseen videos
- defaults: beta = 0.2 (swept), rho = 0.8, kappa = 0.3, p0 = 0.05, max_steps = 100, reward_cap = 3.0
- `min_genre_size` (default 0): genres with fewer videos are never offered (robustness check for tiny genres)

`info` after `step`: `action_mask, user_id, step, video_id, genre, raw_watch_ratio, fatigue_multiplier, p_exit, invalid_action`.
Agents may log these but **must not use `raw_watch_ratio` / `video_id` for decisions** (that would leak the answer).

## Agent contract (`tdrec/agent_api.py`)
```python
class Agent:
    def begin_episode(self, obs, info): ...
    def act(self, obs, info) -> int: ...                     # respect info["action_mask"]
    def update(self, obs, action, reward, next_obs, terminated, truncated, info): ...
returns, lengths = run(env, agent, n_episodes, seed, learn=True)
```
- Bandits: ignore `next_obs`. Disjoint LinUCB = one linear model per genre, context = the full `obs`.
- DQN: TD target r + gamma·max Q(next_obs), masking invalid actions in the max and in action selection. Do not bootstrap
  when the episode ended (`terminated` **or** `truncated`): time is part of the observation, and both truncation
  causes (max_steps, nothing left to show) are genuine ends of the session.
- Metric everyone reports: undiscounted session return on **test** users, 5 seeds, mean ± 95% CI.
