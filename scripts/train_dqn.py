"""
Train DQN on TRAIN users, then evaluate it greedily on TEST users against the reference policies on
the SAME test episodes (same users, same seeds), reporting paired differences with 95% CIs.

  python scripts/train_dqn.py --source synthetic --episodes 300           # quick smoke run
  python scripts/train_dqn.py --source kuairec --beta 0.4 --gamma 0.99    # a real run
  python scripts/train_dqn.py --source kuairec --beta 0.4 --gamma 0       # neural contextual bandit

Reference lines (they know the true beta and exit model; learned agents do not):
  greedy (myopic)          ignores fatigue
  fatigue-aware greedy     ~ the ceiling of a gamma = 0 learner
  exit-aware lookahead     a simple planner: the line DQN should approach
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tdrec import make_env
from tdrec.policies import GreedyPredicted, FatigueAwareGreedy, ExitAwareLookahead
from tdrec.agents.dqn import DQNAgent

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["kuairec", "synthetic"], default="synthetic")
p.add_argument("--beta", type=float, default=0.4, help="fatigue_strength")
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--episodes", type=int, default=5000, help="training episodes (train users)")
p.add_argument("--eval-episodes", type=int, default=1000, help="evaluation episodes (test users)")
p.add_argument("--explore-frac", type=float, default=0.5, help="fraction of training spent decaying epsilon")
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--arch", choices=["shared", "standard", "dueling", "decomposed"], default="shared",
               help="shared: one network scores every genre (default); standard: one head per genre; "
                    "dueling: shared + V(s)/A(s,a) split; decomposed: immediate-reward head + dueling continuation")
p.add_argument("--reward-scale", type=float, default=0.1)
p.add_argument("--n-step", type=int, default=1,
               help="real rewards before bootstrapping; >= max_steps (100) gives pure Monte Carlo returns")
p.add_argument("--value-clip", action="store_true",
               help="clip targets to [0, reward_cap * max_steps], the range a session's return can actually take")
p.add_argument("--hidden", type=int, default=256)
p.add_argument("--min-genre-size", type=int, default=0)
p.add_argument("--exit-sensitivity", type=float, default=None, help="override kappa (0 = fatigue never makes users leave)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results/dqn")
a = p.parse_args()

tag = (f"{a.source}_{a.arch}_beta{a.beta:g}_gamma{a.gamma:g}" + (f"_n{a.n_step}" if a.n_step > 1 else "")
       + ("_vclip" if a.value_clip else "") + (f"_kappa{a.exit_sensitivity:g}" if a.exit_sensitivity is not None else "")
       + f"_seed{a.seed}") + (f"_mgs{a.min_genre_size}" if a.min_genre_size else "")
os.makedirs(a.out, exist_ok=True)
env_kw = dict(fatigue_strength=a.beta, min_genre_size=a.min_genre_size)
if a.exit_sensitivity is not None:
    env_kw["exit_sensitivity"] = a.exit_sensitivity
env_train = make_env(a.source, split="train", **env_kw)
env_test = make_env(a.source, split="test", **env_kw)
agent = DQNAgent(env_train.obs_dim, env_train.action_space.n, obs_slices=env_train.obs_slices, arch=a.arch,
                 gamma=a.gamma, lr=a.lr, hidden=a.hidden, reward_scale=a.reward_scale, n_step=a.n_step,
                 value_max=(env_train.cfg.reward_cap * env_train.cfg.max_steps) if a.value_clip else None,
                 seed=a.seed)

# ------------------------------------------------------------------ training
print(f"training {agent.name}, {a.arch} network{', value clip on' if a.value_clip else ''}, "
      f"on {a.source} train users, beta={a.beta}, {a.episodes} episodes")
train_returns, t0 = np.zeros(a.episodes), time.time()
report_every = max(1, a.episodes // 20)
for ep in range(a.episodes):
    agent.set_exploration(ep / max(1, a.explore_frac * a.episodes))
    obs, info = env_train.reset(seed=1_000_000 * (a.seed + 1) + ep)   # disjoint from eval seeds
    agent.begin_episode(obs, info)
    done, G = False, 0.0
    while not done:
        act = agent.act(obs, info)
        nxt, r, term, trunc, info = env_train.step(act)
        agent.update(obs, act, r, nxt, term, trunc, info)
        obs, G, done = nxt, G + r, term or trunc
    train_returns[ep] = G
    if (ep + 1) % report_every == 0:
        recent = train_returns[max(0, ep + 1 - report_every): ep + 1].mean()
        loss = f"{np.mean(agent.losses[-500:]):.4f}" if agent.losses else "warm-up"   # no updates before learn_start
        print(f"  ep {ep + 1:>6}  return(last {report_every}) {recent:6.2f}  eps {agent.epsilon:.2f}  "
              f"loss {loss:>7}  steps {agent.steps:,}  {time.time() - t0:5.0f}s")
agent.save(os.path.join(a.out, f"dqn_{tag}.pt"))

# ------------------------------------------------------------------ evaluation (paired, test users)
def evaluate(env, act_fn, reset_fn, n, seed=10_000):
    R, L = np.zeros(n), np.zeros(n, dtype=int)
    counts = np.zeros(env.action_space.n, dtype=int)
    for e in range(n):
        obs, info = env.reset(seed=seed + e)
        reset_fn(obs, info)
        done, G = False, 0.0
        while not done:
            act = act_fn(obs, info); counts[act] += 1
            obs, r, term, trunc, info = env.step(act)
            G += r; done = term or trunc
        R[e], L[e] = G, info["step"]
    return R, L, counts

agent.training = False
results = {agent.name: evaluate(env_test, agent.act, agent.begin_episode, a.eval_episodes)}
for pol in [GreedyPredicted(env_test), FatigueAwareGreedy(env_test), ExitAwareLookahead(env_test, V=20)]:
    results[pol.name] = evaluate(env_test, pol, lambda o, i, pol=pol: pol.reset(), a.eval_episodes)

def ci(x): return 1.96 * x.std(ddof=1) / np.sqrt(len(x))
print(f"\nTest users, beta={a.beta}, {a.eval_episodes} episodes")
print(f"{'policy':<28} | {'session return':>16} | {'length':>6}")
for name, (R, L, _) in results.items():
    print(f"{name:<28} | {R.mean():>8.2f} ± {ci(R):<5.2f} | {L.mean():>6.1f}")

R_dqn = results[agent.name][0]
print(f"\nPaired difference, {agent.name} minus reference (mean ± 95% CI):")
paired = {}
for name, (R, _, _) in results.items():
    if name == agent.name:
        continue
    d = R_dqn - R
    paired[name] = (float(d.mean()), float(ci(d)))
    verdict = "better" if d.mean() - ci(d) > 0 else ("worse" if d.mean() + ci(d) < 0 else "tie")
    print(f"  vs {name:<26} {d.mean():+6.2f} ± {ci(d):4.2f}   ({verdict})")

# over-estimation check: predicted value of the start state vs the return actually obtained
if a.gamma >= 0.9:
    n0 = min(200, a.eval_episodes)
    v0 = np.mean([agent.value(*env_test.reset(seed=10_000 + e)) for e in range(n0)])
    print(f"\nStart-state value: predicted {v0:.2f}  vs  actual mean return {R_dqn[:n0].mean():.2f}"
          f"   (similar = calibrated; much larger = over-estimation)")

# which genres does the agent use? (tiny genres could be a loophole for dodging fatigue)
counts = results[agent.name][2]
share = counts / max(1, counts.sum())
tiny = env_test.genre_sizes < 10
print(f"\nDQN genre usage: top genres {', '.join(f'g{g}:{share[g]:.0%}' for g in np.argsort(-share)[:5])}"
      f"  |  share on tiny genres (<10 videos): {share[tiny].sum():.1%}")

# ------------------------------------------------------------------ save
summary = {"args": vars(a), "train_returns": train_returns.tolist(),
           "test": {n: {"mean": float(R.mean()), "ci95": float(ci(R)), "mean_length": float(L.mean())}
                    for n, (R, L, _) in results.items()},
           "paired_vs_reference": paired, "genre_share": share.tolist(),
           "tiny_genre_share": float(share[tiny].sum())}
with open(os.path.join(a.out, f"dqn_{tag}.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    w = max(1, min(200, a.episodes // 10))
    smooth = np.convolve(train_returns, np.ones(w) / w, mode="valid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(w, a.episodes + 1), smooth, label=f"{agent.name}, training (moving avg {w})")
    for (name, (R, _, _)), c in zip(list(results.items())[1:], ["gray", "tab:orange", "tab:green"]):
        ax.axhline(R.mean(), ls="--", color=c, label=f"{name} (test)")
    ax.axhline(R_dqn.mean(), ls="-", color="tab:blue", lw=2, alpha=.5, label=f"{agent.name} (test, greedy)")
    ax.set_xlabel("training episode"); ax.set_ylabel("session return")
    ax.set_title(f"DQN on {a.source}, beta={a.beta}, gamma={a.gamma}"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"dqn_{tag}.png"), dpi=120)
    print("saved", os.path.join(a.out, f"dqn_{tag}.png"))
except ImportError:
    pass
