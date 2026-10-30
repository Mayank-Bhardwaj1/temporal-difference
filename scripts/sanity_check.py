"""
Week-2 checkpoint: before training RL, check the environment gives a long-horizon agent something
to learn. Two questions, answered at the highest fatigue strength with paired 95% CIs
(every policy sees the same users and seeds, so differences are paired per episode):

  Q1  Does variety pay?            best variety policy  vs  plain greedy
  Q2  Is there headroom beyond     best lookahead       vs  fatigue-aware greedy
      the best MYOPIC agent?                                (~ the ceiling of a gamma = 0 learner)

Q2 is the one that matters for the research question: a contextual bandit gets fatigue in its
state, so long-horizon RL only has an edge if planning around EXIT risk beats myopic optimisation.

  python scripts/sanity_check.py --source synthetic
  python scripts/sanity_check.py --source kuairec --episodes 1000
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tdrec import make_env
from tdrec.policies import (RandomPolicy, GreedyPredicted, RotateTopK, RandomTopK,
                            FatigueAwareGreedy, ExitAwareLookahead, run_episodes)

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["kuairec", "synthetic"], default="synthetic")
p.add_argument("--episodes", type=int, default=500)
p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.4, 0.8, 1.6])
p.add_argument("--out", default="results/sanity_check")
a = p.parse_args()

def policies(env):
    return [GreedyPredicted(env), FatigueAwareGreedy(env),
            RotateTopK(env, k=5), RotateTopK(env, k=10), RandomTopK(env, k=10), RandomPolicy(env),
            ExitAwareLookahead(env, V=5), ExitAwareLookahead(env, V=20)]

VARIETY = ("rotate", "random")
LOOKAHEAD = ("exit-aware",)
results = {}                                   # (beta, name) -> per-episode returns
rows = []
for beta in a.betas:
    env = make_env(a.source, split="test", fatigue_strength=beta)
    for pol in policies(env):
        R, L = run_episodes(env, pol, a.episodes, seed=10_000)
        results[(beta, pol.name)] = R
        rows.append((beta, pol.name, R.mean(), 1.96 * R.std(ddof=1) / np.sqrt(len(R)), L.mean()))

print(f"\n{'beta':>5} | {'policy':<26} | {'session return':>16} | {'length':>6}")
for beta, name, m, ci, l in rows:
    sep = "\n" if name.startswith("greedy") and beta != a.betas[0] else ""
    print(f"{sep}{beta:>5} | {name:<26} | {m:>8.2f} ± {ci:<5.2f} | {l:>6.1f}")

def paired(beta, x, y):
    d = results[(beta, x)] - results[(beta, y)]
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))

def best(beta, prefixes):
    names = [n for (b, n) in results if b == beta and n.startswith(prefixes)]
    return max(names, key=lambda n: results[(beta, n)].mean())

print("\nPaired differences (mean ± 95% CI), per beta:")
for beta in a.betas:
    v, l = best(beta, VARIETY), best(beta, LOOKAHEAD)
    d1, c1 = paired(beta, v, "greedy (myopic)")
    d2, c2 = paired(beta, l, "fatigue-aware greedy")
    print(f"  beta={beta:<4}  Q1 {v:<16} - greedy: {d1:+6.2f} ± {c1:4.2f}   "
          f"Q2 {l:<27} - fatigue-aware greedy: {d2:+6.2f} ± {c2:4.2f}")

top = a.betas[-1]
d1, c1 = paired(top, best(top, VARIETY), "greedy (myopic)")
d2, c2 = paired(top, best(top, LOOKAHEAD), "fatigue-aware greedy")
q1, q2 = d1 - c1 > 0, d2 - c2 > 0
print(f"\nQ1 variety pays at beta={top}:            {'YES' if q1 else 'NO'}")
print(f"Q2 headroom beyond best myopic at beta={top}: {'YES' if q2 else 'NOT SHOWN by this heuristic'}")
print("CHECKPOINT", "PASSED" if q1 and q2 else ("PARTIAL: variety pays, but no evidence yet that planning beats fatigue-aware myopic"
                                               if q1 else "FAILED: adjust the fatigue model before training RL"))

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out + f"_{a.source}.csv", "w") as fh:
    fh.write("beta,policy,mean_return,ci95,mean_length\n")
    for r in rows: fh.write(",".join(map(str, r)) + "\n")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in dict.fromkeys(n for _, n, *_ in rows):
        pts = [(b, m, ci) for b, n, m, ci, _ in rows if n == name]
        style = "-" if name.startswith(("greedy", "fatigue", "exit")) else "--"
        ax.errorbar([x[0] for x in pts], [x[1] for x in pts], yerr=[x[2] for x in pts],
                    marker="o", ms=4, capsize=3, ls=style, label=name)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("fatigue strength β (symlog)"); ax.set_ylabel("mean session return")
    ax.set_title(f"Week-2 checkpoint ({a.source} data, test users)"); ax.grid(alpha=.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(a.out + f"_{a.source}.png", dpi=120)
    print("saved", a.out + f"_{a.source}.png")
except ImportError:
    pass
