"""
Week-2 checkpoint: before training any RL, check that the environment rewards variety when
fatigue is strong. Expected pattern:
  * fatigue_strength = 0   -> greedy (myopic) >= rotate   (no fatigue: chasing the best genre is right)
  * high fatigue_strength  -> rotate > greedy             (variety pays off)
If rotate never beats greedy, a long-horizon agent has nothing to learn: fix the env first.

  python scripts/sanity_check.py --source synthetic
  python scripts/sanity_check.py --source kuairec --episodes 1000
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tdrec import make_env
from tdrec.policies import RandomPolicy, GreedyPredicted, RotateTopK, run_episodes

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["kuairec", "synthetic"], default="synthetic")
p.add_argument("--episodes", type=int, default=500)
p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.4, 0.8])
p.add_argument("--out", default="results/sanity_check")
a = p.parse_args()

rows = []
for beta in a.betas:
    env = make_env(a.source, split="test", fatigue_strength=beta)
    for pol in [GreedyPredicted(env), RotateTopK(env, k=3), RotateTopK(env, k=5), RandomPolicy(env)]:
        R, L = run_episodes(env, pol, a.episodes, seed=10_000)
        ci = 1.96 * R.std(ddof=1) / np.sqrt(len(R))
        rows.append((beta, pol.name, R.mean(), ci, L.mean()))

print(f"\n{'beta':>6} | {'policy':<16} | {'session return':>16} | {'mean length':>11}")
for beta, name, m, ci, l in rows:
    print(f"{beta:>6} | {name:<16} | {m:>8.2f} ± {ci:<5.2f} | {l:>11.1f}")

verdict = []
for beta in a.betas:
    g = next(m for b, n, m, *_ in rows if b == beta and n.startswith("greedy"))
    best_rot = max(m for b, n, m, *_ in rows if b == beta and n.startswith("rotate"))
    verdict.append((beta, best_rot - g))
print("\nrotate minus greedy (best k):  " + "   ".join(f"beta={b}: {d:+.2f}" for b, d in verdict))
ok = verdict[0][1] <= 0 and verdict[-1][1] > 0
print("CHECKPOINT", "PASSED: crossover exists" if ok else "FAILED: no crossover, adjust the fatigue model before training RL")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out + f"_{a.source}.csv", "w") as fh:
    fh.write("beta,policy,mean_return,ci95,mean_length\n")
    for r in rows: fh.write(",".join(map(str, r)) + "\n")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in dict.fromkeys(n for _, n, *_ in rows):
        pts = [(b, m, ci) for b, n, m, ci, _ in rows if n == name]
        ax.errorbar([x[0] for x in pts], [x[1] for x in pts], yerr=[x[2] for x in pts], marker="o", capsize=3, label=name)
    ax.set_xlabel("fatigue strength (beta)"); ax.set_ylabel("mean session return")
    ax.set_title(f"Week-2 checkpoint ({a.source} data, test users)"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(a.out + f"_{a.source}.png", dpi=120)
    print("saved", a.out + f"_{a.source}.png")
except ImportError:
    pass
