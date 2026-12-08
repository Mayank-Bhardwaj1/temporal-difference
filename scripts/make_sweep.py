"""
Write the list of runs for the final results, one shell command per line (sweep/jobs.txt).
A Slurm job array (slurm/sweep.sbatch) runs line i as task i, so every run happens in parallel.

  python scripts/make_sweep.py                 # full sweep + exit-risk ablation (~150 runs)
  python scripts/make_sweep.py --quick         # 4 tiny runs to check the cluster setup first
  python scripts/make_sweep.py --source synthetic --quick   # same, on the synthetic data

Every run evaluates on the same test users and seeds, so results combine into paired comparisons.
"""
import argparse, os

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["kuairec", "synthetic"], default="kuairec")
p.add_argument("--quick", action="store_true", help="tiny smoke-test sweep")
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--out", default="sweep/jobs.txt")
a = p.parse_args()

BETAS = [0.0, 0.1, 0.2, 0.4, 0.8, 1.6]
ABLATION_BETAS = [0.4, 1.6]
AGENTS = {   # label -> command template (seed, beta and output dir filled in below)
    "linucb":       "python scripts/train_bandit.py --agent linucb",
    "dqn_gamma0":   "python scripts/train_dqn.py --gamma 0",
    "dqn_gamma0.9": "python scripts/train_dqn.py --gamma 0.9 --n-step 5 --value-clip",
    "model_based":  "python scripts/train_model_based.py",
}
ABLATION_AGENTS = ["linucb", "dqn_gamma0", "model_based"]

jobs = []
if a.quick:
    for label in AGENTS:
        jobs.append(f"{AGENTS[label]} --source {a.source} --beta 0.4 --seed 0 --episodes 200 --eval-episodes 100 "
                    f"--out results/smoke/{label}")
else:
    for label, cmd in AGENTS.items():
        for beta in BETAS:
            for seed in range(a.seeds):
                jobs.append(f"{cmd} --source {a.source} --beta {beta:g} --seed {seed} --out results/sweep/{label}")
    for label in ABLATION_AGENTS:
        for beta in ABLATION_BETAS:
            for seed in range(a.seeds):
                jobs.append(f"{AGENTS[label]} --source {a.source} --beta {beta:g} --seed {seed} --exit-sensitivity 0 "
                            f"--out results/ablation/{label}")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
os.makedirs("logs", exist_ok=True)              # Slurm writes task logs here; it must exist before sbatch
with open(a.out, "w") as fh:
    fh.write("\n".join(jobs) + "\n")
print(f"wrote {len(jobs)} runs to {a.out}")
print(f"submit with:  sbatch --array=1-{len(jobs)}%60 slurm/sweep.sbatch")
