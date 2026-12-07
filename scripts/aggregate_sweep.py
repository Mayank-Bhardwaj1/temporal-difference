"""
Combine the sweep's JSON results into tables and the headline figure for the final report.

  python scripts/aggregate_sweep.py                       # reads results/sweep and results/ablation

Outputs (in results/):
  sweep_summary.csv     agent x beta: mean session return over seeds, 95% CI over seeds, n seeds
  sweep_gain.csv        agent x beta: paired gain vs the best myopic policy (mean over seeds, 95% CI)
  ablation_summary.csv  exit-risk ablation (kappa = 0): same columns, plus the reference lines
  headline.png          session return vs fatigue strength, every agent with CIs, reference lines dashed
  gain.png              paired gain over the best myopic policy vs fatigue strength

Each run's JSON stores the agent first, then the three reference policies, all evaluated on the same test
users and seeds. Seeds vary only training, so the CI over seeds measures how reliable each agent's training is.
"""
import argparse, csv, glob, json, os
from collections import defaultdict
import numpy as np

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
REFS = {"greedy (myopic)": "greedy", "fatigue-aware greedy": "best myopic", "exit-aware lookahead V=20": "planner"}
LABELS = {"linucb": "LinUCB (γ = 0)", "dqn_gamma0": "DQN (γ = 0)", "dqn_gamma0.9": "DQN (γ = 0.9, 5-step)",
          "model_based": "Model-based planner"}


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    return float(T95.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x)))


def load(root):
    """-> {agent_label: {beta: [run dicts]}}"""
    runs = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(root, "*", "*.json")):
        with open(path) as fh:
            d = json.load(fh)
        label = os.path.basename(os.path.dirname(path))
        names = list(d["test"].keys())
        agent_name = names[0]
        run = {"agent": d["test"][agent_name]["mean"],
               "length": d["test"][agent_name]["mean_length"],
               "refs": {REFS[n]: d["test"][n]["mean"] for n in names[1:] if n in REFS},
               "gain": d["paired_vs_reference"].get("fatigue-aware greedy", [float("nan")])[0],
               "learned": d.get("learned_model")}
        runs[label][float(d["args"]["beta"])].append(run)
    return runs


def summarise(runs):
    rows, refs = [], {}
    for label, by_beta in runs.items():
        for beta in sorted(by_beta):
            rs = by_beta[beta]
            vals, gains = [r["agent"] for r in rs], [r["gain"] for r in rs]
            row = {"agent": label, "beta": beta, "n_seeds": len(rs),
                   "mean_return": float(np.mean(vals)), "ci95": ci95(vals),
                   "mean_length": float(np.mean([r["length"] for r in rs])),
                   "gain_vs_best_myopic": float(np.mean(gains)), "gain_ci95": ci95(gains)}
            learned = [r["learned"] for r in rs if r["learned"]]
            if learned:
                for k in ("b_hat", "b_true", "p0_hat", "kappa_hat", "kappa_true", "V_hat"):
                    row[k] = float(np.mean([l[k] for l in learned]))
            rows.append(row)
            for name, v in rs[0]["refs"].items():        # references are identical across seeds
                refs[(name, beta)] = v
    return rows, refs


def write_csv(path, rows, refs):
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("agent", "beta"), k))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
        for (name, beta), v in sorted(refs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            w.writerow({"agent": f"[reference] {name}", "beta": beta, "mean_return": v})
    print("wrote", path)


def plot(rows, refs, out_return, out_gain):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    betas = sorted({r["beta"] for r in rows})
    xs = {b: i for i, b in enumerate(betas)}
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name, style in [("greedy", ":"), ("best myopic", "--"), ("planner", "-.")]:
        ys = [refs.get((name, b), np.nan) for b in betas]
        ax.plot(range(len(betas)), ys, ls=style, color="gray", lw=1.4, label=f"{name} (reference)")
    for label in [l for l in LABELS if any(r["agent"] == l for r in rows)]:
        rs = sorted([r for r in rows if r["agent"] == label], key=lambda r: r["beta"])
        ax.errorbar([xs[r["beta"]] for r in rs], [r["mean_return"] for r in rs], yerr=[r["ci95"] for r in rs],
                    marker="o", capsize=3, lw=2, label=LABELS[label])
    ax.set_xticks(range(len(betas))); ax.set_xticklabels([f"{b:g}" for b in betas])
    ax.set_xlabel("fatigue strength β"); ax.set_ylabel("mean session return (test users)")
    ax.set_title("Session return vs. fatigue (mean over seeds, 95% CI)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_return, dpi=150); plt.close(fig)
    print("wrote", out_return)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.axhline(0, color="black", lw=0.8)
    ref_gain = [refs.get(("planner", b), np.nan) - refs.get(("best myopic", b), np.nan) for b in betas]
    ax.plot(range(len(betas)), ref_gain, ls="-.", color="gray", lw=1.4, label="planner (reference)")
    for label in [l for l in LABELS if any(r["agent"] == l for r in rows)]:
        rs = sorted([r for r in rows if r["agent"] == label], key=lambda r: r["beta"])
        ax.errorbar([xs[r["beta"]] for r in rs], [r["gain_vs_best_myopic"] for r in rs], yerr=[r["gain_ci95"] for r in rs],
                    marker="o", capsize=3, lw=2, label=LABELS[label])
    ax.set_xticks(range(len(betas))); ax.set_xticklabels([f"{b:g}" for b in betas])
    ax.set_xlabel("fatigue strength β"); ax.set_ylabel("paired gain over best myopic")
    ax.set_title("Where planning starts to pay"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_gain, dpi=150); plt.close(fig)
    print("wrote", out_gain)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", default="results/sweep")
    p.add_argument("--ablation", default="results/ablation")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.isdir(a.sweep):
        rows, refs = summarise(load(a.sweep))
        write_csv(os.path.join(a.out, "sweep_summary.csv"), rows, refs)
        try:
            plot(rows, refs, os.path.join(a.out, "headline.png"), os.path.join(a.out, "gain.png"))
        except ImportError:
            pass
        print(f"\n{'agent':<14} " + " ".join(f"β={b:<5g}" for b in sorted({r['beta'] for r in rows})))
        for label in sorted({r["agent"] for r in rows}):
            rs = {r["beta"]: r for r in rows if r["agent"] == label}
            print(f"{label:<14} " + " ".join(f"{rs[b]['mean_return']:6.1f}" if b in rs else "   -  " for b in sorted({r['beta'] for r in rows})))
    if os.path.isdir(a.ablation):
        rows, refs = summarise(load(a.ablation))
        write_csv(os.path.join(a.out, "ablation_summary.csv"), rows, refs)
