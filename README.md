# Team Temporal Difference: when does planning ahead pay off?

Bandits vs. long-horizon RL for recommendation, on KuaiRec with a user-fatigue model.
Mayank Bhardwaj (captain) · Yuwei Zhao · CS5180, Northeastern Seattle

**New here? Read [`docs/STATUS.md`](docs/STATUS.md) first**: goal, progress, results so far, conventions, and what to
build next. The env/agent contract is in [`INTERFACE.md`](INTERFACE.md).

## Results

![Session return vs fatigue](docs/figures/headline.png)

Mean session return on 282 held-out test users (1,000 sessions per run, mean of 5 training seeds, 95% CIs),
from a 150-run sweep on Northeastern's Explorer cluster. Paired gain over the best one-step ("myopic") policy:

| Agent | β = 0 | 0.1 | 0.2 | 0.4 | 0.8 | 1.6 |
|---|---|---|---|---|---|---|
| LinUCB (γ = 0) | −0.11 | −1.13 | −1.08 | −0.49 | −1.88 | −1.28 |
| DQN (γ = 0) | −1.78 | −2.81 | −3.00 | −2.02 | −2.35 | −1.35 |
| DQN (γ = 0.9, 5-step, value cap) | −8.15 | −9.32 | −9.81 | −9.49 | −11.06 | −11.15 |
| **Model-based planner** | −0.14 | **+2.67** | **+3.72** | **+5.39** | **+4.91** | **+6.18** |
| *Planner reference (knows the true model)* | 0.00 | +1.48 | +2.28 | +4.11 | +3.54 | +4.56 |

1. **Bandits reach the one-step ceiling and stop there.**
2. **Planning pays as soon as users tire** (+8% to +24% for the model-based planner), and the gain comes from users
   leaving: with exit risk off (κ = 0) it falls to +0.38 / +0.70 at β = 0.4 / 1.6 (planner reference: +0.11 / +0.13).
3. **Model-free DQN cannot capture the gain with this much data; a small learned model can.** The model-based agent
   assumes the *form* of the fatigue model (it learns the numbers), which is a stronger assumption than DQN makes.

Full tables: [`docs/results/sweep_summary.csv`](docs/results/sweep_summary.csv),
[`docs/results/ablation_summary.csv`](docs/results/ablation_summary.csv). History, diagnosis and caveats:
[`docs/STATUS.md`](docs/STATUS.md). System overview: [`docs/figures/workflow.png`](docs/figures/workflow.png).

## Reproducing every number

| What | Command |
|---|---|
| Simulator file (once) | `python scripts/build_artifacts.py --source kuairec` (needs `data/KuaiRec`, see below) |
| Tests | `python -m pytest tests -q` (46 tests) |
| Reference policies, room to plan | `python scripts/sanity_check.py --source kuairec` |
| One agent run | `train_bandit.py`, `train_dqn.py` or `train_model_based.py` with `--source kuairec --beta B --seed S` |
| The 150-run sweep + ablation | `python scripts/make_sweep.py`, then the Slurm array below |
| Tables and figures | `python scripts/aggregate_sweep.py` |

Every run evaluates on the same test users and seeds, so any two results are paired. The cluster's exact
package versions are in `requirements-cluster.txt`.

## Quick start (no download needed)

```bash
pip install -r requirements.txt
python -m pytest tests -q                         # builds a tiny synthetic dataset on first run
python scripts/sanity_check.py --source synthetic # week-2 checkpoint on synthetic data
```

```python
from tdrec import make_env
env = make_env("synthetic", fatigue_strength=0.2)  # same interface as the real env
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(action)
```

## Switching to real KuaiRec

```bash
mkdir -p data && cd data
curl -L -o KuaiRec.zip https://zenodo.org/records/18164998/files/KuaiRec.zip   # or wget
unzip -q KuaiRec.zip
mv "KuaiRec 2.0" KuaiRec     # the zip unpacks as "KuaiRec 2.0"; the code expects data/KuaiRec/data/
cd ..
python scripts/build_artifacts.py --source kuairec       # ~1 minute on an M-series Mac
python scripts/sanity_check.py --source kuairec --episodes 1000
```

Then use `make_env("kuairec", ...)` everywhere.

## Training DQN

```bash
python scripts/train_dqn.py --source synthetic --episodes 300                 # smoke run, ~seconds
python scripts/train_dqn.py --source kuairec --beta 0.4 --gamma 0.99           # trains on train users
python scripts/train_dqn.py --source kuairec --beta 0.4 --gamma 0              # gamma = 0: neural contextual bandit
```

Each run evaluates greedily on test users against three reference lines on the same episodes (paired 95% CIs):
greedy, fatigue-aware greedy (~ ceiling of a gamma = 0 learner), exit-aware lookahead (a simple planner).
Outputs go to `results/dqn/`: JSON summary, learning-curve PNG, model weights. It also reports how much the agent
relies on tiny genres; if that share is high, rerun with `--min-genre-size 10`. Check `artifacts/kuairec_meta.json` for embedding quality,
videos per genre, and how many leaking rows were removed.

## Final sweep on Explorer (Northeastern HPC)

Each run uses one CPU for 1–90 minutes; the sweep is 150 independent runs, so it runs as a Slurm job array. Two
lessons from doing it: never run experiments on the login node, and avoid installing Python packages on shared
storage (thousands of small files install very slowly there). Instead, build the environment once on a compute
node's local disk, pack it into one archive, and let every job unpack its own copy (~11 s).

```bash
# 1. upload the repo with the already-built artifacts/ (no need to re-download KuaiRec), e.g. as a zip,
#    and unpack it in your project folder on /scratch

# 2. once, on a compute node: build the environment on local disk and pack it
srun --partition=short --cpus-per-task=4 --mem=16G --time=02:00:00 --pty /bin/bash
#   (then, in that compute-node shell)
module load anaconda3/2024.06
export CONDA_PKGS_DIRS=/tmp/conda_pkgs PIP_CACHE_DIR=/tmp/pip_cache
conda create -y -p /tmp/rlenv python=3.11
/tmp/rlenv/bin/python -m pip install -r requirements-cluster.txt   # or: numpy pandas scipy gymnasium matplotlib pytest,
                                                                 # then torch --index-url https://download.pytorch.org/whl/cpu
/tmp/rlenv/bin/python -m pytest tests -q
tar -C /tmp -czf /scratch/$USER/rlproj/rlenv.tar.gz rlenv && exit

# 3. smoke test (4 tiny runs), then the full sweep (slurm/sweep.sbatch unpacks the archive in each job;
#    point ENV_TAR at your archive if it lives elsewhere)
python3 scripts/make_sweep.py --quick --out sweep/smoke.txt
JOBS_FILE=sweep/smoke.txt sbatch --array=1-4 slurm/sweep.sbatch
python3 scripts/make_sweep.py                  # writes sweep/jobs.txt (150 runs)
sbatch --array=1-150%60 slurm/sweep.sbatch
squeue -u $USER                                # PD = waiting, R = running

# 4. aggregate on a compute node, then back the results up off /scratch
srun --partition=short --cpus-per-task=2 --mem=4G --time=00:20:00 bash -c \
  'W=$TMPDIR/agg_$SLURM_JOB_ID && mkdir -p $W && tar -C $W -xzf /scratch/$USER/rlproj/rlenv.tar.gz && $W/rlenv/bin/python scripts/aggregate_sweep.py; rm -rf $W'
```

Runs that hit the 2-hour limit (a slow node) can be rerun on their own: `sbatch --array=62,63 --time=04:00:00 slurm/sweep.sbatch`.

## Layout

```
tdrec/
  config.py      EnvConfig (fatigue, exit, episode) and ALSConfig (embeddings)
  data.py        raw CSVs -> artifacts/<source>.npz (leakage guard, embeddings, genres, user split)
  als.py         weighted ALS solver; "implicit" (Hu et al. 2008, thresholded) and "explicit" modes
  env.py         KuaiRecFatigueEnv (gymnasium)
  agent_api.py   Agent base class + the shared train/eval loop  <- both teammates build on this
  policies.py    fixed reference policies: greedy (myopic), rotate top-k, random
  synthetic.py   fake dataset in exact KuaiRec format
  agents/        learning agents: dqn.py, nstep.py, model_based.py (Mayank), bandits.py (Yuwei)
scripts/         build_artifacts.py, sanity_check.py, train_dqn.py, train_bandit.py, train_model_based.py,
                 make_sweep.py, aggregate_sweep.py
slurm/           sweep.sbatch (Slurm job array for the final sweep)
tests/           46 tests: env, bandits, DQN (skipped without torch), n-step, model-based, sweep tooling
docs/STATUS.md   progress, results, decisions, next steps (the handover document)
docs/results/    final summary tables and the raw aggregate figures
docs/figures/    presentation figures and the workflow diagram
CLAUDE.md        working rules for AI assistants on this repo
```

## Design decisions (keep these, they protect the result)

1. **No ground-truth leakage.** Within a genre the env serves the best *unseen* video by **predicted** score.
   The true watch ratio only supplies the reward. Big-matrix rows that overlap the small matrix are removed
   before training embeddings (tested).
2. **Same state for every agent.** LinUCB, DQN and the model-based planner all get the same observation vector,
   fatigue included. They differ only in how they learn and how far ahead they look.
3. **One knob.** `fatigue_strength` (beta) controls both the reward penalty and the extra exit risk.
   At beta = 0 rewards are the real watch ratios, sessions have a fixed geometric length, and a myopic agent is optimal.
4. **Embeddings chosen on validation, not test.** `build_artifacts` fits both embedding modes and keeps the one
   with the higher Spearman on *train* users; test users are only reported.
5. **Masked actions end the session** (reward 0). Agents must respect `info["action_mask"]`.
6. **Week-2 checkpoint.** If "rotate top-k" never beats "greedy" at high beta, RL has nothing to learn. Fix the env first.

See `INTERFACE.md` for the exact observation layout, reward, and agent contract.

## Team and contributions

- **Mayank Bhardwaj** (captain): simulator, leakage guard and evaluation protocol; DQN, its diagnosis and the
  model-based planner; sweep tooling and the cluster runs; shared codebase, tests and review workflow.
- **Yuwei Zhao**: bandit agents (ε-greedy, UCB1, LinUCB) and their evaluation script and tests.

## Use of AI assistance

AI coding assistants were used during development, under the working rules in [`CLAUDE.md`](CLAUDE.md).
All experiments were run, checked and interpreted by the team; every reported number comes from the committed
scripts and result files.
