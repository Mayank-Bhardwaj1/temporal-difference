# Team Temporal Difference: when does planning ahead pay off?

Bandits vs. long-horizon RL for recommendation, on KuaiRec with a user-fatigue model.
Mayank Bhardwaj (captain) · Yuwei Zhao · CS5180, Northeastern Seattle

**New here? Read [`docs/STATUS.md`](docs/STATUS.md) first**: goal, progress, results so far, conventions, and what to
build next. The env/agent contract is in [`INTERFACE.md`](INTERFACE.md).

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
  agents/        learning agents: dqn.py (Mayank), bandits.py (Yuwei)
scripts/         build_artifacts.py, sanity_check.py, train_dqn.py
tests/           test_env.py, test_dqn.py (skipped if torch is missing)
docs/STATUS.md   progress, results, decisions, next steps (the handover document)
CLAUDE.md        working rules for AI assistants on this repo
```

## Design decisions (keep these, they protect the result)

1. **No ground-truth leakage.** Within a genre the env serves the best *unseen* video by **predicted** score.
   The true watch ratio only supplies the reward. Big-matrix rows that overlap the small matrix are removed
   before training embeddings (tested).
2. **Same state for every agent.** LinUCB gets the full observation vector, fatigue included, just like DQN.
   The only difference between agents is the discount factor gamma.
3. **One knob.** `fatigue_strength` (beta) controls both the reward penalty and the extra exit risk.
   At beta = 0 rewards are the real watch ratios, sessions have a fixed geometric length, and a myopic agent is optimal.
4. **Embeddings chosen on validation, not test.** `build_artifacts` fits both embedding modes and keeps the one
   with the higher Spearman on *train* users; test users are only reported.
5. **Masked actions end the session** (reward 0). Agents must respect `info["action_mask"]`.
6. **Week-2 checkpoint.** If "rotate top-k" never beats "greedy" at high beta, RL has nothing to learn. Fix the env first.

See `INTERFACE.md` for the exact observation layout, reward, and agent contract.
