# Team Temporal Difference: when does planning ahead pay off?

Bandits vs. long-horizon RL for recommendation, on KuaiRec with a user-fatigue model.
Mayank Bhardwaj (captain) · Yuwei Zhao · RL course, Northeastern Seattle

## Quick start (no download needed)

```bash
pip install -r requirements.txt
python -m pytest tests -q                         # 9 tests, builds a tiny synthetic dataset on first run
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
unzip KuaiRec.zip            # creates data/KuaiRec/data/{big_matrix,small_matrix,item_categories}.csv
cd ..
python scripts/build_artifacts.py --source kuairec       # several minutes; prints progress
python scripts/sanity_check.py --source kuairec --episodes 1000
```

Then use `make_env("kuairec", ...)` everywhere. Check `artifacts/kuairec_meta.json` for embedding quality,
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
  agents/        learning agents go here (bandits.py, dqn.py)
scripts/         build_artifacts.py, sanity_check.py
tests/           test_env.py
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
