# Project status: Team Temporal Difference (CS5180, Fall 2026)

*Last updated: 2026-12-07. Update this file whenever a milestone lands. It is the handover document for teammates and for AI assistants.*

## Research question

A contextual bandit is RL with gamma = 0: it maximises the next reward. Real users get bored: repeating a genre lowers
engagement and eventually makes them leave. **How much user fatigue must exist before a long-horizon RL agent (DQN,
gamma near 1) beats a contextual bandit, and by how much?** Environment: KuaiRec (Kuaishou short videos) with a
fatigue + exit model whose strength beta we sweep.

## Plan and status (8-week plan from the proposal)

| Weeks | Work | Owner | Status |
|---|---|---|---|
| 1–2 | Simulator: KuaiRec loader, embeddings, fatigue model, gym env | Mayank | **Done** (Oct 30): tested, on real data, checkpoint passed |
| 3–4 | Bandits: epsilon-greedy, UCB, LinUCB, Thompson | Yuwei | **Done** (`tdrec/agents/bandits.py`, `scripts/train_bandit.py`); Thompson skipped; hyperparameters untuned |
| 5–6 | DQN: train across gamma; check gamma = 0 against LinUCB | Mayank | **Done, with a negative result**: gamma = 0 matches LinUCB; gamma > 0 fails (see "Deep RL history"). Model-based planner added as the fix |
| 7 | Experiments: agent × fatigue sweep, 5 seeds; OPE stretch | Both | **Done** (Dec 7): 150 runs on Explorer incl. exit-risk ablation (see "Final results"); DQN covered at gamma 0 and 0.9 only; OPE dropped for time |
| 8 | Write-up: report, final plots, presentation | Both | **In progress**: final deck built; report and repo cleanup under way |

## Results so far (real KuaiRec, test users)

**Embeddings** (Spearman between predicted score and true watch ratio, mean per test user):

| Method | Spearman |
|---|---|
| Implicit ALS, Hu et al. 2008 with preference = watch ratio > 1 | 0.036 |
| Weighted MF of log watch ratio + video bias (**chosen**, by train-user validation) | 0.638 |
| Popularity reference: other users' *true* watch ratios on the same videos (stronger than deployable) | 0.675 |

Reading: on KuaiRec, *which* videos a user saw was chosen by the platform, so "observed" carries almost no preference
signal (implicit ALS fails). Watch ratio is largely a property of the video (short videos get replayed); personal
taste explains less. To do: add a fair popularity baseline computed from the big matrix only.

**Data facts**: the big and small matrices are disjoint (leakage guard removed 0 rows); 99.6% of small-matrix pairs
observed; 31 genres, very skewed (top 5 hold 54% of videos; genre 23 is empty; genres 0, 3, 13, 21, 22, 24, 27, 29
have 1–8 videos).

**Week-2 checkpoint** (`scripts/sanity_check.py --source kuairec --episodes 1000`, mean session return):

| beta | Greedy | Fatigue-aware greedy (best myopic) | Exit-aware lookahead V=20 | Planning gain (paired) |
|---|---|---|---|---|
| 0 | 36.06 | 36.06 | 36.06 | 0.00 ± 0.06 |
| 0.1 | 28.04 | 31.62 | 33.10 | +1.48 ± 0.82 |
| 0.2 | 24.50 | 30.20 | 32.48 | +2.28 ± 0.83 |
| 0.4 | 19.99 | 27.72 | 31.83 | +4.11 ± 0.88 |
| 0.8 | 15.89 | 27.77 | 31.31 | +3.54 ± 0.81 |
| 1.6 | 12.69 | 26.30 | 30.86 | +4.56 ± 0.88 |

Reading: with no fatigue the three policies tie exactly (expected, and a correctness check). As fatigue grows, a
simple planner beats the best myopic policy by up to about 15–17%, mainly by keeping users ~3 videos longer.
Caveat: the reference policies know the true beta and exit model; learned agents must discover them. The final
result is how much of the gap learned agents (LinUCB, DQN) recover.

**Bandits** (`scripts/train_bandit.py --source kuairec --agent {egreedy,ucb,linucb} --beta 0.4`; 5000 training
episodes on train users, 1000 test episodes, one seed, default hyperparameters, untuned):

| Agent | Session return | Length | vs fatigue-aware greedy (paired) |
|---|---|---|---|
| epsilon-greedy | 5.69 ± 0.13 | 5.4 | −22.03 ± 1.36 |
| UCB1 (c=1) | 5.69 ± 0.13 | 5.4 | −22.03 ± 1.36 |
| LinUCB (alpha=1, lam=1) | 27.40 ± 1.31 | 15.0 | −0.32 ± 0.81 (tie) |
| *(reference)* greedy / fatigue-aware greedy / exit-aware lookahead V=20 | 19.99 / 27.72 / 31.83 | 11.5 / 15.2 / 17.6 | |

Reading: LinUCB reaches the fatigue-aware greedy line (the gamma = 0 ceiling) and sits 4.43 ± 0.91 below the
exit-aware lookahead, which is the room left for a long-horizon agent. The two context-free bandits see no fatigue, so
at evaluation both repeat one genre (genre 7, 100% of actions), users leave early, and they land below plain greedy;
their identical numbers follow from both ranking genres the same way once exploration is off. Tiny-genre share for
LinUCB is 3.1%. To do: tune alpha/lam on train users, beta grid with 5 seeds.

## Final results (150-run sweep, Explorer, Dec 7)

Test users, 1,000 sessions per run, mean over 5 training seeds. Gain = paired difference vs the best myopic
(fatigue-aware greedy) policy, 95% CI across seeds. Reference lines are identical to the Mac runs above.

| beta | LinUCB | DQN gamma 0 | DQN gamma 0.9 | Model-based | Model-based gain | Planner gain (ref.) |
|---|---|---|---|---|---|---|
| 0 | 35.95 | 34.28 | 27.91 | 35.92 | −0.14 ± 0.15 | 0.00 |
| 0.1 | 30.49 | 28.82 | 22.30 | 34.29 | +2.67 ± 0.04 | +1.48 |
| 0.2 | 29.12 | 27.19 | 20.39 | 33.92 | +3.72 ± 0.08 | +2.28 |
| 0.4 | 27.23 | 25.70 | 18.22 | 33.10 | +5.39 ± 0.09 | +4.11 |
| 0.8 | 25.89 | 25.42 | 16.71 | 32.68 | +4.91 ± 0.02 | +3.54 |
| 1.6 | 25.02 | 24.96 | 15.15 | 32.49 | +6.18 ± 0.12 | +4.56 |

Exit-risk ablation (kappa = 0): planner gain +0.11 / +0.13 and model-based gain +0.38 / +0.70 at beta 0.4 / 1.6,
so the planning gain comes almost entirely from fatigue making users leave.

Model-based learned parameters vs truth (agent's fatigue units, b_true = beta / (1 − 0.8)):

| beta | b learned vs true | kappa learned vs true | p0 learned | V learned |
|---|---|---|---|---|
| 0.1 | 1.73 vs 0.50 | 0.10 vs 0.30 | 0.049 | 29.4 |
| 0.4 | 3.23 vs 2.00 | 0.22 vs 0.30 | 0.048 | 27.9 |
| 1.6 | 8.93 vs 8.00 | 0.27 vs 0.30 | 0.047 | 25.6 |

It overestimates fatigue strength and underestimates exit sensitivity, yet beats the planner reference (which
uses the true values with a fixed continuation value of 20). Hypothesis, not yet tested: the inflated penalty and
learned V stand in for fatigue carry-over that a one-step planner ignores; consistent with its small residual
gain with exit risk off. Two of 150 runs hit the 2-hour limit on a slow node and were rerun with a 4-hour limit.

## Deep RL history (all at beta = 0.4 unless noted, test users)

| Run | Return | Predicted vs actual start value | Note |
|---|---|---|---|
| DQN v1 (one output per genre, raw user features) | 10.91 | n/a | Below greedy; 13.5% of actions on tiny genres |
| DQN v2, gamma = 0 (shared network, standardised features) | **26.47** | n/a | ≈ LinUCB; learned fatigue |
| DQN v2, gamma = 0.99 | 14.23 | 1,398 vs 14 | Values diverged (deadly triad) |
| DQN v2, gamma = 0.9 | 20.05 | 27 vs 19 | Too optimistic |
| gamma = 0.99, n = 100 (Monte Carlo) + value clip | 16.85 | 20 vs 16 | Calibrated, policy weak |
| gamma = 0.9, n = 5 + value clip | 18.93 | 14 vs 17 | Calibrated, policy weak |
| same, tiny genres removed (`--min-genre-size 10`) | 18.94 | 14 vs 19 | Tiny genres ruled out |
| beta = 0: gamma = 0.9, n = 5 + clip (shared / dueling) | 28.01 / 28.61 | n/a | Greedy = 36.06: fails even with no planning needed |

Diagnosis: with ~5,000 training episodes the noise in long-horizon value estimates (training loss ~100× the
gamma = 0 agent's) exceeds the differences between genres. Network design (dueling, decomposed) did not help.
Fix for the final: `tdrec/agents/model_based.py` learns the fatigue/exit model (a few parameters) and plans with it.
On synthetic data (600 episodes) it ties the reference planner and beats the best myopic policy by +3.6 ± 1.2;
with exit risk off (kappa = 0) its gain vanishes, as theory predicts. KuaiRec results come from the sweep.

## Final sweep (Explorer cluster)

`python scripts/make_sweep.py` writes 150 runs: {LinUCB, DQN gamma = 0, DQN gamma = 0.9 (5-step + clip),
model-based} × beta in {0, 0.1, 0.2, 0.4, 0.8, 1.6} × 5 seeds, plus the exit-risk ablation (kappa = 0) for
LinUCB, DQN gamma = 0 and model-based at beta in {0.4, 1.6}. Run them as a Slurm array (README, "Final sweep on
Explorer"), then `python scripts/aggregate_sweep.py` writes `results/sweep_summary.csv`, `results/headline.png`
(return vs beta) and `results/gain.png` (gain over best myopic vs beta). Run the whole sweep on one machine so
every number in a table is directly comparable.

## Key design decisions (and why)

1. **No ground-truth leakage.** The env serves the best unseen video in the chosen genre by *predicted* score; true
   watch ratios only produce the reward. Big-matrix rows overlapping the small matrix are removed before training embeddings.
2. **Same state for every agent.** LinUCB uses the full observation (fatigue included), like DQN; only gamma differs.
3. **One knob, beta.** It scales both the reward penalty and the extra exit risk. At beta = 0 a myopic agent is optimal.
4. **Embeddings chosen on train users, never test users.**
5. **Checkpoint compares against the best myopic policy, not plain greedy.** Beating plain greedy is easy; the
   research question is whether planning around exit risk beats myopic optimisation that already sees fatigue.
6. **Episode ends**: `terminated` (user left) and `truncated` (max_steps or nothing left) are both true ends; time is in
   the state, so DQN does not bootstrap past either.
7. **Tiny genres kept, but monitored.** They could let an agent dodge fatigue cheaply. `train_dqn.py` reports the
   share of actions on genres with < 10 videos; if high, rerun with `--min-genre-size 10`.

## Conventions (keep results comparable)

- Evaluate on **test** users, 1000 episodes, `env.reset(seed=10_000 + e)`. Every policy then sees the same users,
  so report **paired** differences with 95% CIs. Train on **train** users with different seeds.
- beta grid: {0, 0.1, 0.2, 0.4, 0.8, 1.6}. Always report against the three reference lines: greedy,
  fatigue-aware greedy, exit-aware lookahead V=20.
- Agents must respect `info["action_mask"]` and must **not** use `raw_watch_ratio` or `video_id` to decide.
- `data/`, `artifacts/`, `results/` are gitignored. Record headline numbers in this file instead.

## Yuwei: start here

1. Setup: `conda create -n td python=3.11 -y && conda activate td && pip install -r requirements.txt`,
   then `python -m pytest tests -q`. Real data: see README ("Switching to real KuaiRec").
2. Read `INTERFACE.md`, `tdrec/agent_api.py`, and `tdrec/agents/dqn.py` (a complete example agent).
3. Build `tdrec/agents/bandits.py`, each class subclassing `Agent`:
   - epsilon-greedy and UCB1 over genres (non-contextual, one estimate per genre shared across users)
   - **LinUCB (disjoint)**: one ridge model per genre, context = the full `obs` plus a bias term
   - optional: linear Thompson sampling
4. Evaluate: copy `scripts/train_dqn.py` to `scripts/train_bandit.py`, swap in the bandit, keep the evaluation
   and reference-line code unchanged. Start on `--source synthetic`, then `kuairec`.
5. Target: LinUCB should approach the **fatigue-aware greedy** line (the ceiling of a gamma = 0 learner).

## Next steps / open items

- [x] DQN across gamma; gamma = 0 vs LinUCB; diagnosis of gamma > 0 (n-step, value cap, dueling, decomposed)
- [x] Exit-risk ablation; tiny-genre robustness run
- [x] Sweep runner + aggregation (headline figure) and the 150-run sweep on Explorer
- [ ] Final report and presentation (in progress)
- [ ] Merge `dqn` into `main` via PR; make the repo visible to graders
- [ ] Future work: real-data fatigue check in KuaiRec logs; DQN at gamma 0.5 / 0.99 across beta; test the
      "biased model compensates for one-step lookahead" hypothesis (e.g. planner reference with the learned V);
      Thompson sampling; off-policy evaluation
