# Notes for AI assistants working on this repo

Read these first, in order: `docs/STATUS.md` (goal, progress, results, conventions), `INTERFACE.md` (env and agent
contract), `README.md` (setup and commands). If you are a chat assistant without file access, ask the user to share them.

Invariants (do not break without the team agreeing):
- No ground-truth leakage: decisions may use the observation and `info["action_mask"]` only, never
  `info["raw_watch_ratio"]` or `info["video_id"]`. Embeddings never see small-matrix pairs.
- All agents get the same observation; the experiment varies gamma and beta only.
- Evaluation: test users, `reset(seed=10_000 + e)`, paired differences with 95% CIs, against greedy,
  fatigue-aware greedy and exit-aware lookahead.
- Keep `pytest tests -q` green; add a test when adding env behaviour.

Environment: conda env `td` (Python 3.11), PyTorch for DQN. Real data at `data/KuaiRec/data/` (the zip unpacks as
`KuaiRec 2.0`; rename it). Never commit `data/`, `artifacts/` or `results/`.
