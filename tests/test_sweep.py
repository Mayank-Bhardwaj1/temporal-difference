"""Tests for the sweep tooling: job generation and aggregation."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_make_sweep_writes_expected_jobs(tmp_path):
    out = tmp_path / "jobs.txt"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_sweep.py"), "--out", str(out)],
                   check=True, cwd=tmp_path, capture_output=True)
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 4 * 6 * 5 + 3 * 2 * 5          # agents x betas x seeds + ablation
    assert all(l.startswith("python scripts/") and "--out results/" in l for l in lines)
    assert sum("--exit-sensitivity 0" in l for l in lines) == 30
    assert len(set(lines)) == len(lines)                # no duplicate runs


def _fake_run(path, beta, seed, agent_mean, refs=(20.0, 27.7, 31.8)):
    d = {"args": {"beta": beta, "seed": seed},
         "test": {"AGENT": {"mean": agent_mean, "ci95": 1.0, "mean_length": 15.0},
                  "greedy (myopic)": {"mean": refs[0], "ci95": 1.0, "mean_length": 11.0},
                  "fatigue-aware greedy": {"mean": refs[1], "ci95": 1.0, "mean_length": 15.0},
                  "exit-aware lookahead V=20": {"mean": refs[2], "ci95": 1.0, "mean_length": 17.0}},
         "paired_vs_reference": {"fatigue-aware greedy": [agent_mean - refs[1], 0.8]}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(d, fh)


def test_aggregate_end_to_end(tmp_path):
    import runpy
    agg = runpy.run_path(os.path.join(ROOT, "scripts", "aggregate_sweep.py"))
    for seed, m in enumerate([28.0, 30.0, 32.0]):
        _fake_run(tmp_path / "sweep" / "model_based" / f"run{seed}.json", 0.4, seed, m)
    rows, refs = agg["summarise"](agg["load"](str(tmp_path / "sweep")))
    (row,) = rows
    assert row["agent"] == "model_based" and row["n_seeds"] == 3
    assert abs(row["mean_return"] - 30.0) < 1e-9 and row["ci95"] > 0
    assert abs(row["gain_vs_best_myopic"] - (30.0 - 27.7)) < 1e-9
    assert refs[("planner", 0.4)] == 31.8
