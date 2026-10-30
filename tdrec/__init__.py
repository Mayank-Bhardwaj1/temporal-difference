"""Team Temporal Difference: bandits vs. long-horizon RL on KuaiRec with user fatigue."""
import os

from .config import EnvConfig, ALSConfig
from .env import KuaiRecFatigueEnv

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = {"kuairec": os.path.join(_ROOT, "artifacts", "kuairec.npz"),
             "synthetic": os.path.join(_ROOT, "artifacts", "synthetic.npz")}


def make_env(source="synthetic", split="train", config=None, **config_overrides):
    """
    make_env("synthetic")  -> works out of the box (builds a tiny fake dataset on first call)
    make_env("kuairec")    -> needs `python scripts/build_artifacts.py --source kuairec` first
    Keyword overrides go into EnvConfig, e.g. make_env("kuairec", fatigue_strength=0.4).
    """
    path = ARTIFACTS[source]
    if not os.path.exists(path):
        if source != "synthetic":
            raise FileNotFoundError(f"{path} not found: run  python scripts/build_artifacts.py --source kuairec")
        from .synthetic import make_synthetic_kuairec
        from .data import build_artifacts
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data_dir = make_synthetic_kuairec(os.path.join(_ROOT, "data", "synthetic"))
        build_artifacts(data_dir, path, ALSConfig(factors=16, iterations=10), verbose=False)
    cfg = config or EnvConfig()
    for k, v in config_overrides.items():
        if not hasattr(cfg, k):
            raise TypeError(f"unknown EnvConfig field: {k}")
        setattr(cfg, k, v)
    return KuaiRecFatigueEnv(path, split=split, config=cfg)
