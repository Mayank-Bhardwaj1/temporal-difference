"""All tunable knobs in one place, so experiments are a config change, not a code change."""
from dataclasses import dataclass, asdict


@dataclass
class EnvConfig:
    # --- the experimental knob -------------------------------------------------
    fatigue_strength: float = 0.2   # beta. 0 => no fatigue => a myopic bandit is optimal.

    # --- fatigue dynamics (fixed across the sweep) ------------------------------
    fatigue_decay: float = 0.8      # rho. Per step: f <- rho * f + onehot(action).
                                    # Showing one genre forever drives its f to 1/(1-rho) = 5.
    exit_sensitivity: float = 0.3   # kappa. Max extra exit probability caused by fatigue.
    base_exit_prob: float = 0.05    # p0. Exit chance with zero fatigue (mean session ~20).

    # --- episode / reward --------------------------------------------------------
    max_steps: int = 100            # hard cap on session length (truncation)
    reward_cap: float = 3.0         # watch_ratio is clipped to [0, reward_cap]
    min_genre_size: int = 0         # genres with fewer videos than this are never offered
                                    # (robustness check: is an agent exploiting tiny genres?)

    def to_dict(self):
        return asdict(self)


@dataclass
class ALSConfig:
    mode: str = "auto"              # "implicit", "explicit", or "auto" (fit both, keep the one with
                                    # higher validation Spearman on TRAIN users; test users untouched)
    factors: int = 32
    iterations: int = 15
    seed: int = 0
    # implicit mode (Hu, Koren & Volinsky 2008 with a preference threshold)
    threshold: float = 1.0          # p_ui = 1[watch_ratio > threshold]
    alpha: float = 10.0             # c_ui = 1 + alpha on observed entries
    regularization: float = 0.1
    # explicit mode (weighted MF of log watch ratio)
    explicit_weight: float = 1000.0 # c_ui = 1 + explicit_weight on observed entries
    explicit_reg: float = 10.0
    min_watch_ratio: float = 0.01   # floor before taking the log

    def to_dict(self):
        return asdict(self)
