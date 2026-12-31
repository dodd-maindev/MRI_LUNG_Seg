"""Selective prediction (Risk-Coverage, AURC, E-AURC) and paired statistics helpers."""

from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import ttest_rel


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Scale probabilities via monotonic logit temperature T (preserves 0.5 mask & entropy order)."""
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    scaled = logits / max(float(temperature), 1e-3)
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0)))


def fit_temperature_scalar(probs: np.ndarray, soft_targets: np.ndarray) -> float:
    """Fit post-hoc temperature T minimizing soft-target BCE on out-of-fold calibration pixels."""
    p_clip = np.clip(probs.ravel(), 1e-6, 1.0 - 1e-6)
    y = soft_targets.ravel().astype(np.float64)
    logits = np.log(p_clip / (1.0 - p_clip))

    def nll(temp: float) -> float:
        q = 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -30.0, 30.0)))
        q = np.clip(q, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    res = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


class SelectivePredictionEvaluator:
    """Computes Risk-Coverage curves, AURC, E-AURC, and error reduction at target coverages."""

    def __init__(self, target_coverages: Tuple[float, ...] = (1.0, 0.9, 0.8, 0.7)) -> None:
        """Initialize evaluator with coverage levels for selective risk reporting."""
        self.target_coverages = target_coverages

    def evaluate(self, uncertainty: np.ndarray, errors: np.ndarray) -> Dict[str, float]:
        """Compute AURC, Excess-AURC, and selective error rates sorted by ascending uncertainty."""
        score = np.asarray(uncertainty, dtype=np.float64).ravel()
        err = np.asarray(errors, dtype=np.float64).ravel()
        n = err.size
        if n == 0:
            return {"aurc": float("nan"), "e_aurc": float("nan"), "err_100": float("nan")}

        order = np.argsort(score, kind="mergesort")
        sorted_err = err[order]
        cum_err = np.cumsum(sorted_err)
        counts = np.arange(1, n + 1, dtype=np.float64)
        risks = cum_err / counts
        aurc = float(np.mean(risks))

        # Random tie-breaking AURC (average over 5 seeds) & zero-entropy saturation rate
        rng = np.random.default_rng(42)
        rand_aurcs = []
        for _ in range(5):
            perm = rng.permutation(n)
            p_ord = perm[np.argsort(score[perm], kind="mergesort")]
            rand_aurcs.append(float(np.mean(np.cumsum(err[p_ord]) / counts)))
        sat_pct = float(np.mean(score <= 1e-6)) * 100.0

        # Oracle risk-coverage curve: all correct predictions first, then errors
        oracle_err = np.sort(err)
        oracle_aurc = float(np.mean(np.cumsum(oracle_err) / counts))
        e_aurc = max(0.0, aurc - oracle_aurc)

        result: Dict[str, float] = {
            "aurc": aurc, "aurc_rand": float(np.mean(rand_aurcs)),
            "e_aurc": e_aurc, "sat_pct": sat_pct,
        }
        base_err = float(risks[-1])
        for cov in self.target_coverages:
            idx = max(0, min(n - 1, int(round(cov * n)) - 1))
            key = f"err_{int(round(cov * 100))}"
            result[key] = float(risks[idx]) * 100.0
        result["rel_red_80"] = (1.0 - (result["err_80"] / max(base_err * 100.0, 1e-8))) * 100.0
        return result

    def sample_curve(self, uncertainty: np.ndarray, errors: np.ndarray, num_points: int = 21) -> Tuple[np.ndarray, np.ndarray]:
        """Sample (coverage, risk_percent) points uniformly from 10% to 100% coverage for plotting."""
        order = np.argsort(np.asarray(uncertainty, dtype=np.float64).ravel(), kind="mergesort")
        sorted_err = np.asarray(errors, dtype=np.float64).ravel()[order]
        n = sorted_err.size
        cum_err = np.cumsum(sorted_err)
        covs = np.linspace(0.10, 1.00, num_points)
        risks = []
        for cov in covs:
            idx = max(0, min(n - 1, int(round(cov * n)) - 1))
            risks.append(100.0 * float(cum_err[idx]) / float(idx + 1))
        return covs, np.asarray(risks, dtype=np.float64)


def compute_paired_ttest(scores_a: List[float], scores_b: List[float]) -> Tuple[float, float, float]:
    """Return (mean_diff, t_statistic, p_value) for paired 5-fold comparison."""
    a, b = np.asarray(scores_a, dtype=np.float64), np.asarray(scores_b, dtype=np.float64)
    if a.size != b.size or a.size < 2:
        return float("nan"), float("nan"), float("nan")
    t_stat, p_val = ttest_rel(a, b)
    return float(np.mean(a - b)), float(t_stat), float(p_val)
