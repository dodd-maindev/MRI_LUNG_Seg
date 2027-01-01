"""Predicted-ROI construction and patient-level paired bootstrap with Holm-Bonferroni."""

from typing import Dict, List, Tuple
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.stats import wilcoxon
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator


def compute_predicted_roi_mask(probs: np.ndarray, dilate_px: int = 3) -> np.ndarray:
    """Build per-slice ROI by dilating predicted binary masks without touching ground truth."""
    n_slices, h, w = probs.shape
    roi = np.zeros((n_slices, h, w), dtype=bool)
    yy, xx = np.ogrid[:h, :w]
    fallback = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= 8 ** 2
    struct = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), dtype=bool)
    for i in range(n_slices):
        pred = probs[i] >= 0.5
        roi[i] = binary_dilation(pred, structure=struct) if pred.any() else fallback
    return roi


def compute_patient_aurc_map(
    patient_ids: List[str], errors: List[np.ndarray], scores: List[np.ndarray],
) -> Dict[str, float]:
    """Compute per-patient selective prediction AURC across all slices of each patient."""
    sel = SelectivePredictionEvaluator()
    grouped_e: Dict[str, List[np.ndarray]] = {}
    grouped_s: Dict[str, List[np.ndarray]] = {}
    for pid, err, sc in zip(patient_ids, errors, scores):
        if err.size == 0:
            continue
        grouped_e.setdefault(pid, []).append(err)
        grouped_s.setdefault(pid, []).append(sc)
    out: Dict[str, float] = {}
    for pid in grouped_e:
        e_cat = np.concatenate(grouped_e[pid])
        s_cat = np.concatenate(grouped_s[pid])
        out[pid] = float(sel.compute_aurc(e_cat, s_cat)["aurc"])
    return out


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def run_patient_bootstrap_and_holm(
    patient_maps: Dict[str, Dict[str, float]],
    target: str,
    baselines: List[str],
    metric_label: str,
    n_boot: int = 10000,
    seed: int = 42,
) -> None:
    """Print paired patient-level bootstrap 95% CI, Wilcoxon p, and Holm-adjusted p."""
    if target not in patient_maps:
        return
    rng = np.random.default_rng(seed)
    valid = [b for b in baselines if b in patient_maps]
    if not valid:
        return
    results: List[Tuple[str, int, float, float, float, float, float]] = []
    for base in valid:
        common = sorted(set(patient_maps[target].keys()) & set(patient_maps[base].keys()))
        t_arr = np.array([patient_maps[target][p] for p in common], dtype=np.float64)
        b_arr = np.array([patient_maps[base][p] for p in common], dtype=np.float64)
        diff = t_arr - b_arr
        n = len(diff)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = diff[idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
        p_boot = float(2.0 * min(np.mean(boot_means >= 0.0), np.mean(boot_means <= 0.0)))
        p_boot = max(p_boot, 1.0 / n_boot)
        nz = diff[diff != 0.0]
        p_wilc = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        results.append((base, n, float(diff.mean()), ci_lo, ci_hi, p_boot, p_wilc))
    holm_boot = holm_bonferroni([r[5] for r in results])
    holm_wilc = holm_bonferroni([r[6] for r in results])
    print(f"\n=== Patient-Level Paired Tests ({metric_label}: {target} minus Baseline, {n_boot} boot) ===")
    print("| Baseline | n_pat | Mean Diff | 95% Boot CI | p_boot | Holm(boot) | p_wilcox | Holm(wilc) |")
    for (base, n, md, lo, hi, pb, pw), hb, hw in zip(results, holm_boot, holm_wilc):
        print(f"| {base:<14} | {n:5d} | {md:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {pb:.4g} | {hb:.4g} | {pw:.4g} | {hw:.4g} |")
