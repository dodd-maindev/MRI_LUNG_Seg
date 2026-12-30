"""Formatting, method registry, and reporting helpers for Epoch-100 & Selective Prediction."""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator, compute_paired_ttest

METHOD_REGISTRY: List[Tuple[str, str, str]] = [
    ("MUS-Net-5st", "/content/mus_net/configs/default.yaml", "/content/drive/MyDrive/mus_net_5stage_v1"),
    ("AMU-Net v5", "/content/mus_net/configs/amu_net.yaml", "/content/drive/MyDrive/amu_net_experiments_v5"),
    ("EDL B0", "/content/mus_net/configs/edl_mus_net.yaml", "/content/drive/MyDrive/edl_mus_net_experiments_v1"),
    ("EDL B2", "/content/mus_net/configs/edl_soft_label.yaml", "/content/drive/MyDrive/edl_b2_soft_v1"),
    ("AEDL B2-Avg", "/content/mus_net/configs/edl_averaging_soft.yaml", "/content/drive/MyDrive/edl_b2_avg_v1"),
    ("Hard-Otsu", "/content/mus_net/configs/edl_averaging_hard_otsu.yaml", "/content/drive/MyDrive/edl_b2_avg_hard_otsu_v1"),
]


def print_benchmark_row(name: str, rows: List[Dict[str, float]]) -> List[float]:
    """Print one formatted row of Table A and return per-fold DSC list."""
    dsc_list = [r["dsc"] for r in rows]
    s_dsc = float(np.std(dsc_list, ddof=1)) if len(dsc_list) > 1 else 0.0
    avg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    print(
        f"| {name:11s} | {len(rows)} | {avg['dsc']:5.2f}+/-{s_dsc:4.2f} | {avg['iou']:5.2f} | {avg['nsd']:5.2f} | "
        f"{avg['hd95']:4.2f} | {avg['macro']:5.2f} | {avg['loo']:5.2f} | {avg['brier']:.4f} | "
        f"{avg['ece_ann0']:.4f} | {avg['ece_soft']:.4f} | {avg['clm']:.4f} |"
    )
    return dsc_list


def collect_selective_rows(
    sel_eval: SelectivePredictionEvaluator, name: str, n_folds: int, pool: Dict[str, List[np.ndarray]],
    sel_rows: List[Tuple[str, str, int, Dict[str, float]]], curve_dump: Dict[str, np.ndarray],
) -> None:
    """Aggregate selective prediction metrics and sample Risk-Coverage curves for one model."""
    err_all = np.concatenate(pool["err"])
    for u_key in ["epistemic", "conflict", "total"]:
        if pool[u_key]:
            u_all = np.concatenate(pool[u_key])
            sel_rows.append((name, u_key, n_folds, sel_eval.evaluate(u_all, err_all)))
            c_x, c_y = sel_eval.sample_curve(u_all, err_all)
            curve_dump[f"{name}_{u_key}_cov"], curve_dump[f"{name}_{u_key}_risk"] = c_x, c_y


def print_selective_and_tests(
    sel_rows: List[Tuple[str, str, int, Dict[str, float]]],
    dsc_by_method: Dict[str, List[float]],
    curve_dump: Dict[str, np.ndarray],
    save_path: str,
) -> None:
    """Print Table B (Selective Prediction), paired t-tests, and save curve archive."""
    print("\n=== [TABLE B] Selective Prediction (Lesion ROI, Risk-Coverage / AURC) ===")
    print("| Method | Score | n | AURC | E-AURC | Err@100% | Err@90% | Err@80% | Err@70% | RelRed@80% |")
    for name, u_key, nf, r in sel_rows:
        print(
            f"| {name:11s} | {u_key:9s} | {nf} | {r['aurc']:.5f} | {r['e_aurc']:.5f} | {r['err_100']:8.2f} | "
            f"{r['err_90']:7.2f} | {r['err_80']:7.2f} | {r['err_70']:7.2f} | {r['rel_red_80']:9.1f}% |"
        )
    if "AEDL B2-Avg" in dsc_by_method:
        print("\n=== Paired 5-fold t-test (DSC, AEDL B2-Avg vs. baselines) ===")
        for other in ["AMU-Net v5", "EDL B0", "EDL B2", "MUS-Net-5st"]:
            if other in dsc_by_method and len(dsc_by_method[other]) == len(dsc_by_method["AEDL B2-Avg"]):
                diff, t_v, p_v = compute_paired_ttest(dsc_by_method["AEDL B2-Avg"], dsc_by_method[other])
                print(f"AEDL vs {other:11s}: diff={diff:+.2f}%, t={t_v:.3f}, p={p_v:.4f}")
    if curve_dump and Path(save_path).parent.exists():
        np.savez_compressed(save_path, **curve_dump)
        print(f"Saved Risk-Coverage curves to {save_path}")
