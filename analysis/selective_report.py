"""Formatting, method registry, and reporting helpers for Epoch-100 & Selective Prediction."""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from mus_net.analysis.multi_eval_metrics import compute_soft_calibration
from mus_net.analysis.selective_metrics import (
    SelectivePredictionEvaluator, apply_temperature_scaling, compute_paired_ttest, fit_temperature_scalar,
)
from mus_net.utils.q1_metrics import compute_calibration_and_aurc

METHOD_REGISTRY: List[Tuple[str, str, str]] = [
    ("Attn U-Net", "/content/mus_net/configs/attention_unet.yaml", "/content/drive/MyDrive/attention_unet_soft_v1"),
    ("MC-Drop UNet", "/content/mus_net/configs/mc_dropout_unet.yaml", "/content/drive/MyDrive/mc_dropout_unet_soft_v1"),
    ("Non-EDL Soft", "/content/mus_net/configs/amu_net_soft.yaml", "/content/drive/MyDrive/non_edl_soft_v1"),
    ("AMU-Net v5", "/content/mus_net/configs/amu_net.yaml", "/content/drive/MyDrive/amu_net_experiments_v5"),
    ("EDL B0", "/content/mus_net/configs/edl_mus_net.yaml", "/content/drive/MyDrive/edl_mus_net_experiments_v1"),
    ("EDL B2", "/content/mus_net/configs/edl_soft_label.yaml", "/content/drive/MyDrive/edl_b2_soft_v1"),
    ("AEDL M=50", "/content/mus_net/configs/edl_averaging_soft_m50.yaml", "/content/drive/MyDrive/edl_b2_avg_m50_v1"),
    ("AEDL B2-Avg", "/content/mus_net/configs/edl_averaging_soft.yaml", "/content/drive/MyDrive/edl_b2_avg_v1"),
    ("Hard-Otsu", "/content/mus_net/configs/edl_averaging_hard_otsu.yaml", "/content/drive/MyDrive/edl_b2_avg_hard_otsu_v1"),
]


def print_benchmark_row(name: str, rows: List[Dict[str, float]], pool: Dict[str, List[np.ndarray]]) -> List[float]:
    """Print Table A row including out-of-fold Temperature-Scaled ECE and return per-fold DSC."""
    dsc_list = [r["dsc"] for r in rows]
    s_dsc = float(np.std(dsc_list, ddof=1)) if len(dsc_list) > 1 else 0.0
    avg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    t_ece0, t_eces, temps = [], [], []
    if len(rows) >= 2 and pool.get("p_full"):
        for i in range(len(rows)):
            p_tr = np.concatenate([pool["p_full"][j].ravel()[::4] for j in range(len(rows)) if j != i])
            y_tr = np.concatenate([pool["ybar_full"][j].ravel()[::4] for j in range(len(rows)) if j != i])
            temp = fit_temperature_scalar(p_tr, y_tr); temps.append(temp)
            p_cal = apply_temperature_scaling(pool["p_full"][i], temp)
            t_ece0.append(compute_calibration_and_aurc(p_cal[:, None], pool["gt0_full"][i][:, None])["ece"])
            t_eces.append(compute_soft_calibration(p_cal, pool["ybar_full"][i])["ece"])
    cal_str = f"T={np.mean(temps):.2f} ({np.mean(t_ece0):.4f}/{np.mean(t_eces):.4f})" if temps else "n/a"
    print(
        f"| {name:11s} | {len(rows)} | {avg['dsc']:5.2f}+/-{s_dsc:4.2f} | {avg['iou']:5.2f} | {avg['nsd']:5.2f} | "
        f"{avg['hd95']:4.2f} | {avg['macro']:5.2f} | {avg['loo']:5.2f} | {avg['brier']:.4f} | "
        f"{avg['ece_ann0']:.4f}/{avg['ece_soft']:.4f} | {cal_str} | {avg['clm']:.4f} | {avg['tot_dis']:.4f} |"
    )
    return dsc_list


def collect_selective_rows(
    sel_eval: SelectivePredictionEvaluator, name: str, n_folds: int, pool: Dict[str, List[np.ndarray]],
    sel_rows: List[Tuple[str, str, int, Dict[str, float]]], curve_dump: Dict[str, np.ndarray],
    aurc_folds: Dict[Tuple[str, str], List[float]], eaurc_folds: Dict[Tuple[str, str], List[float]],
) -> None:
    """Aggregate pooled & per-fold AURC/E-AURC and sample Risk-Coverage curves for one model."""
    err_all = np.concatenate(pool["err"])
    for u_key in ["epistemic", "conflict", "total"]:
        if pool[u_key]:
            u_all = np.concatenate(pool[u_key])
            sel_rows.append((name, u_key, n_folds, sel_eval.evaluate(u_all, err_all)))
            f_res = [sel_eval.evaluate(u_f, e_f) for u_f, e_f in zip(pool[u_key], pool["err"])]
            aurc_folds[(name, u_key)] = [x["aurc"] for x in f_res]
            eaurc_folds[(name, u_key)] = [x["e_aurc"] for x in f_res]
            c_x, c_y = sel_eval.sample_curve(u_all, err_all)
            curve_dump[f"{name}_{u_key}_cov"], curve_dump[f"{name}_{u_key}_risk"] = c_x, c_y


def print_selective_and_tests(
    sel_rows: List[Tuple[str, str, int, Dict[str, float]]], dsc_by_method: Dict[str, List[float]],
    aurc_folds: Dict[Tuple[str, str], List[float]], eaurc_folds: Dict[Tuple[str, str], List[float]],
    curve_dump: Dict[str, np.ndarray], save_path: str,
) -> None:
    """Print Table B, paired 5-fold t-tests (DSC, AURC, E-AURC), and PGFPlots curve coords."""
    print("\n=== [TABLE B] Selective Prediction (Lesion ROI, Risk-Coverage / AURC) ===")
    print("| Method | Score | n | AURC (pool) | AURC (rand-tie) | Sat<=1e-6 | AURC (fold+/-s) | E-AURC (fold+/-s) | Err@100% | Err@80% | RelRed@80% |")
    for name, u_key, nf, r in sel_rows:
        af, ef = aurc_folds.get((name, u_key), []), eaurc_folds.get((name, u_key), [])
        am, as_ = (float(np.mean(af)), float(np.std(af, ddof=1))) if len(af) > 1 else (r["aurc"], 0.0)
        em, es_ = (float(np.mean(ef)), float(np.std(ef, ddof=1))) if len(ef) > 1 else (r["e_aurc"], 0.0)
        print(f"| {name:11s} | {u_key:9s} | {nf} | {r['aurc']:.5f} | {r['aurc_rand']:15.5f} | {r['sat_pct']:8.1f}% | {am:.5f}+/-{as_:.5f} | {em:.5f}+/-{es_:.5f} | {r['err_100']:8.2f} | {r['err_80']:7.2f} | {r['rel_red_80']:9.1f}% |")
    for tgt in [t for t in ["AEDL M=50", "AEDL B2-Avg"] if t in dsc_by_method]:
        print(f"\n=== Paired 5-fold t-test (DSC, Per-Fold AURC & E-AURC, {tgt} vs. baselines) ===")
        for other in ["Attn U-Net", "MC-Drop UNet", "Non-EDL Soft", "AMU-Net v5", "EDL B0", "EDL B2"]:
            if other in dsc_by_method and len(dsc_by_method[other]) == len(dsc_by_method[tgt]):
                d_s, t_s, p_s = compute_paired_ttest(dsc_by_method[tgt], dsc_by_method[other])
                print(f"DSC         | {tgt:11s} vs {other:10s}: diff={d_s:+.2f}%, t={t_s:.3f}, p={p_s:.4f}")
            for u_key in ["total", "epistemic"]:
                ka, kb = (tgt, u_key), (other, u_key)
                if ka in aurc_folds and kb in aurc_folds and len(aurc_folds[ka]) == len(aurc_folds[kb]):
                    da, ta, pa = compute_paired_ttest(aurc_folds[ka], aurc_folds[kb])
                    de, te, pe = compute_paired_ttest(eaurc_folds[ka], eaurc_folds[kb])
                    print(f"AURC-{u_key[:4]}   | {tgt:11s} vs {other:10s}: diff={da:+.5f}, t={ta:.3f}, p={pa:.4f}")
                    print(f"EAURC-{u_key[:4]}  | {tgt:11s} vs {other:10s}: diff={de:+.5f}, t={te:.3f}, p={pe:.4f}")
    if curve_dump and Path(save_path).parent.exists():
        np.savez_compressed(save_path, **curve_dump)
        print("\n=== Risk-Coverage PGFPlots coords (Total Entropy, cov=10%..100%) ===")
        for m_name in ["Attn U-Net", "MC-Drop UNet", "Non-EDL Soft", "AMU-Net v5", "EDL B0", "EDL B2", "AEDL M=50", "AEDL B2-Avg"]:
            if f"{m_name}_total_cov" in curve_dump:
                pts = " ".join(f"({c*100:.0f},{r:.2f})" for c, r in zip(curve_dump[f"{m_name}_total_cov"][::2], curve_dump[f"{m_name}_total_risk"][::2]))
                print(f"{m_name:11s}: {pts}")
