"""Evaluate Backbone-2 (3-Branch Standard U-Net): Dempster vs. Averaging at Epoch 100."""

import argparse, sys
from pathlib import Path
from typing import Dict, List
import numpy as np, torch, yaml
from scipy.ndimage import binary_dilation

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path: sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.multi_eval_metrics import compute_soft_calibration, compute_union_roi_mask
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator, compute_paired_ttest
from mus_net.analysis.tier1_bootstrap import compute_patient_aurc_map, run_patient_bootstrap_and_holm
from mus_net.analysis.tier1_runner import check_fold1_strength, infer_fold
from mus_net.utils.q1_metrics import compute_calibration_and_aurc

ROOT = "/content/drive/MyDrive/AEDL_Research"
B2_MODELS = [
    ("MW-UNet Demp", "mus_net/configs/mw_unet_dempster.yaml",  f"{ROOT}/mw_unet_dempster_v1"),
    ("MW-UNet Avg",  "mus_net/configs/mw_unet_averaging.yaml", f"{ROOT}/mw_unet_averaging_v1"),
]


def main() -> None:
    """Run full 5-fold Epoch-100 evaluation for 3-Branch Standard U-Net (Dempster vs. Averaging)."""
    ap = argparse.ArgumentParser(description="Backbone-2 (3-Branch Standard U-Net) 5-fold benchmark.")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cp = Path(f"{ROOT}/lidc_full_v2/lidc_packed_cache_25d.npz")
    mp = Path(f"{ROOT}/lidc_full_v2/lidc_multi_annotator_cache.npz")
    base_cfg = yaml.safe_load(Path(B2_MODELS[0][1]).read_text(encoding="utf-8"))
    base_cfg["dataset"]["data_directory"] = str(cp.parent)
    fold_idx = get_filtered_fold_val_indices(cp, base_cfg)
    with np.load(cp) as c, np.load(mp) as m:
        n_anns, pids, ann_m = c["num_annotators"], c["patient_ids"], center_crop_64(m["annotator_masks"], 64)

    print("=== Backbone-2 Fold-1 Evidence Strength (Epoch 100 latest) ===")
    for name, cfg_p, d_dir in B2_MODELS:
        cfg = yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8")); cfg["dataset"]["data_directory"] = str(cp.parent)
        check_fold1_strength(name, cfg, Path(d_dir) / "checkpoints/latest_model_fold_1.pth", ann_m, n_anns, fold_idx[1], dev)

    cache: Dict[str, Dict[int, tuple]] = {n: {} for n, _, _ in B2_MODELS}
    for name, cfg_p, d_dir in B2_MODELS:
        cfg = yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8")); cfg["dataset"]["data_directory"] = str(cp.parent)
        for f in args.folds:
            ckpt = Path(d_dir) / f"checkpoints/latest_model_fold_{f}.pth"
            if ckpt.exists(): cache[name][f] = infer_fold(cfg, ckpt, f, dev)

    avail_folds = [f for f in args.folds if all(f in cache[n] for n, _, _ in B2_MODELS)]
    struct = np.ones((7, 7), dtype=bool)
    shared_pred = {}
    for f in avail_folds:
        u = (cache[B2_MODELS[0][0]][f][0] >= 0.5) | (cache[B2_MODELS[1][0]][f][0] >= 0.5)
        shared_pred[f] = np.array([binary_dilation(x, structure=struct) if x.any() else np.ones_like(x, dtype=bool) for x in u])

    sel = SelectivePredictionEvaluator(target_coverages=(1.0, 0.8, 0.1))
    pat_maps: Dict[str, Dict[str, Dict[str, float]]] = {k: {} for k in ("gt_tot", "gt_epi", "sp_tot", "sp_epi")}
    fold_stats: Dict[str, Dict[str, List[float]]] = {n: {"dsc": [], "gt_tot": [], "gt_epi": [], "sp_tot": [], "sp_epi": []} for n, _, _ in B2_MODELS}
    print(f"\n=== Backbone-2 5-Fold Benchmark (n={len(avail_folds)} folds, Epoch 100) ===")
    print("| Method       | ROI        | DSC+/-s     | ECE(a0/yb)  | TotAURC | TotEAUR | EpiAURC | Err@10 | Epi<1e-3 |")
    for name, _, _ in B2_MODELS:
        ece0_l, eces_l = [], []
        for rlabel, rkey in [("GT-ROI", "gt"), ("SharedPred", "sp")]:
            pe, pt, pp, p_e, p_t, p_p, p_ids = [], [], [], [], [], [], []
            for f in avail_folds:
                p, tot, epi, _ = cache[name][f]; idx = fold_idx[f]
                gt0, n_sl = ann_m[idx, 0].astype(np.float32), np.minimum(n_anns[idx], 4)
                y_bar = np.array([ann_m[ci, :n].sum(axis=0) for ci, n in zip(idx, n_sl)], dtype=np.float32) / n_sl[:, None, None]
                if rkey == "gt":
                    inter = ((p >= 0.5) & (gt0 >= 0.5)).sum()
                    fold_stats[name]["dsc"].append(200.0 * inter / ((p >= 0.5).sum() + (gt0 >= 0.5).sum() + 1e-8))
                    ece0_l.append(compute_calibration_and_aurc(p[:, None], gt0[:, None])["ece"])
                    eces_l.append(compute_soft_calibration(p, y_bar)["ece"])
                roi = compute_union_roi_mask(ann_m[idx], n_anns[idx], 3) if rkey == "gt" else shared_pred[f]
                err = ((p >= 0.5) != (y_bar >= 0.5)).astype(np.uint8)
                pe.append(err[roi]); pt.append(tot[roi]); pp.append(epi[roi])
                fold_stats[name][f"{rkey}_tot"].append(sel.evaluate(tot[roi], err[roi])["aurc"])
                fold_stats[name][f"{rkey}_epi"].append(sel.evaluate(epi[roi], err[roi])["aurc"])
                for i, ci in enumerate(idx):
                    p_ids.append(str(pids[ci])); p_e.append(err[i][roi[i]]); p_t.append(tot[i][roi[i]]); p_p.append(epi[i][roi[i]])
            ec, tc, pc = np.concatenate(pe), np.concatenate(pt), np.concatenate(pp)
            rt, rp = sel.evaluate(tc, ec), sel.evaluate(pc, ec)
            col_pct = float(np.mean(pc < 1e-3) * 100.0)
            dsc_s = f"{np.mean(fold_stats[name]['dsc']):5.2f}+/-{np.std(fold_stats[name]['dsc'], ddof=1) if len(avail_folds)>1 else 0:.2f}"
            ece_s = f"{np.mean(ece0_l):.4f}/{np.mean(eces_l):.4f}"
            print(f"| {name:<12} | {rlabel:<10} | {dsc_s} | {ece_s} | {rt['aurc']:.5f} | {rt['e_aurc']:.5f} | {rp['aurc']:.5f} | {rt['err_10']:5.2f}% | {col_pct:6.1f}% |")
            pat_maps[f"{rkey}_tot"][name] = compute_patient_aurc_map(p_ids, p_e, p_t)
            pat_maps[f"{rkey}_epi"][name] = compute_patient_aurc_map(p_ids, p_e, p_p)

    print("\n=== Backbone-2 Paired 5-Fold t-Tests (MW-UNet Avg minus Demp) ===")
    for k in ("dsc", "gt_tot", "gt_epi", "sp_tot", "sp_epi"):
        md, ts, pv = compute_paired_ttest(fold_stats["MW-UNet Avg"][k], fold_stats["MW-UNet Demp"][k])
        print(f"  {k:<8}: mean_diff={md:+.5f} | t={ts:+.3f} | p={pv:.4f}")
    for k, lbl in [("gt_tot", "GT-ROI Total"), ("gt_epi", "GT-ROI Epistemic"), ("sp_tot", "Shared-Pred Total"), ("sp_epi", "Shared-Pred Epistemic")]:
        run_patient_bootstrap_and_holm(pat_maps[k], "MW-UNet Avg", ["MW-UNet Demp"], f"Backbone-2 {lbl}")


if __name__ == "__main__": main()
