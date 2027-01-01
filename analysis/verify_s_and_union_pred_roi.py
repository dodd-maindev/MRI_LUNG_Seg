"""Verify Fold-1 S_branch/S_final across regions & checkpoints, plus Shared-Union Predicted ROI."""

import argparse, sys
from pathlib import Path
from typing import Dict, List
import numpy as np, torch, yaml
from scipy.ndimage import binary_dilation

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path: sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator
from mus_net.analysis.tier1_bootstrap import compute_patient_aurc_map, run_patient_bootstrap_and_holm
from mus_net.analysis.tier1_runner import CORE_MODELS, check_fold1_strength, infer_fold


def run_shared_union_pred_roi(
    cache_path: Path, multi_path: Path, folds: List[int], dev: torch.device,
) -> None:
    """Evaluate all 5 core models on the EXACT SAME Shared-Union Predicted ROI (3px dilated)."""
    base_cfg = yaml.safe_load(Path(CORE_MODELS[-1][1]).read_text(encoding="utf-8"))
    base_cfg["dataset"]["data_directory"] = str(cache_path.parent)
    fold_idx = get_filtered_fold_val_indices(cache_path, base_cfg)
    with np.load(cache_path) as c, np.load(multi_path) as m:
        n_anns, pids, ann_m = c["num_annotators"], c["patient_ids"], center_crop_64(m["annotator_masks"], int(base_cfg["dataset"]["patch_size"]))

    torch.manual_seed(42); np.random.seed(42)
    cache: Dict[str, Dict[int, tuple]] = {n: {} for n, _, _ in CORE_MODELS}
    for name, cfg_p, d_dir in CORE_MODELS:
        cfg = yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8")); cfg["dataset"]["data_directory"] = str(cache_path.parent)
        for f in folds:
            ckpt = Path(d_dir) / "checkpoints" / f"latest_model_fold_{f}.pth"
            if ckpt.exists(): cache[name][f] = infer_fold(cfg, ckpt, f, dev)

    struct = np.ones((7, 7), dtype=bool)
    shared_rois: Dict[int, np.ndarray] = {}
    for f in folds:
        union_pred = np.zeros_like(cache[CORE_MODELS[0][0]][f][0], dtype=bool)
        for name, _, _ in CORE_MODELS: union_pred |= (cache[name][f][0] >= 0.5)
        shared_rois[f] = np.array([binary_dilation(u, structure=struct) if u.any() else np.ones_like(u, dtype=bool) for u in union_pred])

    sel, pat_tot, pat_epi = SelectivePredictionEvaluator(target_coverages=(1.0, 0.8, 0.1)), {}, {}
    print("\n=== Shared-Union Predicted ROI (EXACT SAME PIXELS across all 5 models, 3px dilate) ===")
    print("| Method       | TotAURC | TotEAUR | EpiAURC | Err@10 |")
    for name, _, _ in CORE_MODELS:
        pe, pt, pp, p_e_l, p_t_l, p_p_l, p_ids = [], [], [], [], [], [], []
        for f in folds:
            p, tot, epi, _ = cache[name][f]; idx = fold_idx[f]; roi = shared_rois[f]
            n_sl = np.minimum(n_anns[idx], 4)
            y_bar = np.array([ann_m[ci, :n].sum(axis=0) for ci, n in zip(idx, n_sl)], dtype=np.float32) / n_sl[:, None, None]
            err = ((p >= 0.5) != (y_bar >= 0.5)).astype(np.uint8)
            pe.append(err[roi]); pt.append(tot[roi])
            if epi is not None: pp.append(epi[roi])
            for i, ci in enumerate(idx):
                p_ids.append(str(pids[ci])); p_e_l.append(err[i][roi[i]]); p_t_l.append(tot[i][roi[i]])
                if epi is not None: p_p_l.append(epi[i][roi[i]])
        ec = np.concatenate(pe); rt = sel.evaluate(np.concatenate(pt), ec)
        rp = sel.evaluate(np.concatenate(pp), ec) if pp else None
        ep_s = f"{rp['aurc']:.5f}" if rp else "   --- "
        print(f"| {name:<12} | {rt['aurc']:.5f} | {rt['e_aurc']:.5f} | {ep_s} | {rt['err_10']:5.2f}% |")
        pat_tot[name] = compute_patient_aurc_map(p_ids, p_e_l, p_t_l)
        if p_p_l: pat_epi[name] = compute_patient_aurc_map(p_ids, p_e_l, p_p_l)
    run_patient_bootstrap_and_holm(pat_tot, "AEDL M=50", ["EDL B2", "Non-EDL Soft", "MC-Drop UNet", "Attn U-Net"], "Shared-Pred-ROI Total AURC")
    run_patient_bootstrap_and_holm(pat_epi, "AEDL M=50", ["EDL B2", "MC-Drop UNet"], "Shared-Pred-ROI Epistemic AURC")


def main() -> None:
    """Run Check #2 (Fold-1 strength breakdown) and Check #4 (Shared-Union Predicted ROI)."""
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path("/content/drive/MyDrive/AEDL_Research")
    cp, mp = root / "lidc_full_v2/lidc_packed_cache_25d.npz", root / "lidc_full_v2/lidc_multi_annotator_cache.npz"
    base_cfg = yaml.safe_load(Path(CORE_MODELS[-1][1]).read_text(encoding="utf-8")); base_cfg["dataset"]["data_directory"] = str(cp.parent)
    fold_idx = get_filtered_fold_val_indices(cp, base_cfg)
    with np.load(cp) as c, np.load(mp) as m: n_anns, ann_m = c["num_annotators"], center_crop_64(m["annotator_masks"], 64)
    print("=== Fold-1 Evidence Strength (S_branch vs S_final) by Region & Checkpoint ===")
    for name, cfg_p, d_dir in CORE_MODELS[3:]:
        cfg = yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8")); cfg["dataset"]["data_directory"] = str(cp.parent)
        for kind in ("best", "latest"):
            check_fold1_strength(name, cfg, Path(d_dir) / "checkpoints" / f"{kind}_model_fold_1.pth", ann_m, n_anns, fold_idx[1], dev)
    run_shared_union_pred_roi(cp, mp, args.folds, dev)


if __name__ == "__main__": main()
