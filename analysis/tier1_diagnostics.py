"""Tier-1 zero-training diagnostics: Fusion Swap, Predicted-ROI, and Patient Bootstrap."""

import argparse, copy, sys
from pathlib import Path
from typing import Dict, List
import numpy as np, torch, yaml

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path: sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.multi_eval_metrics import compute_union_roi_mask
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator
from mus_net.analysis.tier1_bootstrap import compute_patient_aurc_map, compute_predicted_roi_mask, run_patient_bootstrap_and_holm
from mus_net.analysis.tier1_runner import CORE_MODELS, SWAP_MODELS, infer_fold


def evaluate_model_all_rois(
    name: str, cfg: dict, d_dir: str, folds: List[int], fold_idx: List[List[int]],
    ann_m: np.ndarray, n_anns: np.ndarray, pids: np.ndarray, dev: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate a model on GT-ROI, Predicted-ROI, and Full-64x64; return patient AURC maps."""
    sel, dscs, s_meds = SelectivePredictionEvaluator(target_coverages=(1.0, 0.8, 0.1)), [], []
    pools = {k: {"e": [], "t": [], "p": []} for k in ("gt", "pred", "full")}
    pat_e, pat_t, pat_ep, pat_ids = {"gt": [], "pred": []}, {"gt": [], "pred": []}, {"gt": [], "pred": []}, []
    for f in folds:
        ckpt = Path(d_dir) / "checkpoints" / f"latest_model_fold_{f}.pth"
        if not ckpt.exists(): ckpt = Path(d_dir.replace("/AEDL_Research", "")) / "checkpoints" / f"latest_model_fold_{f}.pth"
        if not ckpt.exists(): continue
        p, tot, epi, med_s = infer_fold(cfg, ckpt, f, dev); idx = fold_idx[f]
        gt0, n_sl = ann_m[idx, 0].astype(np.float32), np.minimum(n_anns[idx], 4)
        y_bar = np.array([ann_m[ci, :n].sum(axis=0) for ci, n in zip(idx, n_sl)], dtype=np.float32) / n_sl[:, None, None]
        inter = ((p >= 0.5) & (gt0 >= 0.5)).sum(); dscs.append(200.0 * inter / ((p >= 0.5).sum() + (gt0 >= 0.5).sum() + 1e-8)); s_meds.append(med_s)
        err_full = ((p >= 0.5) != (y_bar >= 0.5)).astype(np.uint8)
        rois = {"gt": compute_union_roi_mask(ann_m[idx], n_anns[idx], 3), "pred": compute_predicted_roi_mask(p, 3), "full": np.ones_like(err_full, dtype=bool)}
        for rk, rmask in rois.items():
            pools[rk]["e"].append(err_full[rmask]); pools[rk]["t"].append(tot[rmask])
            if epi is not None: pools[rk]["p"].append(epi[rmask])
        for i, ci in enumerate(idx):
            pat_ids.append(str(pids[ci]))
            for rk in ("gt", "pred"):
                rm = rois[rk][i]; pat_e[rk].append(err_full[i][rm]); pat_t[rk].append(tot[i][rm])
                if epi is not None: pat_ep[rk].append(epi[i][rm])
    row = {}
    if not pools["gt"]["e"]:
        print(f"| {name:<17} | SKIP (no checkpoints found in {d_dir}) |")
        return row
    for rk in ("gt", "pred", "full"):
        e_cat = np.concatenate(pools[rk]["e"])
        r_t = sel.evaluate(np.concatenate(pools[rk]["t"]), e_cat)
        r_p = sel.evaluate(np.concatenate(pools[rk]["p"]), e_cat) if pools[rk]["p"] else None
        e10 = float(r_t["err_10"])
        ep_s = f"{r_p['aurc']:.5f}" if r_p else "   --- "
        print(f"| {name:<17} | {rk:<4} | {np.mean(dscs):5.2f} | {np.nanmean(s_meds):6.1f} | {r_t['aurc']:.5f} | {r_t['e_aurc']:.5f} | {ep_s} | {e10:5.2f}% |")
    row["gt_tot"] = compute_patient_aurc_map(pat_ids, pat_e["gt"], pat_t["gt"])
    row["pred_tot"] = compute_patient_aurc_map(pat_ids, pat_e["pred"], pat_t["pred"])
    if pat_ep["gt"]: row["gt_epi"] = compute_patient_aurc_map(pat_ids, pat_e["gt"], pat_ep["gt"])
    return row


def main() -> None:
    """Execute Tier-1 diagnostics: Fusion Swap, Predicted-ROI, and Patient-Level Bootstrap."""
    ap = argparse.ArgumentParser(description="Tier-1 Zero-Training Diagnostics.")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cache_path", default="/content/drive/MyDrive/AEDL_Research/lidc_full_v2/lidc_packed_cache_25d.npz")
    ap.add_argument("--multi_path", default="/content/drive/MyDrive/AEDL_Research/lidc_full_v2/lidc_multi_annotator_cache.npz")
    args = ap.parse_args(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_cfg = yaml.safe_load(Path(CORE_MODELS[-1][1]).read_text(encoding="utf-8"))
    base_cfg["dataset"]["data_directory"] = str(Path(args.cache_path).parent)
    fold_idx = get_filtered_fold_val_indices(Path(args.cache_path), base_cfg)
    with np.load(args.cache_path) as c, np.load(args.multi_path) as m:
        n_anns, pids, ann_m = c["num_annotators"], c["patient_ids"], center_crop_64(m["annotator_masks"], int(base_cfg["dataset"]["patch_size"]))
    print("| Method            | ROI  |  DSC  | Med S  | TotAURC | TotEAUR | EpiAURC | Err@10 |")
    all_pat: Dict[str, Dict[str, Dict[str, float]]] = {"gt_tot": {}, "pred_tot": {}, "gt_epi": {}}
    for name, cfg_p, d_dir in CORE_MODELS:
        cfg = yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8")); cfg["dataset"]["data_directory"] = str(Path(args.cache_path).parent)
        res = evaluate_model_all_rois(name, cfg, d_dir, args.folds, fold_idx, ann_m, n_anns, pids, dev)
        for k, v in res.items(): all_pat[k][name] = v
    for name, cfg_p, d_dir, swap_mode in SWAP_MODELS:
        cfg = copy.deepcopy(yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8")))
        cfg["dataset"]["data_directory"] = str(Path(args.cache_path).parent); cfg["ablation"]["evidential_fusion_mode"] = swap_mode
        evaluate_model_all_rois(name, cfg, d_dir, args.folds, fold_idx, ann_m, n_anns, pids, dev)
    pre_spec = ["EDL B2", "Non-EDL Soft", "MC-Drop UNet", "Attn U-Net"]
    run_patient_bootstrap_and_holm(all_pat["gt_tot"], "AEDL M=50", pre_spec, "GT-ROI Total AURC")
    run_patient_bootstrap_and_holm(all_pat["pred_tot"], "AEDL M=50", pre_spec, "Pred-ROI Total AURC")
    run_patient_bootstrap_and_holm(all_pat["gt_epi"], "AEDL M=50", ["EDL B2", "MC-Drop UNet"], "GT-ROI Epistemic AURC")


if __name__ == "__main__": main()
