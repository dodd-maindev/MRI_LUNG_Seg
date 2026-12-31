"""Unbiased Epoch-100 Single-Pass 5-fold benchmark and Selective Prediction (Risk-Coverage)."""

import argparse, sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np, torch, yaml

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path: sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.multi_eval_metrics import compute_loo_dsc, compute_soft_calibration, compute_union_roi_mask, safe_auroc
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator
from mus_net.analysis.selective_report import METHOD_REGISTRY, collect_selective_rows, print_benchmark_row, print_selective_and_tests
from mus_net.data.data_factory import prepare_fold_dataloaders
from mus_net.metrics import SegmentationMetricAccumulator
from mus_net.train import build_network_from_config
from mus_net.utils.q1_metrics import compute_calibration_and_aurc, compute_slice_hd95
from mus_net.utils.uncertainty_decomposition import decompose_beta_uncertainty


@torch.no_grad()
def evaluate_fold_unbiased(
    cfg: dict, ckpt_path: Path, fold: int, ann_m: np.ndarray, n_anns: np.ndarray, idx: List[int], dev: torch.device,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Run fixed-epoch inference (single-pass or T-pass MC-Dropout) on one fold."""
    model = build_network_from_config(cfg).to(dev)
    model.load_state_dict(torch.load(ckpt_path, map_location=dev)["model_state_dict"], strict=False)
    model.eval()
    _, val_loader = prepare_fold_dataloaders(cfg, fold)
    probs, epi_l, tot_l, clm_l = [], [], [], []
    is_edl, is_mc, mc_t = bool(cfg.get("ablation", {}).get("use_evidential", False)), hasattr(model, "predict_mc"), int(cfg["model"].get("mc_samples", 10))
    for batch in val_loader:
        b_in = {k: batch[k].to(dev) for k in ["raw", "lung", "medias"]}
        if is_mc:
            mc_o = model.predict_mc(b_in, num_samples=mc_t)
            probs.append(mc_o["mean_prob"][:, 0].cpu().numpy()); tot_l.append(mc_o["total_entropy"][:, 0].cpu().numpy()); epi_l.append(mc_o["epistemic"][:, 0].cpu().numpy())
            continue
        out = model(b_in)
        p_b = out["final_prediction"][:, 0].cpu().numpy(); probs.append(p_b)
        if is_edl and out.get("final_evidence") is not None:
            dec = decompose_beta_uncertainty(out["final_evidence"][0][:, 0], out["final_evidence"][1][:, 0])
            epi_l.append(dec["epistemic"].cpu().numpy()); tot_l.append((dec["aleatoric"] + dec["epistemic"]).cpu().numpy()); clm_l.append(out["conflict_map"][:, 0].cpu().numpy())
        else:
            p_c = np.clip(p_b, 1e-6, 1.0 - 1e-6); tot_l.append(-(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c)))
    p, gt0 = np.concatenate(probs), ann_m[idx, 0].astype(np.float32)
    acc = SegmentationMetricAccumulator(tau=float(cfg["evaluation"]["normalized_surface_distance_tau"]), threshold=0.5)
    acc.update(torch.from_numpy(gt0[:, None]), torch.from_numpy(p[:, None].astype(np.float32))); m0 = acc.compute()
    hd95 = float(np.mean([compute_slice_hd95(gt0[i] >= 0.5, p[i] >= 0.5) for i in range(p.shape[0])]))
    cal0, n_slice = compute_calibration_and_aurc(p[:, None], gt0[:, None]), np.minimum(n_anns[idx], 4)
    y_pos = np.array([ann_m[ci, :n].sum(axis=0) for ci, n in zip(idx, n_slice)], dtype=np.float32); y_bar = y_pos / n_slice[:, None, None]
    cal_soft, loo = compute_soft_calibration(p, y_bar), compute_loo_dsc((p >= 0.5).astype(np.uint8), ann_m[idx], n_anns[idx])
    roi = compute_union_roi_mask(ann_m[idx], n_anns[idx], dilate_px=3)
    disagree = ((y_pos > 0) & (y_pos < n_slice[:, None, None]))[roi].astype(np.uint8)
    arrays = {"err": ((p >= 0.5) != (y_bar >= 0.5))[roi].astype(np.uint8), "total": np.concatenate(tot_l)[roi],
              "p_roi": p[roi], "y_roi": y_bar[roi], "p_full": p, "gt0_full": gt0, "ybar_full": y_bar}
    clm_auroc = float("nan")
    if epi_l: arrays["epistemic"] = np.concatenate(epi_l)[roi]
    if is_edl and clm_l: arrays["conflict"] = np.concatenate(clm_l)[roi]; clm_auroc = safe_auroc(arrays["conflict"], disagree)
    return {"dsc": m0["global_dsc"] * 100.0, "iou": m0["global_iou"] * 100.0, "nsd": m0["nsd"] * 100.0, "macro": m0["macro_dsc"] * 100.0, "hd95": hd95, "loo": loo, "brier": cal_soft["brier"], "ece_ann0": cal0["ece"], "ece_soft": cal_soft["ece"], "clm": clm_auroc, "tot_dis": safe_auroc(arrays["total"], disagree)}, arrays


def main() -> None:
    """Run unbiased Epoch-100 benchmark and selective prediction analysis across all registered models."""
    ap = argparse.ArgumentParser(description="Unbiased Epoch-100 benchmark & selective prediction.")
    for k, kw in [("--folds", {"type": int, "nargs": "+", "default": [0, 1, 2, 3, 4]}), ("--ckpt_kind", {"default": "latest"}),
                  ("--cache_path", {"default": "/content/drive/MyDrive/AEDL_Research/lidc_full_v2/lidc_packed_cache_25d.npz"}),
                  ("--multi_path", {"default": "/content/drive/MyDrive/AEDL_Research/lidc_full_v2/lidc_multi_annotator_cache.npz"}),
                  ("--save_curves", {"default": "/content/drive/MyDrive/AEDL_Research/selective_prediction_curves.npz"})]:
        ap.add_argument(k, **kw)
    args = ap.parse_args(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for attr in ("cache_path", "multi_path"):
        if not Path(getattr(args, attr)).exists(): setattr(args, attr, getattr(args, attr).replace("/AEDL_Research", ""))
    base_cfg = yaml.safe_load(Path(METHOD_REGISTRY[5][1]).read_text(encoding="utf-8"))
    base_cfg["dataset"]["data_directory"] = str(Path(args.cache_path).parent)
    fold_indices = get_filtered_fold_val_indices(Path(args.cache_path), base_cfg)
    with np.load(args.cache_path) as c, np.load(args.multi_path) as m:
        n_anns, ann_m = c["num_annotators"], center_crop_64(m["annotator_masks"], int(base_cfg["dataset"]["patch_size"]))
    sel_eval, dsc_by_method, sel_rows, curve_dump, aurc_folds, eaurc_folds = SelectivePredictionEvaluator(), {}, [], {}, {}, {}
    print(f"\n=== [TABLE A] Fixed Final-Epoch Benchmark (ckpt={args.ckpt_kind}, TTA=False, LCC=False) ===")
    print("| Method | n | DSC (mean+/-s) | IoU | NSD | HD95 | Macro | LOO | Brier | ECE(ann0/ybar) | TempScaled ECE | C_lm->Dis | H(p)->Dis |")
    for name, cfg_p, d_dir in METHOD_REGISTRY:
        cfg = yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8"))
        cfg["dataset"]["data_directory"] = str(Path(args.cache_path).parent)
        rows, pool = [], {k: [] for k in ["err", "total", "epistemic", "conflict", "p_roi", "y_roi", "p_full", "gt0_full", "ybar_full"]}
        for f in args.folds:
            ckpt = Path(d_dir) / "checkpoints" / f"{args.ckpt_kind}_model_fold_{f}.pth"
            if not ckpt.exists(): ckpt = Path(d_dir.replace("/AEDL_Research", "")) / "checkpoints" / f"{args.ckpt_kind}_model_fold_{f}.pth"
            if ckpt.exists():
                m_f, arr_f = evaluate_fold_unbiased(cfg, ckpt, f, ann_m, n_anns, fold_indices[f], dev)
                rows.append(m_f)
                for k_a, v_a in arr_f.items(): pool[k_a].append(v_a)
        if rows:
            dsc_by_method[name] = print_benchmark_row(name, rows, pool)
            collect_selective_rows(sel_eval, name, len(rows), pool, sel_rows, curve_dump, aurc_folds, eaurc_folds)
    print_selective_and_tests(sel_rows, dsc_by_method, aurc_folds, eaurc_folds, curve_dump, args.save_curves)


if __name__ == "__main__": main()