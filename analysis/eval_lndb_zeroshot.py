"""Zero-shot external evaluation of 5-fold LIDC checkpoints on multi-rater LNDb."""

import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np, scipy.ndimage as ndi, torch, yaml
from torch.utils.data import DataLoader

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path: sys.path.insert(0, _parent)
from mus_net.analysis.lndb_loader import LndbZeroShotDataset, infer_single_ckpt
from mus_net.analysis.multi_eval_metrics import compute_loo_dsc, compute_union_roi_mask
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator
from mus_net.analysis.tier1_bootstrap import compute_patient_aurc_map, run_patient_bootstrap_and_holm
from mus_net.analysis.tier1_runner import CORE_MODELS


def main() -> None:
    """Evaluate 5 LIDC checkpoints (mean across folds) zero-shot on multi-rater LNDb."""
    npz_path = Path("/content/drive/MyDrive/AEDL_Research/lndb_v1/lndb_packed_cache_25d.npz")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = LndbZeroShotDataset(npz_path); loader = DataLoader(ds, batch_size=32, shuffle=False)
    ann_m, n_anns, pids = ds.ann_m, ds.n_anns, ds.pids
    y_bar = np.array([ann_m[i, :n].sum(axis=0) / float(n) for i, n in enumerate(n_anns)], dtype=np.float32)
    y_cons = (y_bar >= 0.5).astype(np.uint8)
    gt_roi = compute_union_roi_mask(ann_m, n_anns, dilate_px=3)
    print(f"LNDb Zero-Shot: {len(ds)} multi-rater slices, {len(set(pids))} unique patients")

    torch.manual_seed(42); np.random.seed(42)
    sel = SelectivePredictionEvaluator(target_coverages=(1.0, 0.8, 0.1))
    all_preds: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray | None]]] = {}
    for name, cfg_p, d_dir in CORE_MODELS:
        cfg = yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8"))
        all_preds[name] = [infer_single_ckpt(cfg, Path(d_dir) / f"checkpoints/latest_model_fold_{f}.pth", loader, dev) for f in range(5)]

    struct = np.ones((7, 7), dtype=bool)
    u_pred = np.zeros_like(y_cons, dtype=bool)
    for name in all_preds:
        for p, _, _ in all_preds[name]: u_pred |= (p >= 0.5)
    sp_roi = np.array([ndi.binary_dilation(u, structure=struct) if u.any() else np.ones_like(u, dtype=bool) for u in u_pred])

    pat_gt_t, pat_sp_t, pat_gt_e, pat_sp_e = {}, {}, {}, {}
    print("\n=== LNDb Zero-Shot (Mean +/- std across 5 LIDC checkpoints) ===")
    print("| Method       | DSC(cons)   | LOO   | GT-TotAURC | GT-EpiAURC | SP-TotAURC | SP-EpiAURC | GT-Err10 |")
    for name, _, _ in CORE_MODELS:
        dscs, loos, gtt, gte, spt, spe, e10s = [], [], [], [], [], [], []
        p_mean = np.mean([x[0] for x in all_preds[name]], axis=0)
        t_mean = np.mean([x[1] for x in all_preds[name]], axis=0)
        ep_mean = np.mean([x[2] for x in all_preds[name]], axis=0) if all_preds[name][0][2] is not None else None
        for p, tot, epi in all_preds[name]:
            inter = ((p >= 0.5) & (y_cons > 0)).sum(); dscs.append(200.0 * inter / ((p >= 0.5).sum() + (y_cons > 0).sum() + 1e-8))
            loos.append(compute_loo_dsc((p >= 0.5).astype(np.uint8), ann_m, n_anns))
            err = ((p >= 0.5) != (y_cons > 0)).astype(np.uint8)
            rt_g, rt_s = sel.evaluate(tot[gt_roi], err[gt_roi]), sel.evaluate(tot[sp_roi], err[sp_roi])
            gtt.append(rt_g["aurc"]); spt.append(rt_s["aurc"]); e10s.append(rt_g["err_10"])
            if epi is not None: gte.append(sel.evaluate(epi[gt_roi], err[gt_roi])["aurc"]); spe.append(sel.evaluate(epi[sp_roi], err[sp_roi])["aurc"])
        ge_s = f"{np.mean(gte):.5f}" if gte else "   --- "
        se_s = f"{np.mean(spe):.5f}" if spe else "   --- "
        print(f"| {name:<12} | {np.mean(dscs):5.2f}+/-{np.std(dscs,ddof=1):.2f} | {np.mean(loos):5.2f} | {np.mean(gtt):.5f}    | {ge_s}    | {np.mean(spt):.5f}    | {se_s}    | {np.mean(e10s):5.2f}%   |")
        err_m = ((p_mean >= 0.5) != (y_cons > 0)).astype(np.uint8)
        pat_gt_t[name] = compute_patient_aurc_map(list(pids), [err_m[i][gt_roi[i]] for i in range(len(ds))], [t_mean[i][gt_roi[i]] for i in range(len(ds))])
        pat_sp_t[name] = compute_patient_aurc_map(list(pids), [err_m[i][sp_roi[i]] for i in range(len(ds))], [t_mean[i][sp_roi[i]] for i in range(len(ds))])
        if ep_mean is not None:
            pat_gt_e[name] = compute_patient_aurc_map(list(pids), [err_m[i][gt_roi[i]] for i in range(len(ds))], [ep_mean[i][gt_roi[i]] for i in range(len(ds))])
            pat_sp_e[name] = compute_patient_aurc_map(list(pids), [err_m[i][sp_roi[i]] for i in range(len(ds))], [ep_mean[i][sp_roi[i]] for i in range(len(ds))])
    pre = ["EDL B2", "Non-EDL Soft", "MC-Drop UNet", "Attn U-Net"]
    run_patient_bootstrap_and_holm(pat_gt_t, "AEDL M=50", pre, "LNDb GT-ROI Total AURC (5-ckpt ens)")
    run_patient_bootstrap_and_holm(pat_sp_t, "AEDL M=50", pre, "LNDb Shared-Pred Total AURC (5-ckpt ens)")
    run_patient_bootstrap_and_holm(pat_gt_e, "AEDL M=50", ["EDL B2", "MC-Drop UNet"], "LNDb GT-ROI Epistemic AURC (5-ckpt ens)")
    run_patient_bootstrap_and_holm(pat_sp_e, "AEDL M=50", ["EDL B2", "MC-Drop UNet"], "LNDb Shared-Pred Epistemic AURC (5-ckpt ens)")


if __name__ == "__main__": main()
