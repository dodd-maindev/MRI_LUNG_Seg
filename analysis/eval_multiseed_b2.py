"""3-seed (42, 123, 2027) x 5-fold evaluation of 3-Branch U-Net on LIDC-IDRI and LNDb."""

import sys
from pathlib import Path
from typing import Dict, List
import numpy as np, scipy.ndimage as ndi, torch, yaml
from torch.utils.data import DataLoader

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path: sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.lndb_loader import LndbZeroShotDataset, infer_single_ckpt
from mus_net.analysis.multi_eval_metrics import compute_union_roi_mask
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator
from mus_net.analysis.tier1_runner import check_fold1_strength, infer_fold

ROOT = "/content/drive/MyDrive/AEDL_Research"
SEEDS = [
    ("s42",   f"{ROOT}/mw_unet_dempster_v1",          f"{ROOT}/mw_unet_averaging_v1"),
    ("s123",  f"{ROOT}/seed_123/mw_unet_dempster",    f"{ROOT}/seed_123/mw_unet_averaging"),
    ("s2027", f"{ROOT}/seed_2027/mw_unet_dempster",   f"{ROOT}/seed_2027/mw_unet_averaging"),
]
CFGS = {
    "Demp": "mus_net/configs/mw_unet_dempster.yaml",
    "Avg":  "mus_net/configs/mw_unet_averaging.yaml",
}


def eval_lidc_seed(
    demp_dir: str, avg_dir: str, cp: Path, ann_m: np.ndarray,
    n_anns: np.ndarray, fold_idx: List[List[int]], dev: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate one 5-fold seed of (MW-UNet Demp, MW-UNet Avg) on LIDC-IDRI at Epoch 100."""
    sel = SelectivePredictionEvaluator(target_coverages=(1.0, 0.8, 0.1))
    dirs, cache = {"Demp": demp_dir, "Avg": avg_dir}, {"Demp": {}, "Avg": {}}
    for k in ("Demp", "Avg"):
        cfg = yaml.safe_load(Path(CFGS[k]).read_text(encoding="utf-8"))
        cfg["dataset"]["data_directory"] = str(cp.parent)
        check_fold1_strength(f"MW-{k}", cfg, Path(dirs[k]) / "checkpoints/latest_model_fold_1.pth", ann_m, n_anns, fold_idx[1], dev)
        for f in range(5):
            cache[k][f] = infer_fold(cfg, Path(dirs[k]) / f"checkpoints/latest_model_fold_{f}.pth", f, dev)

    struct = np.ones((7, 7), dtype=bool)
    sp = {f: np.array([ndi.binary_dilation(u, structure=struct) if u.any() else np.ones_like(u, dtype=bool)
                       for u in ((cache["Demp"][f][0] >= 0.5) | (cache["Avg"][f][0] >= 0.5))]) for f in range(5)}
    out: Dict[str, Dict[str, float]] = {}
    for k in ("Demp", "Avg"):
        dscs, pe_g, pt_g, pp_g, pe_s, pt_s, pp_s = [], [], [], [], [], [], []
        for f in range(5):
            p, tot, epi, _ = cache[k][f]; idx = fold_idx[f]
            gt0, n_sl = ann_m[idx, 0].astype(np.float32), np.minimum(n_anns[idx], 4)
            y_bar = np.array([ann_m[ci, :n].sum(axis=0) for ci, n in zip(idx, n_sl)], dtype=np.float32) / n_sl[:, None, None]
            inter = ((p >= 0.5) & (gt0 >= 0.5)).sum()
            dscs.append(200.0 * inter / ((p >= 0.5).sum() + (gt0 >= 0.5).sum() + 1e-8))
            gt_roi, err = compute_union_roi_mask(ann_m[idx], n_anns[idx], 3), ((p >= 0.5) != (y_bar >= 0.5)).astype(np.uint8)
            pe_g.append(err[gt_roi]); pt_g.append(tot[gt_roi]); pp_g.append(epi[gt_roi])
            pe_s.append(err[sp[f]]); pt_s.append(tot[sp[f]]); pp_s.append(epi[sp[f]])
        rg, re_g = sel.evaluate(np.concatenate(pt_g), np.concatenate(pe_g)), sel.evaluate(np.concatenate(pp_g), np.concatenate(pe_g))
        rs, re_s = sel.evaluate(np.concatenate(pt_s), np.concatenate(pe_s)), sel.evaluate(np.concatenate(pp_s), np.concatenate(pe_s))
        out[k] = {"dsc": float(np.mean(dscs)), "gt_tot": rg["aurc"], "gt_epi": re_g["aurc"],
                  "sp_tot": rs["aurc"], "sp_epi": re_s["aurc"], "err10": rg["err_10"],
                  "col": float(np.mean(np.concatenate(pp_g) < 1e-3) * 100.0)}
    return out


def eval_lndb_seed(
    demp_dir: str, avg_dir: str, loader: DataLoader, y_cons: np.ndarray,
    gt_roi: np.ndarray, keep: np.ndarray, dev: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate one 5-fold seed of (MW-UNet Demp, MW-UNet Avg) zero-shot on LNDb <=30mm."""
    sel = SelectivePredictionEvaluator(target_coverages=(1.0, 0.8, 0.1))
    dirs, preds = {"Demp": demp_dir, "Avg": avg_dir}, {"Demp": [], "Avg": []}
    for k in ("Demp", "Avg"):
        cfg = yaml.safe_load(Path(CFGS[k]).read_text(encoding="utf-8"))
        for f in range(5):
            p, tot, epi = infer_single_ckpt(cfg, Path(dirs[k]) / f"checkpoints/latest_model_fold_{f}.pth", loader, dev)
            preds[k].append((p[keep], tot[keep], epi[keep]))
    u_pred = np.zeros_like(y_cons, dtype=bool)
    for k in ("Demp", "Avg"):
        for p, _, _ in preds[k]: u_pred |= (p >= 0.5)
    sp_roi = np.array([ndi.binary_dilation(u, structure=np.ones((7, 7), dtype=bool)) if u.any() else np.ones_like(u, dtype=bool) for u in u_pred])
    out: Dict[str, Dict[str, float]] = {}
    for k in ("Demp", "Avg"):
        dscs, gtt, gte, spt, spe, e10 = [], [], [], [], [], []
        for p, tot, epi in preds[k]:
            inter = ((p >= 0.5) & (y_cons > 0)).sum()
            dscs.append(200.0 * inter / ((p >= 0.5).sum() + (y_cons > 0).sum() + 1e-8))
            err = ((p >= 0.5) != (y_cons > 0)).astype(np.uint8)
            rg, rs = sel.evaluate(tot[gt_roi], err[gt_roi]), sel.evaluate(tot[sp_roi], err[sp_roi])
            gtt.append(rg["aurc"]); spt.append(rs["aurc"]); e10.append(rg["err_10"])
            gte.append(sel.evaluate(epi[gt_roi], err[gt_roi])["aurc"]); spe.append(sel.evaluate(epi[sp_roi], err[sp_roi])["aurc"])
        out[k] = {"dsc": float(np.mean(dscs)), "gt_tot": float(np.mean(gtt)), "gt_epi": float(np.mean(gte)),
                  "sp_tot": float(np.mean(spt)), "sp_epi": float(np.mean(spe)), "err10": float(np.mean(e10))}
    return out


def main() -> None:
    """Run 3-seed x 5-fold benchmark for Backbone-2 on LIDC-IDRI and LNDb <=30mm."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cp, mp = Path(f"{ROOT}/lidc_full_v2/lidc_packed_cache_25d.npz"), Path(f"{ROOT}/lidc_full_v2/lidc_multi_annotator_cache.npz")
    base_cfg = yaml.safe_load(Path(CFGS["Demp"]).read_text(encoding="utf-8")); base_cfg["dataset"]["data_directory"] = str(cp.parent)
    fold_idx = get_filtered_fold_val_indices(cp, base_cfg)
    with np.load(cp) as c, np.load(mp) as m: n_anns, ann_m = c["num_annotators"], center_crop_64(m["annotator_masks"], 64)
    ds = LndbZeroShotDataset(Path(f"{ROOT}/lndb_v1/lndb_packed_cache_25d.npz")); loader = DataLoader(ds, batch_size=32, shuffle=False)
    y_bar_l = np.array([ds.ann_m[i, :n].sum(axis=0) / float(n) for i, n in enumerate(ds.n_anns)], dtype=np.float32)
    y_cons_all = (y_bar_l >= 0.5).astype(np.uint8)
    keep = np.sqrt(4.0 * y_cons_all.sum(axis=(1, 2)) / np.pi) <= (30.0 / 0.7)
    y_cons, gt_lndb = y_cons_all[keep], compute_union_roi_mask(ds.ann_m[keep], ds.n_anns[keep], dilate_px=3)

    lidc_all, lndb_all = {"Demp": [], "Avg": []}, {"Demp": [], "Avg": []}
    for stag, d_dir, a_dir in SEEDS:
        print(f"\n=== Seed {stag} ===")
        r_l = eval_lidc_seed(d_dir, a_dir, cp, ann_m, n_anns, fold_idx, dev)
        r_x = eval_lndb_seed(d_dir, a_dir, loader, y_cons, gt_lndb, keep, dev)
        for k in ("Demp", "Avg"):
            lidc_all[k].append(r_l[k]); lndb_all[k].append(r_x[k])
            print(f"  LIDC {stag} MW-{k:<4} | DSC={r_l[k]['dsc']:.2f} | GT-Tot={r_l[k]['gt_tot']:.5f} | GT-Epi={r_l[k]['gt_epi']:.5f} | SP-Tot={r_l[k]['sp_tot']:.5f} | Err10={r_l[k]['err10']:.2f}% | Col={r_l[k]['col']:.1f}%")
            print(f"  LNDb {stag} MW-{k:<4} | DSC={r_x[k]['dsc']:.2f} | GT-Tot={r_x[k]['gt_tot']:.5f} | GT-Epi={r_x[k]['gt_epi']:.5f} | SP-Tot={r_x[k]['sp_tot']:.5f} | SP-Epi={r_x[k]['sp_epi']:.5f} | Err10={r_x[k]['err10']:.2f}%")

    print("\n=== 3-Seed Summary (Mean +/- Std across seeds 42, 123, 2027) ===")
    for dom, store in [("LIDC-IDRI", lidc_all), ("LNDb <=30mm", lndb_all)]:
        for k in ("Demp", "Avg"):
            ms = {m: f"{np.mean([r[m] for r in store[k]]):.5f}+/-{np.std([r[m] for r in store[k]], ddof=1):.5f}" for m in ("gt_tot", "gt_epi", "sp_tot", "sp_epi")}
            dsc_m = f"{np.mean([r['dsc'] for r in store[k]]):.2f}+/-{np.std([r['dsc'] for r in store[k]], ddof=1):.2f}"
            e10_m = f"{np.mean([r['err10'] for r in store[k]]):.2f}+/-{np.std([r['err10'] for r in store[k]], ddof=1):.2f}%"
            print(f"  {dom:<11} MW-{k:<4} | DSC={dsc_m} | GT-Tot={ms['gt_tot']} | GT-Epi={ms['gt_epi']} | SP-Tot={ms['sp_tot']} | SP-Epi={ms['sp_epi']} | Err10={e10_m}")


if __name__ == "__main__": main()
