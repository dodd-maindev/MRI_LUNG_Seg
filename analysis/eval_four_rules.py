"""Compare 4 Subjective Logic fusion rules (Dempster, Cumulative, Cautious, Averaging) at M=50, seed 42."""

import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np, scipy.ndimage as ndi, torch, yaml
from torch.utils.data import DataLoader
PKG = Path(__file__).resolve().parents[1]
if str(PKG.parent) not in sys.path: sys.path.insert(0, str(PKG.parent))
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.lndb_loader import LndbZeroShotDataset, infer_single_ckpt
from mus_net.analysis.multi_eval_metrics import compute_union_roi_mask
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator
from mus_net.analysis.tier1_runner import check_fold1_strength, infer_fold
from mus_net.data.data_factory import prepare_fold_dataloaders
from mus_net.train import build_network_from_config

ROOT, CFG = "/content/drive/MyDrive/AEDL_Research", PKG / "configs"
FAMILIES: Dict[str, List[Tuple[str, Path, str]]] = {
    "3-Branch U-Net": [
        ("Dempster",   CFG / "mw_unet_dempster.yaml",        f"{ROOT}/mw_unet_dempster_v1"),
        ("Cumulative", CFG / "mw_unet_cumulative.yaml",      f"{ROOT}/mw_unet_cumulative_v1"),
        ("Cautious",   CFG / "mw_unet_cautious.yaml",        f"{ROOT}/mw_unet_cautious_v1"),
        ("Averaging",  CFG / "mw_unet_averaging.yaml",       f"{ROOT}/mw_unet_averaging_v1"),
    ],
    "MUS-Net": [
        ("Dempster",   CFG / "edl_soft_label.yaml",          f"{ROOT}/edl_b2_soft_v1"),
        ("Cumulative", CFG / "edl_cumulative_soft_m50.yaml", f"{ROOT}/edl_b2_cumulative_m50_v1"),
        ("Cautious",   CFG / "edl_cautious_soft_m50.yaml",   f"{ROOT}/edl_b2_cautious_m50_v1"),
        ("Averaging",  CFG / "edl_averaging_soft_m50.yaml",  f"{ROOT}/edl_b2_avg_m50_v1"),
    ],
}

@torch.no_grad()
def measure_branch_corr(cfg_p: Path, d_dir: str, cp: Path, gt_f1: np.ndarray, dev: torch.device) -> None:
    """Measure pairwise Pearson correlation of branch foreground beliefs (b+) in Fold-1 GT-ROI."""
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")); cfg["dataset"]["data_directory"] = str(cp.parent)
    m = build_network_from_config(cfg).to(dev)
    m.load_state_dict(torch.load(Path(d_dir) / "checkpoints/latest_model_fold_1.pth", map_location=dev)["model_state_dict"], strict=False)
    m.eval(); _, vl = prepare_fold_dataloaders(cfg, 1)
    vals: Dict[str, List[np.ndarray]] = {"lung": [], "medias": [], "raw": []}
    for b in vl:
        be = (lambda o: o.get("branch_evidences") or o.get("branch_evidence"))(m({k: b[k].to(dev) for k in ("raw", "lung", "medias")}))
        for k in vals: a, bt = be[k][0][:, 0], be[k][1][:, 0]; vals[k].append(((a - 1.0) / (a + bt)).cpu().numpy())
    arr = {k: np.concatenate(v)[gt_f1] for k, v in vals.items()}
    r_lm, r_lr, r_mr = np.corrcoef(arr["lung"], arr["medias"])[0, 1], np.corrcoef(arr["lung"], arr["raw"])[0, 1], np.corrcoef(arr["medias"], arr["raw"])[0, 1]
    print(f"  Branch b+ Pearson r (Fold-1 GT-ROI): L-M={r_lm:.3f}, L-R={r_lr:.3f}, M-R={r_mr:.3f} (mean={(r_lm+r_lr+r_mr)/3:.3f})")

def eval_family(fname: str, specs: List[Tuple[str, Path, str]], cp: Path, ann_m: np.ndarray, n_anns: np.ndarray,
                fold_idx: List[List[int]], loader: DataLoader, y_cons: np.ndarray, gt_lndb: np.ndarray, keep: np.ndarray, dev: torch.device) -> None:
    """Evaluate all available fusion rules in one backbone family on LIDC-IDRI and LNDb <=30mm."""
    avail = [(n, c, d) for n, c, d in specs if all((Path(d) / f"checkpoints/latest_model_fold_{f}.pth").exists() for f in range(5))]
    print(f"\n================ {fname} ({len(avail)}/4 rules ready, seed 42, M=50) ================")
    sel, l_cache, x_cache = SelectivePredictionEvaluator((1.0, 0.8, 0.1)), {}, {}
    for name, cfg_p, d_dir in avail:
        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")); cfg["dataset"]["data_directory"] = str(cp.parent)
        check_fold1_strength(name, cfg, Path(d_dir) / "checkpoints/latest_model_fold_1.pth", ann_m, n_anns, fold_idx[1], dev)
        l_cache[name] = {f: infer_fold(cfg, Path(d_dir) / f"checkpoints/latest_model_fold_{f}.pth", f, dev) for f in range(5)}
        x_cache[name] = [tuple(x[keep] for x in infer_single_ckpt(cfg, Path(d_dir) / f"checkpoints/latest_model_fold_{f}.pth", loader, dev)) for f in range(5)]
    st = np.ones((7, 7), dtype=bool)
    sp_l = {f: np.array([ndi.binary_dilation(u, structure=st) if u.any() else np.ones_like(u, dtype=bool) for u in np.logical_or.reduce([l_cache[n][f][0] >= 0.5 for n, _, _ in avail])]) for f in range(5)}
    sp_x = np.array([ndi.binary_dilation(u, structure=st) if u.any() else np.ones_like(u, dtype=bool) for u in np.logical_or.reduce([p >= 0.5 for n, _, _ in avail for p, _, _ in x_cache[n]])])
    print("| Rule       | LIDC DSC | LIDC GT-Tot | LIDC GT-Epi | LIDC SP-Tot | LIDC Err10 | Col%  | LNDb DSC | LNDb GT-Tot | LNDb SP-Tot | LNDb Err10 |")
    for name, _, _ in avail:
        dscs, peg, ptg, ppg, pes, pts = [], [], [], [], [], []
        for f in range(5):
            p, tot, epi, _ = l_cache[name][f]; idx = fold_idx[f]
            gt0, n_sl = ann_m[idx, 0].astype(np.float32), np.minimum(n_anns[idx], 4)
            y_bar = np.array([ann_m[ci, :n].sum(axis=0) for ci, n in zip(idx, n_sl)], dtype=np.float32) / n_sl[:, None, None]
            dscs.append(200.0 * ((p >= 0.5) & (gt0 >= 0.5)).sum() / ((p >= 0.5).sum() + (gt0 >= 0.5).sum() + 1e-8))
            gt_roi, err = compute_union_roi_mask(ann_m[idx], n_anns[idx], 3), ((p >= 0.5) != (y_bar >= 0.5)).astype(np.uint8)
            peg.append(err[gt_roi]); ptg.append(tot[gt_roi]); ppg.append(epi[gt_roi]); pes.append(err[sp_l[f]]); pts.append(tot[sp_l[f]])
        rg, reg = sel.evaluate(np.concatenate(ptg), np.concatenate(peg)), sel.evaluate(np.concatenate(ppg), np.concatenate(peg))
        rs, col = sel.evaluate(np.concatenate(pts), np.concatenate(pes)), float(np.mean(np.concatenate(ppg) < 1e-3) * 100.0)
        xd, xgt, xsp, xe10 = [], [], [], []
        for p, tot, _ in x_cache[name]:
            xd.append(200.0 * ((p >= 0.5) & (y_cons > 0)).sum() / ((p >= 0.5).sum() + (y_cons > 0).sum() + 1e-8))
            err = ((p >= 0.5) != (y_cons > 0)).astype(np.uint8)
            r1, r2 = sel.evaluate(tot[gt_lndb], err[gt_lndb]), sel.evaluate(tot[sp_x], err[sp_x])
            xgt.append(r1["aurc"]); xsp.append(r2["aurc"]); xe10.append(r1["err_10"])
        print(f"| {name:<10} | {np.mean(dscs):8.2f} | {rg['aurc']:11.5f} | {reg['aurc']:11.5f} | {rs['aurc']:11.5f} | {rg['err_10']:9.2f}% | {col:5.1f} | {np.mean(xd):8.2f} | {np.mean(xgt):11.5f} | {np.mean(xsp):11.5f} | {np.mean(xe10):9.2f}% |")

def main() -> None:
    """Run 4-rule comparison and branch-correlation audit on both backbones."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cp, mp = Path(f"{ROOT}/lidc_full_v2/lidc_packed_cache_25d.npz"), Path(f"{ROOT}/lidc_full_v2/lidc_multi_annotator_cache.npz")
    bcfg = yaml.safe_load(FAMILIES["MUS-Net"][0][1].read_text(encoding="utf-8")); bcfg["dataset"]["data_directory"] = str(cp.parent)
    fold_idx = get_filtered_fold_val_indices(cp, bcfg)
    with np.load(cp) as c, np.load(mp) as m: n_anns, ann_m = c["num_annotators"], center_crop_64(m["annotator_masks"], 64)
    gt_f1 = compute_union_roi_mask(ann_m[fold_idx[1]], n_anns[fold_idx[1]], 3)
    ds = LndbZeroShotDataset(Path(f"{ROOT}/lndb_v1/lndb_packed_cache_25d.npz")); loader = DataLoader(ds, batch_size=32, shuffle=False)
    y_all = (np.array([ds.ann_m[i, :n].sum(axis=0) / float(n) for i, n in enumerate(ds.n_anns)], dtype=np.float32) >= 0.5).astype(np.uint8)
    keep = np.sqrt(4.0 * y_all.sum(axis=(1, 2)) / np.pi) <= (30.0 / 0.7)
    y_cons, gt_lndb = y_all[keep], compute_union_roi_mask(ds.ann_m[keep], ds.n_anns[keep], 3)
    for fname, specs in FAMILIES.items():
        eval_family(fname, specs, cp, ann_m, n_anns, fold_idx, loader, y_cons, gt_lndb, keep, dev)
        measure_branch_corr(specs[0][1], specs[0][2], cp, gt_f1, dev)

if __name__ == "__main__": main()
