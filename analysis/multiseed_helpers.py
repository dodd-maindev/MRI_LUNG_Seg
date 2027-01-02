"""Reusable single-seed LIDC-IDRI and LNDb <=30mm evaluation helpers for multi-seed runs."""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np, scipy.ndimage as ndi, torch, yaml
from torch.utils.data import DataLoader
from mus_net.analysis.lndb_loader import infer_single_ckpt
from mus_net.analysis.multi_eval_metrics import compute_union_roi_mask
from mus_net.analysis.selective_metrics import SelectivePredictionEvaluator
from mus_net.analysis.tier1_bootstrap import compute_patient_aurc_map
from mus_net.analysis.tier1_runner import check_fold1_strength, infer_fold

METRICS = ("gt_tot", "gt_epi", "sp_tot", "sp_epi")


def average_patient_maps(maps: List[Dict[str, float]]) -> Dict[str, float]:
    """Average per-patient AURC values across training seeds before patient resampling."""
    return {p: float(np.mean([m[p] for m in maps])) for p in maps[0]}


def eval_pair_lidc_seed(
    dirs: Dict[str, str], cfgs: Dict[str, str], keys: Tuple[str, str], cp: Path,
    ann_m: np.ndarray, n_anns: np.ndarray, pids: np.ndarray, fold_idx: List[List[int]],
    dev: torch.device,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]]]:
    """Evaluate one 5-fold seed of a model pair on LIDC-IDRI at Epoch 100."""
    sel, cache = SelectivePredictionEvaluator((1.0, 0.8, 0.1)), {k: {} for k in keys}
    for k in keys:
        cfg = yaml.safe_load(Path(cfgs[k]).read_text(encoding="utf-8"))
        cfg["dataset"]["data_directory"] = str(cp.parent)
        check_fold1_strength(k, cfg, Path(dirs[k]) / "checkpoints/latest_model_fold_1.pth", ann_m, n_anns, fold_idx[1], dev)
        for f in range(5):
            cache[k][f] = infer_fold(cfg, Path(dirs[k]) / f"checkpoints/latest_model_fold_{f}.pth", f, dev)
    st = np.ones((7, 7), dtype=bool)
    sp = {f: np.array([ndi.binary_dilation(u, structure=st) if u.any() else np.ones_like(u, dtype=bool)
                       for u in ((cache[keys[0]][f][0] >= 0.5) | (cache[keys[1]][f][0] >= 0.5))]) for f in range(5)}
    out, pm = {}, {m: {} for m in METRICS}
    for k in keys:
        dscs, peg, ptg, ppg, pes, pts, pps = [], [], [], [], [], [], []
        id_l, eg_l, tg_l, pg_l, es_l, ts_l, ps_l = [], [], [], [], [], [], []
        for f in range(5):
            p, tot, epi, _ = cache[k][f]; idx = fold_idx[f]
            gt0, n_sl = ann_m[idx, 0].astype(np.float32), np.minimum(n_anns[idx], 4)
            y_bar = np.array([ann_m[ci, :n].sum(axis=0) for ci, n in zip(idx, n_sl)], dtype=np.float32) / n_sl[:, None, None]
            dscs.append(200.0 * ((p >= 0.5) & (gt0 >= 0.5)).sum() / ((p >= 0.5).sum() + (gt0 >= 0.5).sum() + 1e-8))
            gt_roi, err = compute_union_roi_mask(ann_m[idx], n_anns[idx], 3), ((p >= 0.5) != (y_bar >= 0.5)).astype(np.uint8)
            peg.append(err[gt_roi]); ptg.append(tot[gt_roi]); ppg.append(epi[gt_roi])
            pes.append(err[sp[f]]); pts.append(tot[sp[f]]); pps.append(epi[sp[f]])
            for i, ci in enumerate(idx):
                id_l.append(str(pids[ci])); eg_l.append(err[i][gt_roi[i]]); tg_l.append(tot[i][gt_roi[i]]); pg_l.append(epi[i][gt_roi[i]])
                es_l.append(err[i][sp[f][i]]); ts_l.append(tot[i][sp[f][i]]); ps_l.append(epi[i][sp[f][i]])
        rg, reg = sel.evaluate(np.concatenate(ptg), np.concatenate(peg)), sel.evaluate(np.concatenate(ppg), np.concatenate(peg))
        rs, res = sel.evaluate(np.concatenate(pts), np.concatenate(pes)), sel.evaluate(np.concatenate(pps), np.concatenate(pes))
        out[k] = {"dsc": float(np.mean(dscs)), "gt_tot": rg["aurc"], "gt_epi": reg["aurc"], "sp_tot": rs["aurc"],
                  "sp_epi": res["aurc"], "err10": rg["err_10"], "col": float(np.mean(np.concatenate(ppg) < 1e-3) * 100.0)}
        pm["gt_tot"][k], pm["gt_epi"][k] = compute_patient_aurc_map(id_l, eg_l, tg_l), compute_patient_aurc_map(id_l, eg_l, pg_l)
        pm["sp_tot"][k], pm["sp_epi"][k] = compute_patient_aurc_map(id_l, es_l, ts_l), compute_patient_aurc_map(id_l, es_l, ps_l)
    return out, pm


def eval_pair_lndb_seed(
    dirs: Dict[str, str], cfgs: Dict[str, str], keys: Tuple[str, str], loader: DataLoader,
    y_cons: np.ndarray, gt_roi: np.ndarray, pids: List[str], keep: np.ndarray, dev: torch.device,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Dict[str, float]]]]:
    """Evaluate one 5-fold seed of a model pair zero-shot on LNDb <=30mm."""
    sel, preds = SelectivePredictionEvaluator((1.0, 0.8, 0.1)), {k: [] for k in keys}
    for k in keys:
        cfg = yaml.safe_load(Path(cfgs[k]).read_text(encoding="utf-8"))
        for f in range(5):
            p, tot, epi = infer_single_ckpt(cfg, Path(dirs[k]) / f"checkpoints/latest_model_fold_{f}.pth", loader, dev)
            preds[k].append((p[keep], tot[keep], epi[keep]))
    u_pred = np.zeros_like(y_cons, dtype=bool)
    for k in keys:
        for p, _, _ in preds[k]: u_pred |= (p >= 0.5)
    sp_roi = np.array([ndi.binary_dilation(u, structure=np.ones((7, 7), dtype=bool)) if u.any() else np.ones_like(u, dtype=bool) for u in u_pred])
    out, pm = {}, {m: {} for m in METRICS}
    for k in keys:
        dscs, gtt, gte, spt, spe, e10 = [], [], [], [], [], []
        for p, tot, epi in preds[k]:
            dscs.append(200.0 * ((p >= 0.5) & (y_cons > 0)).sum() / ((p >= 0.5).sum() + (y_cons > 0).sum() + 1e-8))
            err = ((p >= 0.5) != (y_cons > 0)).astype(np.uint8)
            rg, rs = sel.evaluate(tot[gt_roi], err[gt_roi]), sel.evaluate(tot[sp_roi], err[sp_roi])
            gtt.append(rg["aurc"]); spt.append(rs["aurc"]); e10.append(rg["err_10"])
            gte.append(sel.evaluate(epi[gt_roi], err[gt_roi])["aurc"]); spe.append(sel.evaluate(epi[sp_roi], err[sp_roi])["aurc"])
        out[k] = {m: float(np.mean(v)) for m, v in [("dsc", dscs), ("gt_tot", gtt), ("gt_epi", gte), ("sp_tot", spt), ("sp_epi", spe), ("err10", e10)]}
        p_m, t_m, e_m = np.mean([x[0] for x in preds[k]], axis=0), np.mean([x[1] for x in preds[k]], axis=0), np.mean([x[2] for x in preds[k]], axis=0)
        err_m = ((p_m >= 0.5) != (y_cons > 0)).astype(np.uint8)
        for rk, roi, sc in [("gt_tot", gt_roi, t_m), ("gt_epi", gt_roi, e_m), ("sp_tot", sp_roi, t_m), ("sp_epi", sp_roi, e_m)]:
            pm[rk][k] = compute_patient_aurc_map(pids, [err_m[i][roi[i]] for i in range(len(pids))], [sc[i][roi[i]] for i in range(len(pids))])
    return out, pm
