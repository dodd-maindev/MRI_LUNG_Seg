"""3-seed (42, 123, 2027) x 5-fold evaluation of MUS-Net (EDL B2 vs AEDL M=50) on LIDC & LNDb."""

import sys
from pathlib import Path
import numpy as np, torch, yaml
from torch.utils.data import DataLoader

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path: sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.lndb_loader import LndbZeroShotDataset
from mus_net.analysis.multi_eval_metrics import compute_union_roi_mask
from mus_net.analysis.multiseed_helpers import METRICS, average_patient_maps, eval_pair_lidc_seed, eval_pair_lndb_seed
from mus_net.analysis.tier1_bootstrap import run_patient_bootstrap_and_holm

ROOT = "/content/drive/MyDrive/AEDL_Research"
SEEDS = [
    ("s42",   f"{ROOT}/edl_b2_soft_v1",        f"{ROOT}/edl_b2_avg_m50_v1"),
    ("s123",  f"{ROOT}/seed_123/edl_b2_soft",  f"{ROOT}/seed_123/edl_b2_avg_m50"),
    ("s2027", f"{ROOT}/seed_2027/edl_b2_soft", f"{ROOT}/seed_2027/edl_b2_avg_m50"),
]
CFGS = {"B2": "mus_net/configs/edl_soft_label.yaml", "AEDL": "mus_net/configs/edl_averaging_soft_m50.yaml"}


def main() -> None:
    """Run 3-seed x 5-fold benchmark + seed-averaged patient bootstrap for MUS-Net."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cp, mp = Path(f"{ROOT}/lidc_full_v2/lidc_packed_cache_25d.npz"), Path(f"{ROOT}/lidc_full_v2/lidc_multi_annotator_cache.npz")
    base_cfg = yaml.safe_load(Path(CFGS["B2"]).read_text(encoding="utf-8"))
    base_cfg["dataset"]["data_directory"] = str(cp.parent)
    fold_idx = get_filtered_fold_val_indices(cp, base_cfg)
    with np.load(cp) as c, np.load(mp) as m:
        n_anns, pids_c, ann_m = c["num_annotators"], c["patient_ids"], center_crop_64(m["annotator_masks"], 64)

    ds = LndbZeroShotDataset(Path(f"{ROOT}/lndb_v1/lndb_packed_cache_25d.npz"))
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    y_all = (np.array([ds.ann_m[i, :n].sum(axis=0) / float(n) for i, n in enumerate(ds.n_anns)], dtype=np.float32) >= 0.5).astype(np.uint8)
    keep = np.sqrt(4.0 * y_all.sum(axis=(1, 2)) / np.pi) <= (30.0 / 0.7)
    y_cons, gt_lndb, pids_l = y_all[keep], compute_union_roi_mask(ds.ann_m[keep], ds.n_anns[keep], 3), list(ds.pids[keep])

    keys = ("B2", "AEDL")
    lidc_all, lndb_all = {k: [] for k in keys}, {k: [] for k in keys}
    p_lidc = {m: {k: [] for k in keys} for m in METRICS}
    p_lndb = {m: {k: [] for k in keys} for m in METRICS}
    for stag, b_dir, a_dir in SEEDS:
        print(f"\n=== Seed {stag} ===")
        dirs = {"B2": b_dir, "AEDL": a_dir}
        rl, pml = eval_pair_lidc_seed(dirs, CFGS, keys, cp, ann_m, n_anns, pids_c, fold_idx, dev)
        rx, pmx = eval_pair_lndb_seed(dirs, CFGS, keys, loader, y_cons, gt_lndb, pids_l, keep, dev)
        for k in keys:
            lidc_all[k].append(rl[k]); lndb_all[k].append(rx[k])
            for m in METRICS: p_lidc[m][k].append(pml[m][k]); p_lndb[m][k].append(pmx[m][k])
            print(f"  LIDC {stag} {k:<4} | DSC={rl[k]['dsc']:.2f} | GT-Tot={rl[k]['gt_tot']:.5f} | GT-Epi={rl[k]['gt_epi']:.5f} | SP-Tot={rl[k]['sp_tot']:.5f} | Err10={rl[k]['err10']:.2f}% | Col={rl[k]['col']:.1f}%")
            print(f"  LNDb {stag} {k:<4} | DSC={rx[k]['dsc']:.2f} | GT-Tot={rx[k]['gt_tot']:.5f} | GT-Epi={rx[k]['gt_epi']:.5f} | SP-Tot={rx[k]['sp_tot']:.5f} | SP-Epi={rx[k]['sp_epi']:.5f} | Err10={rx[k]['err10']:.2f}%")

    print("\n=== MUS-Net 3-Seed Summary (Mean +/- Std across seeds 42, 123, 2027) ===")
    for dom, store in [("LIDC-IDRI", lidc_all), ("LNDb <=30mm", lndb_all)]:
        for k in keys:
            ms = {m: f"{np.mean([r[m] for r in store[k]]):.5f}+/-{np.std([r[m] for r in store[k]], ddof=1):.5f}" for m in METRICS}
            dsc_s = f"{np.mean([r['dsc'] for r in store[k]]):.2f}+/-{np.std([r['dsc'] for r in store[k]], ddof=1):.2f}"
            e10_s = f"{np.mean([r['err10'] for r in store[k]]):.2f}+/-{np.std([r['err10'] for r in store[k]], ddof=1):.2f}%"
            print(f"  {dom:<11} {k:<4} | DSC={dsc_s} | GT-Tot={ms['gt_tot']} | GT-Epi={ms['gt_epi']} | SP-Tot={ms['sp_tot']} | SP-Epi={ms['sp_epi']} | Err10={e10_s}")

    for dom, pm_all in [("LIDC 3-Seed-Avg", p_lidc), ("LNDb 3-Seed-Avg", p_lndb)]:
        for m in METRICS:
            run_patient_bootstrap_and_holm({"B2": average_patient_maps(pm_all[m]["B2"]), "AEDL": average_patient_maps(pm_all[m]["AEDL"])}, "AEDL", ["B2"], f"{dom} {m}")


if __name__ == "__main__": main()
