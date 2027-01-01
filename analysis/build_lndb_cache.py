"""Build compact 2.5D + Dual-FOV multi-rater LNDb cache matching LIDC-IDRI format."""

import glob, os, shutil, subprocess, time
from collections import defaultdict
from pathlib import Path
from typing import List
import numpy as np, scipy.ndimage as ndi, SimpleITK as sitk

SAVE_DIR = Path("/content/drive/MyDrive/AEDL_Research/lndb_v1")
TMP_CT = Path("/tmp/lndb/ct_stream")
TMP_MASKS = Path("/tmp/lndb/masks")


def crop_128(arr: np.ndarray, cy: int, cx: int, pad_mode: str = "edge") -> np.ndarray:
    """Pad 2D array by 64px and extract 128x128 patch centered at (cy, cx)."""
    padded = np.pad(arr, 64, mode=pad_mode)
    return padded[cy : cy + 128, cx : cx + 128]


def process_ct_folder(
    ct_files: List[str], scan_rads: dict, min_area: int,
    hu_l: list, prev_l: list, next_l: list, ann_l: list, nann_l: list, pid_l: list,
) -> int:
    """Extract 2.5D multi-rater nodule slices from a batch of extracted LNDb .mhd scans."""
    added = 0
    for ctf in sorted(ct_files):
        sid = Path(ctf).stem
        if sid not in scan_rads or len(scan_rads[sid]) < 2:
            continue
        img = sitk.ReadImage(ctf)
        arr = sitk.GetArrayFromImage(img).astype(np.float32)
        dz = float(img.GetSpacing()[2])
        z_step = max(1, int(round(1.25 / max(dz, 0.25))))
        rad_vols = [(sitk.GetArrayFromImage(sitk.ReadImage(mf)) > 0) for mf in sorted(scan_rads[sid])]
        union3d = np.logical_or.reduce(rad_vols)
        labeled, n_comp = ndi.label(union3d)
        for cid in range(1, n_comp + 1):
            comp = labeled == cid
            rads_present = [rv for rv in rad_vols if np.any(rv & comp)]
            n_r = len(rads_present)
            if n_r < 2: continue
            for z in np.where(comp.any(axis=(1, 2)))[0]:
                ys, xs = np.where(comp[z])
                cy, cx = int(round(ys.mean())), int(round(xs.mean()))
                m64 = np.zeros((4, 64, 64), dtype=np.uint8)
                for r_i, rv in enumerate(rads_present[:4]):
                    m64[r_i] = crop_128((rv[z] & comp[z]).astype(np.uint8), cy, cx, "constant")[32:96, 32:96]
                cons_area = int((m64[:n_r].sum(axis=0) >= (n_r / 2.0)).sum())
                if cons_area < min_area or m64[0].sum() == 0: continue
                zp, zn = max(0, z - z_step), min(arr.shape[0] - 1, z + z_step)
                hu_l.append(crop_128(arr[z], cy, cx).astype(np.float16))
                prev_l.append(crop_128(arr[zp], cy, cx).astype(np.float16))
                next_l.append(crop_128(arr[zn], cy, cx).astype(np.float16))
                ann_l.append(m64); nann_l.append(n_r); pid_l.append(sid); added += 1
    return added


def main() -> None:
    """Stream data0..data5.rar from Zenodo, pack multi-rater LNDb cache, and save to Drive."""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    if not TMP_MASKS.exists():
        subprocess.run(["unrar", "x", "-o+", "-idq", str(SAVE_DIR / "masks.rar"), f"{TMP_MASKS}/"], check=True)
    scan_rads = defaultdict(list)
    for mf in sorted(glob.glob(f"{TMP_MASKS}/**/*.mhd", recursive=True)):
        scan_rads[Path(mf).name.split("_")[0]].append(mf)

    hu_l, prev_l, next_l, ann_l, nann_l, pid_l = [], [], [], [], [], []
    for k in range(6):
        fn = f"data{k}.rar"
        rar_path = Path(f"/tmp/lndb/{fn}")
        if k == 0 and Path("/tmp/lndb/ct").exists() and glob.glob("/tmp/lndb/ct/**/*.mhd", recursive=True):
            ct_dir = Path("/tmp/lndb/ct")
        else:
            if not rar_path.exists() or rar_path.stat().st_size < 10_000_000:
                print(f"Downloading {fn}...", flush=True)
                url = f"https://zenodo.org/records/8309612/files/{fn}?download=1"
                subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "5", url, "-o", str(rar_path)], check=True)
                time.sleep(3)
            if TMP_CT.exists(): shutil.rmtree(TMP_CT)
            TMP_CT.mkdir(parents=True, exist_ok=True)
            subprocess.run(["unrar", "x", "-o+", "-idq", str(rar_path), f"{TMP_CT}/"], check=True)
            ct_dir = TMP_CT
        ct_files = glob.glob(f"{ct_dir}/**/*.mhd", recursive=True)
        n_add = process_ct_folder(ct_files, scan_rads, 100, hu_l, prev_l, next_l, ann_l, nann_l, pid_l)
        print(f"Processed {fn}: {len(ct_files)} CTs -> +{n_add} multi-rater slices (total={len(hu_l)})", flush=True)
        if rar_path.exists(): rar_path.unlink()
        if ct_dir.exists(): shutil.rmtree(ct_dir)

    out_path = SAVE_DIR / "lndb_packed_cache_25d.npz"
    np.savez_compressed(
        out_path, hu_patches=np.stack(hu_l), prev_hu=np.stack(prev_l), next_hu=np.stack(next_l),
        annotator_masks=np.stack(ann_l), num_annotators=np.array(nann_l, dtype=np.int32),
        patient_ids=np.array(pid_l),
    )
    print(f"\nSaved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) | slices={len(hu_l)} | unique_patients={len(set(pid_l))}")


if __name__ == "__main__": main()
