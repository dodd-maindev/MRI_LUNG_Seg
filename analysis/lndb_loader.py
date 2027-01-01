"""Dataset loader and single-checkpoint inference helper for zero-shot LNDb evaluation."""

from pathlib import Path
from typing import Dict, Tuple
import numpy as np, scipy.ndimage as ndi, torch
from torch.utils.data import DataLoader, Dataset
from mus_net.data.windowing import ComputedTomographyWindowTransformer
from mus_net.train import build_network_from_config
from mus_net.utils.uncertainty_decomposition import decompose_beta_uncertainty


class LndbZeroShotDataset(Dataset):
    """Delivers 2.5D + Dual-FOV multi-window tensors from packed LNDb cache."""

    def __init__(self, npz_path: Path) -> None:
        """Load packed LNDb HU patches and initialize LIDC-identical windowing."""
        d = np.load(npz_path)
        self.hu, self.prev, self.nxt = d["hu_patches"], d["prev_hu"], d["next_hu"]
        self.ann_m, self.n_anns, self.pids = d["annotator_masks"], d["num_annotators"], d["patient_ids"]
        self.tf = ComputedTomographyWindowTransformer()

    def __len__(self) -> int: return len(self.hu)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        """Construct 4-channel (z-1, z, z+1, wide-FOV) windows matching LIDC preprocessing."""
        h0, hp, hn = self.hu[i].astype(np.float32), self.prev[i].astype(np.float32), self.nxt[i].astype(np.float32)
        wide = ndi.zoom(h0, 0.5, order=1).astype(np.float32)
        stack = np.stack([hp[32:96, 32:96], h0[32:96, 32:96], hn[32:96, 32:96], wide], axis=0)
        w = self.tf.transform(stack)
        return {k: torch.from_numpy(w[k]).float() for k in ("raw", "lung", "medias")}


@torch.no_grad()
def infer_single_ckpt(
    cfg: dict, ckpt: Path, loader: DataLoader, dev: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run one LIDC checkpoint on LNDb and return (probs, total_entropy, epistemic_or_None)."""
    model = build_network_from_config(cfg).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev)["model_state_dict"], strict=False)
    model.eval()
    is_edl = bool(cfg.get("ablation", {}).get("use_evidential", False))
    is_mc, mc_t = hasattr(model, "predict_mc"), int(cfg["model"].get("mc_samples", 10))
    probs, tot_l, epi_l = [], [], []
    for batch in loader:
        b_in = {k: batch[k].to(dev) for k in ("raw", "lung", "medias")}
        if is_mc:
            mc = model.predict_mc(b_in, num_samples=mc_t)
            probs.append(mc["mean_prob"][:, 0].cpu().numpy())
            tot_l.append(mc["total_entropy"][:, 0].cpu().numpy())
            epi_l.append(mc["epistemic"][:, 0].cpu().numpy())
            continue
        out = model(b_in); p_b = out["final_prediction"][:, 0].cpu().numpy(); probs.append(p_b)
        if is_edl and out.get("final_evidence") is not None:
            dec = decompose_beta_uncertainty(out["final_evidence"][0][:, 0], out["final_evidence"][1][:, 0])
            epi_l.append(dec["epistemic"].cpu().numpy())
            tot_l.append((dec["aleatoric"] + dec["epistemic"]).cpu().numpy())
        else:
            p_c = np.clip(p_b, 1e-6, 1.0 - 1e-6)
            tot_l.append(-(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c)))
    return np.concatenate(probs), np.concatenate(tot_l), (np.concatenate(epi_l) if epi_l else None)
