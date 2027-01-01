"""Fold inference and model registries for Tier-1 zero-training diagnostics."""

from pathlib import Path
from typing import Tuple
import numpy as np, torch
from mus_net.data.data_factory import prepare_fold_dataloaders
from mus_net.train import build_network_from_config
from mus_net.utils.uncertainty_decomposition import decompose_beta_uncertainty

CORE_MODELS = [
    ("Attn U-Net",   "mus_net/configs/attention_unet.yaml",         "/content/drive/MyDrive/AEDL_Research/attention_unet_soft_v1"),
    ("MC-Drop UNet", "mus_net/configs/mc_dropout_unet.yaml",        "/content/drive/MyDrive/AEDL_Research/mc_dropout_unet_soft_v1"),
    ("Non-EDL Soft", "mus_net/configs/amu_net_soft.yaml",           "/content/drive/MyDrive/AEDL_Research/non_edl_soft_v1"),
    ("EDL B2",       "mus_net/configs/edl_soft_label.yaml",         "/content/drive/MyDrive/AEDL_Research/edl_b2_soft_v1"),
    ("AEDL M=50",    "mus_net/configs/edl_averaging_soft_m50.yaml", "/content/drive/MyDrive/AEDL_Research/edl_b2_avg_m50_v1"),
]

SWAP_MODELS = [
    ("B2->Avg (Swap)",    "mus_net/configs/edl_soft_label.yaml",         "/content/drive/MyDrive/AEDL_Research/edl_b2_soft_v1",    "averaging"),
    ("AEDL->Demp (Swap)", "mus_net/configs/edl_averaging_soft_m50.yaml", "/content/drive/MyDrive/AEDL_Research/edl_b2_avg_m50_v1", "dempster"),
]


@torch.no_grad()
def infer_fold(
    cfg: dict, ckpt: Path, fold: int, dev: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Run fold inference returning (probs, total_ent, epistemic_or_None, median_S_final)."""
    model = build_network_from_config(cfg).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev)["model_state_dict"], strict=False)
    model.eval()
    _, val_loader = prepare_fold_dataloaders(cfg, fold)
    probs, tot_l, epi_l, s_l = [], [], [], []
    is_edl = bool(cfg.get("ablation", {}).get("use_evidential", False))
    is_mc = hasattr(model, "predict_mc")
    mc_t = int(cfg["model"].get("mc_samples", 10))
    for batch in val_loader:
        b_in = {k: batch[k].to(dev) for k in ["raw", "lung", "medias"]}
        if is_mc:
            mc = model.predict_mc(b_in, num_samples=mc_t)
            probs.append(mc["mean_prob"][:, 0].cpu().numpy())
            tot_l.append(mc["total_entropy"][:, 0].cpu().numpy())
            epi_l.append(mc["epistemic"][:, 0].cpu().numpy())
            continue
        out = model(b_in)
        p_b = out["final_prediction"][:, 0].cpu().numpy()
        probs.append(p_b)
        if is_edl and out.get("final_evidence") is not None:
            a, b = out["final_evidence"][0][:, 0], out["final_evidence"][1][:, 0]
            dec = decompose_beta_uncertainty(a, b)
            epi_l.append(dec["epistemic"].cpu().numpy())
            tot_l.append((dec["aleatoric"] + dec["epistemic"]).cpu().numpy())
            s_l.append((a + b).cpu().numpy())
        else:
            p_c = np.clip(p_b, 1e-6, 1.0 - 1e-6)
            tot_l.append(-(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c)))
    med_s = float(np.median(np.concatenate(s_l))) if s_l else float("nan")
    return np.concatenate(probs), np.concatenate(tot_l), (np.concatenate(epi_l) if epi_l else None), med_s
