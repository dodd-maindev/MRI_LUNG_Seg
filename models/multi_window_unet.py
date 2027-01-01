"""Lightweight 3-Branch Standard U-Net with Evidential Fusion (Dempster vs. Averaging)."""

from typing import Dict, List
import torch, torch.nn as nn
from mus_net.models.evidential_fusion import (
    DempsterShaferWindowFusion, EvidentialProjectionHead, opinion_to_beta_and_prob,
)
from mus_net.models.unet_blocks import ConvolutionalBlock


class SimpleUNetBranch(nn.Module):
    """Standard 4-stage U-Net branch (no ASPP, UIM, FFM, or handcrafted filters)."""

    def __init__(self, in_channels: int = 4, base_channels: int = 24) -> None:
        """Initialize 4-stage encoder-decoder returning full-resolution feature maps."""
        super().__init__()
        c = base_channels
        self.pool = nn.MaxPool2d(2)
        self.e1, self.e2 = ConvolutionalBlock(in_channels, c), ConvolutionalBlock(c, c * 2)
        self.e3, self.e4 = ConvolutionalBlock(c * 2, c * 4), ConvolutionalBlock(c * 4, c * 8)
        self.bot = ConvolutionalBlock(c * 8, c * 16)
        self.u4, self.d4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2), ConvolutionalBlock(c * 16, c * 8)
        self.u3, self.d3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2), ConvolutionalBlock(c * 8, c * 4)
        self.u2, self.d2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2), ConvolutionalBlock(c * 4, c * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2), ConvolutionalBlock(c * 2, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode and decode a single CT window tensor to C-channel spatial features."""
        s1 = self.e1(x); s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2)); s4 = self.e4(self.pool(s3))
        b = self.bot(self.pool(s4))
        x = self.d4(torch.cat([self.u4(b), s4], dim=1))
        x = self.d3(torch.cat([self.u3(x), s3], dim=1))
        x = self.d2(torch.cat([self.u2(x), s2], dim=1))
        return self.d1(torch.cat([self.u1(x), s1], dim=1))


class MultiWindowEvidentialUNet(nn.Module):
    """3-Branch Standard U-Net testing Dempster vs. Jøsang Averaging outside MUS-Net."""

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 24,
        fusion_mode: str = "dempster",
        max_evidence: float = 50.0,
    ) -> None:
        """Initialize 3 parallel U-Net branches, Beta heads, and evidential fusion."""
        super().__init__()
        self.branch_names: List[str] = ["lung", "medias", "raw"]
        self.branches = nn.ModuleDict({b: SimpleUNetBranch(in_channels, base_channels) for b in self.branch_names})
        self.edl_heads = nn.ModuleDict({b: EvidentialProjectionHead(base_channels, max_evidence) for b in self.branch_names})
        self.fusion = DempsterShaferWindowFusion(self.branch_names, fusion_mode=fusion_mode)
        self.head_conv = ConvolutionalBlock(base_channels * 3, base_channels)
        self.head_edl = EvidentialProjectionHead(base_channels, max_evidence)

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, object]:
        """Run 3-window U-Net branches and fuse opinions via Dempster or Evidence Averaging."""
        feats, opinions, br_ev, br_pred = [], {}, {}, {}
        for b in self.branch_names:
            f_b = self.branches[b](inputs[b])
            a_b, bt_b, op_b = self.edl_heads[b](f_b)
            feats.append(f_b); opinions[b] = op_b
            br_ev[b] = (a_b, bt_b)
            br_pred[b] = a_b / (a_b + bt_b)
        _, mw_op, w_dict, conflict_lm = self.fusion(feats, feats, opinions)
        mod_feats = [f * (1.0 + w_dict[b]) for f, b in zip(feats, self.branch_names)]
        head_f = self.head_conv(torch.cat(mod_feats, dim=1))
        _, _, head_op = self.head_edl(head_f)
        final_op = self.fusion.fuse_final(head_op, mw_op)
        fa, fb, fp = opinion_to_beta_and_prob(final_op)
        return {
            "final_prediction": fp,
            "final_evidence": (fa, fb),
            "branch_evidences": br_ev,
            "branch_predictions": br_pred,
            "conflict_map": conflict_lm,
        }
