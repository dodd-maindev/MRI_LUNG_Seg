"""Evidential Subjective Logic & Multi-Window Belief Fusion (Dempster, Cumulative, Averaging, Cautious)."""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

Opinion = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class EvidentialProjectionHead(nn.Module):
    """Maps feature maps to non-negative Beta evidence (e+, e-) and Subjective Opinion."""

    def __init__(self, in_channels: int, max_evidence: float = 50.0) -> None:
        """Initialize 1x1 evidence projection layer and upper evidence bound."""
        super().__init__()
        self.evidence_conv = nn.Conv2d(in_channels, 2, kernel_size=1)
        self.max_evidence = max_evidence

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Opinion]:
        """Compute Beta parameters (alpha, beta) and Opinion (b+, b-, u)."""
        evidence = torch.clamp(F.softplus(self.evidence_conv(features)), max=self.max_evidence)
        e_pos, e_neg = evidence[:, 0:1], evidence[:, 1:2]
        alpha, beta = e_pos + 1.0, e_neg + 1.0
        strength = alpha + beta
        return alpha, beta, (e_pos / strength, e_neg / strength, 2.0 / strength)


def combine_two_opinions(op1: Opinion, op2: Opinion) -> Tuple[Opinion, torch.Tensor]:
    """Combine two binary Subjective Logic opinions via closed-form Dempster-Shafer rule."""
    b1_p, b1_n, u1 = op1
    b2_p, b2_n, u2 = op2
    conflict = b1_p * b2_n + b1_n * b2_p
    norm = torch.clamp(1.0 - conflict, min=1e-6)
    b_p = (b1_p * b2_p + b1_p * u2 + b2_p * u1) / norm
    b_n = (b1_n * b2_n + b1_n * u2 + b2_n * u1) / norm
    u = torch.clamp((u1 * u2) / norm, min=1e-5, max=1.0)
    return (b_p, b_n, u), conflict


def opinion_to_beta_and_prob(opinion: Opinion) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover Beta parameters (alpha, beta) and expected probability p = b+ + 0.5*u."""
    b_p, b_n, u = opinion
    strength = 2.0 / torch.clamp(u, min=1e-5)
    return b_p * strength + 1.0, b_n * strength + 1.0, torch.clamp(b_p + 0.5 * u, 1e-6, 1.0 - 1e-6)


def _aggregate_evidence(opinions: List[Opinion], mode: str) -> Opinion:
    """Aggregate binary opinions in evidence space: mean (averaging), amax (cautious), sum (cumulative)."""
    ep = torch.stack([b_p * (2.0 / torch.clamp(u, min=1e-5)) for b_p, _, u in opinions], dim=0)
    en = torch.stack([b_n * (2.0 / torch.clamp(u, min=1e-5)) for _, b_n, u in opinions], dim=0)
    if mode == "averaging": e_pos, e_neg = ep.mean(dim=0), en.mean(dim=0)
    elif mode == "cautious": e_pos, e_neg = ep.amax(dim=0), en.amax(dim=0)
    else: e_pos, e_neg = ep.sum(dim=0), en.sum(dim=0)
    strength = e_pos + e_neg + 2.0
    return e_pos / strength, e_neg / strength, 2.0 / strength


def average_opinions(opinions: List[Opinion]) -> Opinion:
    """Combine dependent opinions via Jøsang's Averaging Belief Fusion."""
    return _aggregate_evidence(opinions, "averaging")


def cautious_opinions(opinions: List[Opinion]) -> Opinion:
    """Combine dependent binary opinions via Denœux's idempotent cautious rule (max evidence)."""
    return _aggregate_evidence(opinions, "cautious")


def cumulative_opinions(opinions: List[Opinion]) -> Opinion:
    """Combine independent binary opinions via Jøsang's Cumulative Belief Fusion (sum evidence)."""
    return _aggregate_evidence(opinions, "cumulative")


class DempsterShaferWindowFusion(nn.Module):
    """Parameter-free evidential multi-window fusion (dempster, cumulative, averaging, cautious)."""

    def __init__(self, active_branches: List[str], fusion_mode: str = "dempster") -> None:
        """Store active branch ordering and belief fusion mode."""
        super().__init__()
        self.active_branches, self.fusion_mode = active_branches, fusion_mode

    def fuse_final(self, head_opinion: Opinion, multi_window_opinion: Opinion) -> Opinion:
        """Fuse head and multi-window opinions using the configured belief fusion rule."""
        if self.fusion_mode in ("averaging", "cautious", "cumulative"):
            return _aggregate_evidence([head_opinion, multi_window_opinion], self.fusion_mode)
        return combine_two_opinions(head_opinion, multi_window_opinion)[0]

    def forward(
        self, y_features: List[torch.Tensor], f_features: List[torch.Tensor], opinions: Dict[str, Opinion],
    ) -> Tuple[torch.Tensor, Opinion, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """Fuse branch opinions and modulate features by normalized epistemic confidence."""
        ops = [opinions[b] for b in self.active_branches]
        if self.fusion_mode in ("averaging", "cautious", "cumulative"):
            fused_op = _aggregate_evidence(ops, self.fusion_mode)
        else:
            fused_op = ops[0]
            for op in ops[1:]: fused_op, _ = combine_two_opinions(fused_op, op)
        conflict_lm = combine_two_opinions(opinions["lung"], opinions["medias"])[1] if ("lung" in opinions and "medias" in opinions) else None
        confidences = [torch.clamp(1.0 - opinions[b][2], min=0.0) + 1e-4 for b in self.active_branches]
        weights = [c / sum(confidences) for c in confidences]
        return torch.cat([y * (1.0 + w) for y, w in zip(y_features, weights)] + [f * (1.0 + w) for f, w in zip(f_features, weights)], dim=1), fused_op, {b: w for b, w in zip(self.active_branches, weights)}, conflict_lm
