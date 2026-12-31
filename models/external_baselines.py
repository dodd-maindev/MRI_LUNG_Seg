"""External segmentation and uncertainty baselines: MC-Dropout U-Net and Attention U-Net."""

from typing import Dict
import torch, torch.nn as nn, torch.nn.functional as F
from mus_net.models.unet_blocks import ConvolutionalBlock


class AdditiveAttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018) gating encoder skips via decoder context."""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int) -> None:
        """Initialize linear projections and sigmoid attention mask head."""
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.w_x = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Compute spatial attention coefficients and modulate encoder skip features."""
        return skip * self.psi(F.relu(self.w_g(gate) + self.w_x(skip), inplace=True))


class MCDropoutUNet(nn.Module):
    """4-stage U-Net with spatial MC-Dropout (Gal & Ghahramani, 2016) for epistemic uncertainty."""

    def __init__(self, in_channels: int = 4, base_channels: int = 32, dropout_rate: float = 0.25) -> None:
        """Initialize 4-stage U-Net with Dropout2d in deep encoder, bottleneck, and decoder."""
        super().__init__()
        c = base_channels
        self.pool = nn.MaxPool2d(2)
        self.e1, self.e2 = ConvolutionalBlock(in_channels, c), ConvolutionalBlock(c, c * 2)
        self.e3, self.e4 = ConvolutionalBlock(c * 2, c * 4), ConvolutionalBlock(c * 4, c * 8)
        self.bottleneck = ConvolutionalBlock(c * 8, c * 16)
        self.drop_e3, self.drop_e4 = nn.Dropout2d(dropout_rate), nn.Dropout2d(dropout_rate)
        self.drop_b = nn.Dropout2d(dropout_rate)
        self.drop_d4, self.drop_d3 = nn.Dropout2d(dropout_rate), nn.Dropout2d(dropout_rate)
        self.u4, self.d4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2), ConvolutionalBlock(c * 16, c * 8)
        self.u3, self.d3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2), ConvolutionalBlock(c * 8, c * 4)
        self.u2, self.d2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2), ConvolutionalBlock(c * 4, c * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2), ConvolutionalBlock(c * 2, c)
        self.head = nn.Conv2d(c, 1, kernel_size=1)

    def enable_mc_dropout(self) -> None:
        """Keep BatchNorm in eval mode while enabling Dropout2d for stochastic MC inference."""
        self.eval()
        for mod in self.modules():
            if isinstance(mod, nn.Dropout2d): mod.train()

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run single forward pass on 2.5D Lung CT tensor and return sigmoid probabilities."""
        s1 = self.e1(inputs["lung"]); s2 = self.e2(self.pool(s1))
        s3 = self.drop_e3(self.e3(self.pool(s2))); s4 = self.drop_e4(self.e4(self.pool(s3)))
        b = self.drop_b(self.bottleneck(self.pool(s4)))
        x = self.drop_d4(self.d4(torch.cat([self.u4(b), s4], dim=1)))
        x = self.drop_d3(self.d3(torch.cat([self.u3(x), s3], dim=1)))
        x = self.d2(torch.cat([self.u2(x), s2], dim=1))
        x = self.d1(torch.cat([self.u1(x), s1], dim=1))
        return {"final_prediction": torch.sigmoid(self.head(x))}

    @torch.no_grad()
    def predict_mc(self, inputs: Dict[str, torch.Tensor], num_samples: int = 10) -> Dict[str, torch.Tensor]:
        """Run T stochastic MC-Dropout passes to estimate mean prob, total entropy, and epistemic MI."""
        self.enable_mc_dropout()
        samples = torch.stack([self.forward(inputs)["final_prediction"] for _ in range(num_samples)], dim=0)
        p_bar, p_s = samples.mean(dim=0).clamp(1e-6, 1.0 - 1e-6), samples.clamp(1e-6, 1.0 - 1e-6)
        h_total = -(p_bar * torch.log(p_bar) + (1.0 - p_bar) * torch.log(1.0 - p_bar))
        h_alea = -(p_s * torch.log(p_s) + (1.0 - p_s) * torch.log(1.0 - p_s)).mean(dim=0)
        return {"mean_prob": p_bar, "total_entropy": h_total, "epistemic": (h_total - h_alea).clamp(min=0.0)}


class AttentionUNetBaseline(nn.Module):
    """4-stage Attention U-Net (Oktay et al., 2018) with additive skip attention gates."""

    def __init__(self, in_channels: int = 4, base_channels: int = 32) -> None:
        """Initialize 4-stage encoder-decoder and additive attention gates on all skips."""
        super().__init__()
        c = base_channels
        self.pool = nn.MaxPool2d(2)
        self.e1, self.e2 = ConvolutionalBlock(in_channels, c), ConvolutionalBlock(c, c * 2)
        self.e3, self.e4 = ConvolutionalBlock(c * 2, c * 4), ConvolutionalBlock(c * 4, c * 8)
        self.bottleneck = ConvolutionalBlock(c * 8, c * 16)
        self.u4, self.g4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2), AdditiveAttentionGate(c * 8, c * 8, c * 4)
        self.u3, self.g3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2), AdditiveAttentionGate(c * 4, c * 4, c * 2)
        self.u2, self.g2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2), AdditiveAttentionGate(c * 2, c * 2, c)
        self.u1, self.g1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2), AdditiveAttentionGate(c, c, max(c // 2, 8))
        self.d4, self.d3 = ConvolutionalBlock(c * 16, c * 8), ConvolutionalBlock(c * 8, c * 4)
        self.d2, self.d1 = ConvolutionalBlock(c * 4, c * 2), ConvolutionalBlock(c * 2, c)
        self.head = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run single-pass Attention U-Net forward pass on 2.5D Lung CT tensor."""
        s1 = self.e1(inputs["lung"]); s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2)); s4 = self.e4(self.pool(s3)); b = self.bottleneck(self.pool(s4))
        u4 = self.u4(b); x = self.d4(torch.cat([u4, self.g4(u4, s4)], dim=1))
        u3 = self.u3(x); x = self.d3(torch.cat([u3, self.g3(u3, s3)], dim=1))
        u2 = self.u2(x); x = self.d2(torch.cat([u2, self.g2(u2, s2)], dim=1))
        u1 = self.u1(x); x = self.d1(torch.cat([u1, self.g1(u1, s1)], dim=1))
        return {"final_prediction": torch.sigmoid(self.head(x))}