#!/usr/bin/env python3
"""PyTorch contact-map architectures for RNA-SHIFT: 2D-CNN, BiLSTM, and Transformer."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def seq_to_pair_features(x: torch.Tensor) -> torch.Tensor:
    """Convert one-hot (B, L, 4) to symmetric pairwise features (B, 16, L, L)."""
    # Outer product of one-hot vectors: x_i (4) x x_j (4) -> 16 channels
    return torch.einsum("bic,bjd->bijd", x, x).permute(0, 3, 1, 2).contiguous() if False else (
        x.unsqueeze(2).unsqueeze(4) * x.unsqueeze(1).unsqueeze(3)
    ).view(x.size(0), x.size(1), x.size(1), 16).permute(0, 3, 1, 2).contiguous()

class ResBlock2D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))

class PairwiseHead(nn.Module):
    """Lightweight 2D ResNet head converting (B, C, L, L) to symmetric logits (B, L, L)."""
    def __init__(self, in_ch: int, hidden: int = 64, n_blocks: int = 4):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_ch, hidden, 1), nn.GELU())
        self.blocks = nn.ModuleList([ResBlock2D(hidden, dilation=2 ** (i % 3)) for i in range(n_blocks)])
        self.out = nn.Conv2d(hidden, 1, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.proj(z)
        for blk in self.blocks:
            z = blk(z)
        logits = self.out(z).squeeze(1)
        return 0.5 * (logits + logits.transpose(1, 2))  # Enforce symmetry

class RNACNN2D(nn.Module):
    """Model 2: Pure 2D Residual CNN over pairwise nucleotide outer products."""
    def __init__(self, hidden: int = 64, n_blocks: int = 8):
        super().__init__()
        self.head = PairwiseHead(in_ch=16, hidden=hidden, n_blocks=n_blocks)

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        return self.head(seq_to_pair_features(x_oh))

class RNABiLSTM(nn.Module):
    """Model 3: Bidirectional LSTM encoder -> pairwise outer-concat + 2D ResNet head."""
    def __init__(self, hidden_1d: int = 128, n_layers: int = 3, hidden_2d: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=4, hidden_size=hidden_1d, num_layers=n_layers,
            batch_first=True, bidirectional=True, dropout=0.15 if n_layers > 1 else 0.0
        )
        self.proj = nn.Linear(hidden_1d * 2, 32)
        self.head = PairwiseHead(in_ch=32 * 2 + 16, hidden=hidden_2d, n_blocks=4)

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x_oh)              # (B, L, 2*H)
        h = self.proj(h)                    # (B, L, 32)
        B, L, C = h.shape
        hi = h.unsqueeze(2).expand(B, L, L, C)
        hj = h.unsqueeze(1).expand(B, L, L, C)
        z = torch.cat([hi, hj], dim=-1).permute(0, 3, 1, 2)
        z = torch.cat([z, seq_to_pair_features(x_oh)], dim=1)
        return self.head(z)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]

class RNATransformer(nn.Module):
    """Model 4: Transformer Encoder -> pairwise outer-concat + 2D ResNet head."""
    def __init__(self, d_model: int = 128, nhead: int = 8, num_layers: int = 4, hidden_2d: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(4, d_model)
        self.pos = PositionalEncoding(d_model, max_len=512)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.proj = nn.Linear(d_model, 32)
        self.head = PairwiseHead(in_ch=32 * 2 + 16, hidden=hidden_2d, n_blocks=4)

    def forward(self, x_oh: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.pos(self.in_proj(x_oh))
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        h = self.proj(h)
        B, L, C = h.shape
        hi = h.unsqueeze(2).expand(B, L, L, C)
        hj = h.unsqueeze(1).expand(B, L, L, C)
        z = torch.cat([hi, hj], dim=-1).permute(0, 3, 1, 2)
        z = torch.cat([z, seq_to_pair_features(x_oh)], dim=1)
        return self.head(z)

def build_model(arch: str) -> nn.Module:
    if arch == "cnn":
        return RNACNN2D(hidden=64, n_blocks=8)
    if arch == "bilstm":
        return RNABiLSTM(hidden_1d=128, n_layers=3, hidden_2d=64)
    if arch == "transformer":
        return RNATransformer(d_model=128, nhead=8, num_layers=4, hidden_2d=64)
    raise ValueError(f"Unknown architecture: {arch}")
