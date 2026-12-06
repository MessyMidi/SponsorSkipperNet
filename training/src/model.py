"""SponsorSkipperNet V1 & V2: Multi-scale 1D Temporal U-Net + Conformer + ActionFormer localization.

V2 Architecture (4.0 Hz / 0.25s native resolution):
  - Inputs: 4Hz SenseVoice embeddings `[B, T, 512]`, 4Hz local acoustic cues `[B, T, 8]`,
    temporal position `[B, T, 3]`, and float mask `[B, T]`.
  - Computes dynamic multi-horizon semantic cosine jumps & norm cues inside ONNX.
  - 1D Temporal U-Net (`4 Hz -> 2 Hz -> 1 Hz -> 2 Hz -> 4 Hz`): keeps O(T^2) RoPE Conformer
    strictly at 1.0 Hz for fast WebGPU inference while predicting frame, boundary, and
    ActionFormer `(d_left, d_right)` distance offsets at crisp 4.0 Hz (0.25s) resolution.
  - 100% standard ONNX opset-17 ops (no complex tensors, no Resize/ConvTranspose1d quirks).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CATEGORIES: tuple[str, ...] = ("sponsor", "selfpromo", "interaction", "intro", "outro")
CATEGORY_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CATEGORIES)}
NUM_CLASSES = len(CATEGORIES)
ACOUSTIC_DIM = 8
POS_DIM = 3
OFFSET_SCALE_SEC = 10.0


def build_position_features(
    num_steps: int,
    total_duration: float,
    offset_sec: float = 0.0,
    step_sec: float = 0.25,
) -> np.ndarray:
    """Build [T, 3] normalized temporal position features compatible with sliding-window inference.

    Channels:
      0: relative position t / total_duration in [0, 1]
      1: distance from video start min(t / 600, 1.0)
      2: distance from video end min((total_duration - t) / 600, 1.0)
    """
    dur = max(float(total_duration), offset_sec + float(num_steps) * step_sec, 1.0)
    t = offset_sec + (np.arange(num_steps, dtype=np.float32) + 0.5) * step_sec
    rel = np.clip(t / dur, 0.0, 1.0)
    from_start = np.clip(t / 600.0, 0.0, 1.0)
    from_end = np.clip((dur - t) / 600.0, 0.0, 1.0)
    return np.stack([rel, from_start, from_end], axis=-1).astype(np.float32)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """ONNX-safe 1D Rotary Positional Embedding using pure float sin/cos ops."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype)[None, None, :, :]
        sin = emb.sin().to(dtype)[None, None, :, :]
        return cos, sin


class LocalConvBlock(nn.Module):
    """Depthwise-separable dilated 1D Conv block with SiLU GLU gating for sharp transition cues."""

    def __init__(self, d_model: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.norm = nn.LayerNorm(d_model)
        self.dwconv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=d_model,
        )
        self.pwconv1 = nn.Linear(d_model, d_model * 2)
        self.pwconv2 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) * mask.unsqueeze(-1)
        h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
        u, v = self.pwconv1(h).chunk(2, dim=-1)
        h = u * F.silu(v)
        h = self.dropout(self.pwconv2(h))
        return (x + h) * mask.unsqueeze(-1)


class Downsample1D(nn.Module):
    """Exact ceil(T / 2) stride-2 temporal downsampling block."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(x) * mask.unsqueeze(-1)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        mask_down = mask[:, ::2]
        return h * mask_down.unsqueeze(-1), mask_down


def upsample_2x_to_len(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """ONNX opset-17 safe 2x nearest upsample sliced to exact `target_len` (works for any T >= 1)."""
    bsz, seq_len, dim = x.shape
    up = x.unsqueeze(2).repeat(1, 1, 2, 1).reshape(bsz, seq_len * 2, dim)
    return up[:, :target_len, :]


def compute_semantic_jumps(feats: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 1-step (0.25s) and 4-step (1.0s) cosine transition strength in pure ONNX ops."""
    h = F.normalize(feats, p=2.0, dim=-1, eps=1e-6)
    first = h[:, :1, :]

    prev1 = torch.cat([first, h], dim=1)[:, :-1, :]
    jump1 = (1.0 - (h * prev1).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)

    prev4 = torch.cat([first.repeat(1, 4, 1), h], dim=1)[:, :-4, :]
    jump4 = (1.0 - (h * prev4).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)

    m = mask.unsqueeze(-1)
    return jump1 * m, jump4 * m


def compute_multi_horizon_cues(feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute 5 ONNX opset-17 safe multi-horizon pure-audio self-similarity & norm cues `[B, T, 5]`.

    Channels:
      0: jump1         0.25s cosine transition (instant speech/BGM cut)
      1: jump4         1.0s  cosine transition (sentence switch)
      2: jump16        4.0s  cosine transition (topic/section boundary)
      3: global_dev    cosine distance from masked video mean embedding (pure-audio off-topic cue)
      4: feat_norm_rel relative log L2 norm vs video mean (studio ad-read vs ambient content cue)
    """
    h = F.normalize(feats, p=2.0, dim=-1, eps=1e-6)
    first = h[:, :1, :]
    m = mask.unsqueeze(-1)
    denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)

    prev1 = torch.cat([first, h], dim=1)[:, :-1, :]
    jump1 = (1.0 - (h * prev1).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)

    prev4 = torch.cat([first.repeat(1, 4, 1), h], dim=1)[:, :-4, :]
    jump4 = (1.0 - (h * prev4).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)

    prev16 = torch.cat([first.repeat(1, 16, 1), h], dim=1)[:, :-16, :]
    jump16 = (1.0 - (h * prev16).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)

    vid_mean = F.normalize((h * m).sum(dim=1, keepdim=True) / denom, p=2.0, dim=-1, eps=1e-6)
    global_dev = (1.0 - (h * vid_mean).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)

    l2_norm = torch.sqrt((feats * feats).sum(dim=-1, keepdim=True).clamp(min=1e-12))
    log_norm = torch.log1p(l2_norm)
    mean_log_norm = (log_norm * m).sum(dim=1, keepdim=True) / denom
    feat_norm_rel = (log_norm - mean_log_norm).clamp(-3.0, 3.0)

    return torch.cat([jump1, jump4, jump16, global_dev, feat_norm_rel], dim=-1) * m


class DropPath(nn.Module):
    """Stochastic depth per sample (exact no-op during eval & ONNX export)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rnd = x.new_empty(shape).bernoulli_(keep)
        return x * (rnd / keep)


class ConformerConvModule(nn.Module):
    """ONNX-safe LayerNorm Conformer depthwise convolution module for 1.0 Hz phrase modeling."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        h = self.norm1(x) * m
        u, v = self.pw1(h).chunk(2, dim=-1)
        h = (u * F.silu(v)) * m
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.norm2(h))
        return self.dropout(self.pw2(h)) * m


class RoPETransformerBlock(nn.Module):
    """Pre-norm RoPE Transformer (or Conformer when `use_conv=True`) encoder layer."""

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        ffn_mult: int = 4,
        dropout: float = 0.15,
        use_conv: bool = False,
        conv_kernel: int = 15,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

        self.conv_mod = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout) if use_conv else None

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        if not torch.onnx.is_in_onnx_export():
            attn_mask = mask[:, None, None, :].to(dtype=torch.bool)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            key_pad_bias = (1.0 - mask[:, None, None, :]) * (-1e4)
            attn_scores = attn_scores + key_pad_bias
            attn_weights = torch.softmax(attn_scores, dim=-1)
            attn_weights = self.attn_drop(attn_weights)
            out = torch.matmul(attn_weights, v)

        out = out.transpose(1, 2).reshape(bsz, seq_len, d_model)
        m = mask.unsqueeze(-1)
        x = (x + self.drop_path(self.proj_drop(self.out_proj(out)))) * m
        if self.conv_mod is not None:
            x = (x + self.drop_path(self.conv_mod(x, mask))) * m
        x = (x + self.drop_path(self.ffn(self.norm2(x)))) * m
        return x


class SponsorSkipperNet(nn.Module):
    """V1 baseline 1Hz temporal localization model (retained for checkpoint compatibility)."""

    def __init__(
        self,
        in_dim: int = 512,
        pos_dim: int = 3,
        d_model: int = 256,
        nhead: int = 8,
        num_transformer_layers: int = 4,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.pos_dim = pos_dim
        self.d_model = d_model
        self.num_classes = num_classes

        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim + pos_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.local_blocks = nn.ModuleList(
            [
                LocalConvBlock(d_model, kernel_size=7, dilation=1, dropout=dropout),
                LocalConvBlock(d_model, kernel_size=7, dilation=2, dropout=dropout),
                LocalConvBlock(d_model, kernel_size=7, dilation=4, dropout=dropout),
            ]
        )

        self.rope = RotaryEmbedding(d_model // nhead)
        self.transformer_blocks = nn.ModuleList(
            [
                RoPETransformerBlock(d_model, nhead=nhead, ffn_mult=4, dropout=dropout)
                for _ in range(num_transformer_layers)
            ]
        )

        self.fuse_norm = nn.LayerNorm(d_model * 2)
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.frame_head = nn.Linear(d_model, num_classes)
        self.boundary_head = nn.Linear(d_model, num_classes * 2)
        self.pool_attn = nn.Linear(d_model, num_classes)
        self.video_head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        feats: torch.Tensor,
        pos_feats: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([self.in_norm(feats), pos_feats], dim=-1)
        x = self.in_proj(x) * mask.unsqueeze(-1)

        local_h = x
        for block in self.local_blocks:
            local_h = block(local_h, mask)

        cos, sin = self.rope(local_h.shape[1], local_h.device, local_h.dtype)
        global_h = local_h
        for tblock in self.transformer_blocks:
            global_h = tblock(global_h, cos, sin, mask)

        fused = self.fuse_proj(self.fuse_norm(torch.cat([local_h, global_h], dim=-1)))
        fused = fused * mask.unsqueeze(-1)

        frame_logits = self.frame_head(fused)
        boundary_logits = self.boundary_head(fused).reshape(
            fused.shape[0], fused.shape[1], self.num_classes, 2
        )

        attn_logits = self.pool_attn(fused) + (1.0 - mask.unsqueeze(-1)) * (-1e4)
        attn_weights = torch.softmax(attn_logits, dim=1)
        pooled = torch.einsum("btc,btd->bcd", attn_weights, fused)
        video_logits = (pooled * self.video_head.weight.unsqueeze(0)).sum(dim=-1) + self.video_head.bias

        return frame_logits, boundary_logits, video_logits


class SponsorSkipperNetV2(nn.Module):
    """V2 4.0 Hz Multi-Scale 1D Temporal U-Net + Conformer + ActionFormer Offset Network.

    Runs local boundary convolutions at 4 Hz (0.25s) and 2 Hz (0.50s), performs global
    RoPE Conformer reasoning strictly at 1.0 Hz, and decodes back to 4.0 Hz with skip
    connections to predict:
      - frame_logits:    [B, T, C]
      - boundary_logits: [B, T, C, 2]  (start, end)
      - offset_preds:    [B, T, C, 2]  (d_left_sec, d_right_sec > 0)
      - video_logits:    [B, C]
    """

    def __init__(
        self,
        in_dim: int = 512,
        acoustic_dim: int = ACOUSTIC_DIM,
        pos_dim: int = POS_DIM,
        d_model: int = 384,
        nhead: int = 8,
        num_transformer_layers: int = 6,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.15,
        multi_horizon: bool = True,
        use_conformer: bool = True,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.acoustic_dim = acoustic_dim
        self.pos_dim = pos_dim
        self.d_model = d_model
        self.num_classes = num_classes
        self.multi_horizon = bool(multi_horizon)
        self.use_conformer = bool(use_conformer)
        cue_dim = 5 if self.multi_horizon else 2
        aux_in_dim = acoustic_dim + pos_dim + cue_dim
        aux_hidden = 64

        self.feat_norm = nn.LayerNorm(in_dim)
        self.feat_proj = nn.Linear(in_dim, d_model)

        self.aux_norm = nn.LayerNorm(aux_in_dim)
        self.aux_proj = nn.Sequential(
            nn.Linear(aux_in_dim, aux_hidden),
            nn.GELU(),
            nn.Linear(aux_hidden, aux_hidden),
            nn.GELU(),
        )

        self.stem_proj = nn.Sequential(
            nn.Linear(d_model + aux_hidden, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Stage 1: 4.0 Hz (0.25s) crisp local transition encoder
        self.enc4_blocks = nn.ModuleList(
            [
                LocalConvBlock(d_model, kernel_size=7, dilation=1, dropout=dropout),
                LocalConvBlock(d_model, kernel_size=7, dilation=2, dropout=dropout),
            ]
        )
        self.down4_to_2 = Downsample1D(d_model)

        # Stage 2: 2.0 Hz (0.50s) mid-scale encoder
        self.enc2_blocks = nn.ModuleList(
            [
                LocalConvBlock(d_model, kernel_size=7, dilation=1, dropout=dropout),
                LocalConvBlock(d_model, kernel_size=7, dilation=2, dropout=dropout),
            ]
        )
        self.down2_to_1 = Downsample1D(d_model)

        # Stage 3: 1.0 Hz bottleneck local + global RoPE Transformer / Conformer
        self.enc1_local = nn.ModuleList(
            [
                LocalConvBlock(d_model, kernel_size=7, dilation=2, dropout=dropout),
                LocalConvBlock(d_model, kernel_size=7, dilation=4, dropout=dropout),
            ]
        )
        self.rope = RotaryEmbedding(d_model // nhead)
        dp_rates = [
            drop_path * (i / max(1, num_transformer_layers - 1)) for i in range(num_transformer_layers)
        ]
        self.transformer_blocks = nn.ModuleList(
            [
                RoPETransformerBlock(
                    d_model,
                    nhead=nhead,
                    ffn_mult=4,
                    dropout=dropout,
                    use_conv=self.use_conformer,
                    conv_kernel=15,
                    drop_path=dp_rates[i],
                )
                for i in range(num_transformer_layers)
            ]
        )
        self.bot_fuse_norm = nn.LayerNorm(d_model * 2)
        self.bot_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Stage 4: U-Net Decoder (1 Hz -> 2 Hz -> 4 Hz)
        self.dec2_norm = nn.LayerNorm(d_model * 2)
        self.dec2_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dec2_conv = LocalConvBlock(d_model, kernel_size=5, dilation=1, dropout=dropout)

        self.dec4_norm = nn.LayerNorm(d_model * 2)
        self.dec4_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dec4_conv = LocalConvBlock(d_model, kernel_size=5, dilation=1, dropout=dropout)

        # Multi-task 4.0 Hz heads
        self.frame_head = nn.Linear(d_model, num_classes)
        self.boundary_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_classes * 2),
        )
        self.offset_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_classes * 2),
        )
        nn.init.constant_(self.offset_head[-1].bias, 1.5)

        # Global video/window presence head (runs on 1.0 Hz bottleneck)
        self.pool_attn = nn.Linear(d_model, num_classes)
        self.video_head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        feats: torch.Tensor,
        acoustic_feats: torch.Tensor,
        pos_feats: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.multi_horizon:
            cues = compute_multi_horizon_cues(feats, mask)
            aux = torch.cat([acoustic_feats, cues, pos_feats], dim=-1)
        else:
            jump1, jump4 = compute_semantic_jumps(feats, mask)
            aux = torch.cat([acoustic_feats, jump1, jump4, pos_feats], dim=-1)
        h_feat = self.feat_proj(self.feat_norm(feats))
        h_aux = self.aux_proj(self.aux_norm(aux))
        x = self.stem_proj(torch.cat([h_feat, h_aux], dim=-1)) * mask.unsqueeze(-1)

        # 4 Hz encoder
        s4 = x
        for blk in self.enc4_blocks:
            s4 = blk(s4, mask)

        # 2 Hz encoder
        h2, mask2 = self.down4_to_2(s4, mask)
        s2 = h2
        for blk in self.enc2_blocks:
            s2 = blk(s2, mask2)

        # 1 Hz bottleneck
        h1, mask1 = self.down2_to_1(s2, mask2)
        local1 = h1
        for blk in self.enc1_local:
            local1 = blk(local1, mask1)

        cos, sin = self.rope(local1.shape[1], local1.device, local1.dtype)
        global1 = local1
        for tblk in self.transformer_blocks:
            global1 = tblk(global1, cos, sin, mask1)

        bot1 = self.bot_fuse(self.bot_fuse_norm(torch.cat([local1, global1], dim=-1))) * mask1.unsqueeze(-1)

        # 1 Hz -> 2 Hz decoder
        up2 = upsample_2x_to_len(bot1, s2.shape[1])
        dec2 = self.dec2_proj(self.dec2_norm(torch.cat([up2, s2], dim=-1))) * mask2.unsqueeze(-1)
        dec2 = self.dec2_conv(dec2, mask2)

        # 2 Hz -> 4 Hz decoder
        up4 = upsample_2x_to_len(dec2, s4.shape[1])
        dec4 = self.dec4_proj(self.dec4_norm(torch.cat([up4, s4], dim=-1))) * mask.unsqueeze(-1)
        dec4 = self.dec4_conv(dec4, mask)

        bsz, t_len, _ = dec4.shape
        frame_logits = self.frame_head(dec4)
        boundary_logits = self.boundary_head(dec4).reshape(bsz, t_len, self.num_classes, 2)
        offset_raw = self.offset_head(dec4).reshape(bsz, t_len, self.num_classes, 2)
        offset_preds = F.softplus(offset_raw) * OFFSET_SCALE_SEC

        attn_logits = self.pool_attn(bot1) + (1.0 - mask1.unsqueeze(-1)) * (-1e4)
        attn_weights = torch.softmax(attn_logits, dim=1)
        pooled = torch.einsum("btc,btd->bcd", attn_weights, bot1)
        video_logits = (pooled * self.video_head.weight.unsqueeze(0)).sum(dim=-1) + self.video_head.bias

        return frame_logits, boundary_logits, offset_preds, video_logits


def _weighted_median_np(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    if values.size == 1:
        return float(values[0])
    order = np.argsort(values)
    v_s = values[order]
    w_s = np.maximum(weights[order], 1e-6)
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    idx = min(idx, v_s.size - 1)
    return float(v_s[idx])


def _centroid_peak_time(
    b_probs: np.ndarray,
    peak_idx: int,
    step_sec: float,
    offset_sec: float,
    floor: float = 0.12,
) -> float:
    """Compute sub-step continuous boundary timestamp via local probability-weighted centroid."""
    t_len = b_probs.shape[0]
    radius = max(1, int(round(0.5 / step_sec)))
    lo = max(0, peak_idx - radius)
    hi = min(t_len, peak_idx + radius + 1)
    weights = np.maximum(0.0, b_probs[lo:hi] - floor)
    w_sum = float(weights.sum())
    if w_sum <= 1e-6:
        return offset_sec + (float(peak_idx) + 0.5) * step_sec
    indices = np.arange(lo, hi, dtype=np.float64)
    center_idx = float(np.sum(indices * weights) / w_sum)
    return offset_sec + (center_idx + 0.5) * step_sec


def decode_segments_from_probs(
    frame_probs: np.ndarray,
    boundary_probs: np.ndarray | None,
    video_probs: np.ndarray | None,
    step_sec: float = 0.25,
    offset_sec: float = 0.0,
    thresholds: dict[str, float] | None = None,
    video_gate: float = 0.25,
    merge_gap_sec: float = 2.5,
    offset_preds: np.ndarray | None = None,
    categories: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Decode continuous skip segments from model probability arrays (1:1 parity with TypeScript)."""
    t_len = frame_probs.shape[0]
    if t_len == 0:
        return []

    default_thresh = {
        "sponsor": 0.55,
        "selfpromo": 0.55,
        "interaction": 0.55,
        "intro": 0.55,
        "outro": 0.55,
    }
    if thresholds:
        default_thresh.update(thresholds)

    min_dur_map = {
        "sponsor": 6.0,
        "selfpromo": 5.0,
        "interaction": 3.0,
        "intro": 3.0,
        "outro": 3.0,
    }

    is_high_res = step_sec <= 0.5 + 1e-6
    lo_ratio_start = 0.80 if (is_high_res or offset_preds is not None) else 0.65
    lo_ratio_end = 0.68 if (is_high_res or offset_preds is not None) else 0.65
    win_start_sec = offset_sec
    win_end_sec = offset_sec + t_len * step_sec

    results: list[dict[str, Any]] = []

    allowed_cats = set(categories) if categories is not None else None
    for c_idx, cat in enumerate(CATEGORIES):
        if allowed_cats is not None and cat not in allowed_cats:
            continue
        hi_th = default_thresh.get(cat, 0.55)
        lo_th_start = hi_th * lo_ratio_start
        lo_th_end = hi_th * lo_ratio_end
        lo_th = lo_th_end
        min_dur = min_dur_map.get(cat, 4.0)

        if video_probs is not None and float(video_probs[c_idx]) < min(video_gate, hi_th * 0.5):
            continue

        probs = frame_probs[:, c_idx]
        if t_len >= 3:
            kernel = (
                np.array([0.2, 0.6, 0.2], dtype=np.float32)
                if is_high_res
                else np.array([0.25, 0.5, 0.25], dtype=np.float32)
            )
            smooth = np.convolve(probs, kernel, mode="same")
        else:
            smooth = probs

        hi_indices = np.flatnonzero(smooth >= hi_th)
        if hi_indices.size == 0:
            continue
        raw_spans: list[list[int]] = []
        last_e = -1
        for idx_val in hi_indices:
            i = int(idx_val)
            if i <= last_e:
                continue
            s = i
            while s > 0 and smooth[s - 1] >= lo_th_start:
                s -= 1
            e = i
            while e + 1 < t_len and smooth[e + 1] >= lo_th_end:
                e += 1
            if raw_spans and s <= raw_spans[-1][1] + 1:
                raw_spans[-1][1] = max(raw_spans[-1][1], e)
            else:
                raw_spans.append([s, e])
            last_e = e

        b_start_col = boundary_probs[:, c_idx, 0] if boundary_probs is not None else None
        b_end_col = boundary_probs[:, c_idx, 1] if boundary_probs is not None else None

        split_spans: list[list[int]] = []
        min_steps = max(2, int(round(min_dur / step_sec)))
        pair_gap_steps = max(1, int(round(3.0 / step_sec)))
        for s, e in raw_spans:
            if b_start_col is not None and b_end_col is not None and (e - s + 1) >= (min_steps * 2 + 2):
                cur_s = s
                scan = s + min_steps
                while scan <= e - min_steps:
                    if b_end_col[scan] >= 0.45:
                        nb0 = max(cur_s + 1, scan - 2)
                        nb1 = min(e, scan + 3)
                        if b_end_col[scan] >= float(np.max(b_end_col[nb0:nb1])) - 1e-6:
                            ks0 = scan + 1
                            ks1 = min(e - min_steps + 1, scan + pair_gap_steps + 1)
                            if ks1 > ks0:
                                rel_best = int(np.argmax(b_start_col[ks0:ks1]))
                                k_start = ks0 + rel_best
                                if b_start_col[k_start] >= 0.45:
                                    valley = float(np.min(smooth[scan : k_start + 1]))
                                    strong_pair = (b_end_col[scan] >= 0.65 and b_start_col[k_start] >= 0.65)
                                    if valley < hi_th * 0.95 or strong_pair:
                                        split_spans.append([cur_s, scan])
                                        cur_s = k_start
                                        scan = cur_s + min_steps
                                        continue
                    scan += 1
                split_spans.append([cur_s, e])
            else:
                split_spans.append([s, e])

        merged_spans: list[list[int]] = []
        gap_steps = int(round(merge_gap_sec / step_sec))
        for s, e in split_spans:
            if merged_spans and s - merged_spans[-1][1] - 1 <= gap_steps:
                prev_e = merged_spans[-1][1]
                blocked_by_boundary = False
                if b_start_col is not None and b_end_col is not None:
                    has_end = float(np.max(b_end_col[max(0, prev_e - 1) : min(t_len, s + 1)])) >= 0.50
                    has_start = float(np.max(b_start_col[max(0, prev_e) : min(t_len, s + 2)])) >= 0.50
                    blocked_by_boundary = has_end and has_start
                if not blocked_by_boundary:
                    merged_spans[-1][1] = e
                    continue
            merged_spans.append([s, e])

        for s, e in merged_spans:
            raw_start = offset_sec + float(s) * step_sec
            raw_end = offset_sec + float(e + 1) * step_sec

            t_b_start: float | None = None
            peak_s_val = 0.0
            t_b_end: float | None = None
            peak_e_val = 0.0

            if b_start_col is not None and b_end_col is not None:
                s_back = int(round(4.0 / step_sec))
                s_fwd = int(round((10.0 if is_high_res else 6.0) / step_sec))
                min_guard = max(1, int(round(2.0 / step_sec)))
                w_s0 = max(0, s - s_back)
                w_s1 = min(t_len, min(e - min_guard + 1, s + s_fwd + 1))
                if w_s1 > w_s0:
                    peak_s = w_s0 + int(np.argmax(b_start_col[w_s0:w_s1]))
                    peak_s_val = float(b_start_col[peak_s])
                    if peak_s_val >= 0.25:
                        t_b_start = _centroid_peak_time(b_start_col, peak_s, step_sec, offset_sec)

                e_back = int(round((8.0 if is_high_res else 5.0) / step_sec))
                e_fwd = int(round(5.0 / step_sec))
                w_e0 = max(0, max(s + min_guard, e - e_back))
                w_e1 = min(t_len, e + e_fwd + 1)
                if w_e1 > w_e0:
                    peak_e = w_e0 + int(np.argmax(b_end_col[w_e0:w_e1]))
                    peak_e_val = float(b_end_col[peak_e])
                    if peak_e_val >= 0.25:
                        t_b_end = _centroid_peak_time(b_end_col, peak_e, step_sec, offset_sec)

            t_off_start: float | None = None
            t_off_end: float | None = None
            if offset_preds is not None:
                span_probs = probs[s : e + 1]
                conf_mask = span_probs >= max(lo_th, hi_th * 0.85)
                if not np.any(conf_mask):
                    conf_mask = np.ones_like(span_probs, dtype=bool)
                rel_idx = np.nonzero(conf_mask)[0] + s
                centers = offset_sec + (rel_idx.astype(np.float64) + 0.5) * step_sec
                d_left = offset_preds[rel_idx, c_idx, 0].astype(np.float64)
                d_right = offset_preds[rel_idx, c_idx, 1].astype(np.float64)
                w_votes = probs[rel_idx].astype(np.float64)
                t_off_start = _weighted_median_np(centers - d_left, w_votes)
                t_off_end = _weighted_median_np(centers + d_right, w_votes)

            if t_b_start is not None:
                if peak_s_val >= 0.45:
                    if t_off_start is not None and abs(t_b_start - t_off_start) <= 6.0:
                        start_sec = 0.70 * t_b_start + 0.30 * t_off_start
                    else:
                        start_sec = t_b_start
                else:
                    if t_off_start is not None and abs(t_b_start - t_off_start) <= 10.0:
                        start_sec = 0.55 * t_b_start + 0.45 * t_off_start
                    else:
                        start_sec = t_b_start
            elif t_off_start is not None:
                clamped_off = float(np.clip(t_off_start, raw_start - 5.0, raw_end - min_dur))
                start_sec = 0.65 * clamped_off + 0.35 * raw_start
            else:
                start_sec = raw_start

            if t_b_end is not None:
                if peak_e_val >= 0.45:
                    if t_off_end is not None and abs(t_b_end - t_off_end) <= 6.0:
                        end_sec = 0.70 * t_b_end + 0.30 * t_off_end
                    else:
                        end_sec = t_b_end
                else:
                    if t_off_end is not None and abs(t_b_end - t_off_end) <= 10.0:
                        end_sec = 0.55 * t_b_end + 0.45 * t_off_end
                    else:
                        end_sec = t_b_end
            elif t_off_end is not None:
                clamped_off = float(np.clip(t_off_end, start_sec + min_dur, raw_end + 5.0))
                end_sec = 0.65 * clamped_off + 0.35 * raw_end
            else:
                end_sec = raw_end

            start_sec = max(win_start_sec, min(start_sec, win_end_sec))
            end_sec = max(start_sec, min(end_sec, win_end_sec))
            if end_sec - start_sec < min_dur:
                continue

            slice_s = max(0, int(math.floor((start_sec - offset_sec) / step_sec)))
            slice_e = min(t_len, max(slice_s + 1, int(math.ceil((end_sec - offset_sec) / step_sec))))
            conf = float(np.mean(probs[slice_s:slice_e]))
            if video_probs is not None:
                conf = float(0.75 * conf + 0.25 * float(video_probs[c_idx]))

            results.append(
                {
                    "category": cat,
                    "start": round(start_sec, 2),
                    "end": round(end_sec, 2),
                    "confidence": round(conf, 4),
                }
            )

    results.sort(key=lambda x: (x["start"], x["end"]))
    return results
