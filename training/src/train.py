"""Train SponsorSkipperNet V2 (4.0 Hz 1D Temporal U-Net + Conformer + ActionFormer Offsets).

Reads a platform-neutral JSONL manifest (`video_id`, `creator_id`, `duration`, `segments`)
and corresponding `<video_id>.npz` SenseVoice + acoustic feature files.

Training recipe:
  - Strict creator-disjoint GroupSplit (zero creator overlap between train & validation)
  - Creator-balanced length-bucketed batch sampler (caps prolific creators per epoch)
  - Quality Focal Loss (|y - p|^gamma * BCE) + branchless OHEM hard-negative mining
  - Per-Sample Soft 1D Dice loss + ActionFormer 1D DIoU + log1p Smooth-L1 offset loss
  - Ad-Splice CutMix augmentation + Q4-quantization-scale Gaussian feature noise + SpecAugment
  - Exponential Moving Average (EMA) + top-K validation checkpointing for Model Soup

Usage:
    python -m src.train --manifest data/dataset.jsonl --features-dir data/features_4hz --out-dir checkpoints
"""

from __future__ import annotations

import argparse
import collections
import copy
import datetime as dt
import gc
import hashlib
import json
import math
import os
import queue
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table
from torch.utils.data import DataLoader, Dataset, Sampler

from src.dataset_schema import load_jsonl_manifest, resolve_feature_path
from src.metrics import (
    ValVideoPrediction,
    build_training_targets,
    compute_full_validation_report,
)
from src.model import (
    ACOUSTIC_DIM,
    CATEGORIES,
    NUM_CLASSES,
    POS_DIM,
    SponsorSkipperNetV2,
    build_position_features,
)

console = Console()


@dataclass
class FeatureSample:
    video_key: str
    stratum: str
    creator_id: str
    duration: float
    feat_path: Path
    segments: list[dict[str, Any]]


def deterministic_group_is_val(group_key: str, val_ratio: float = 0.15, seed: int = 42) -> bool:
    h = hashlib.md5(f"{seed}:{group_key}".encode("utf-8")).hexdigest()
    val = int(h[:8], 16) / 0xFFFFFFFF
    return val < val_ratio


def load_ready_samples(
    manifest_path: Path,
    features_dir: Path,
) -> tuple[list[FeatureSample], dict[str, int]]:
    records, mstats = load_jsonl_manifest(manifest_path, drop_bogus_segments=True)
    samples: list[FeatureSample] = []
    missing_feats = 0

    for rec in records:
        feat_path = resolve_feature_path(features_dir, rec.video_id)
        if not feat_path.exists():
            missing_feats += 1
            continue
        samples.append(
            FeatureSample(
                video_key=rec.video_id,
                stratum=rec.stratum,
                creator_id=rec.creator_id,
                duration=rec.duration,
                feat_path=feat_path,
                segments=rec.segments,
            )
        )

    stats = {
        **mstats,
        "missing_features": missing_feats,
        "ready_samples": len(samples),
    }
    return samples, stats


def probe_feature_step_sec(sample: FeatureSample) -> tuple[float, int, int]:
    with np.load(sample.feat_path) as data:
        step_sec = float(data["step_sec"]) if "step_sec" in data else 0.25
        in_dim = int(data["feats"].shape[1])
        ac_dim = int(data["acoustic"].shape[1]) if "acoustic" in data else ACOUSTIC_DIM
    return step_sec, in_dim, ac_dim


class SponsorFeatureDatasetV2(Dataset):
    def __init__(
        self,
        samples: list[FeatureSample],
        is_train: bool,
        step_sec: float = 0.25,
        max_window_sec: int = 1200,
        min_crop_sec: int = 60,
        boundary_sigma: float = 0.65,
        cache_in_ram: bool = True,
        max_ram_cache_gb: float = 12.0,
        splice_prob: float = 0.0,
    ) -> None:
        self.samples = samples
        self.is_train = is_train
        self.step_sec = float(step_sec)
        self.hz = 1.0 / self.step_sec
        self.max_window_steps = int(round(max_window_sec * self.hz))
        self.min_crop_steps = int(round(min_crop_sec * self.hz))
        self.boundary_sigma = float(boundary_sigma)
        self.cache_in_ram = cache_in_ram
        self.splice_prob = float(splice_prob) if is_train else 0.0
        self._ram_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._donor_pools: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {
            "sponsor_short": [],
            "sponsor_reg": [],
            "selfpromo": [],
            "interaction": [],
        }

        if cache_in_ram and max_ram_cache_gb > 0:
            max_mb = max_ram_cache_gb * 1024.0
            total_mb = 0.0
            cached_n = 0
            order = list(samples)
            if is_train:
                rng = random.Random(12345)
                rng.shuffle(order)
            for s in order:
                f_arr, a_arr = self._read_feat_pair(s.feat_path)
                item_mb = (f_arr.nbytes + a_arr.nbytes) / (1024 * 1024)
                if total_mb + item_mb > max_mb and cached_n > 0:
                    break
                self._ram_cache[s.video_key] = (f_arr, a_arr)
                total_mb += item_mb
                cached_n += 1

        if self.is_train and self.splice_prob > 0.0 and self._ram_cache:
            self._build_donor_bank()

    def _build_donor_bank(self) -> None:
        caps = {"sponsor_short": 450, "sponsor_reg": 450, "selfpromo": 250, "interaction": 250}
        rng = random.Random(54321)
        cand = list(self.samples)
        rng.shuffle(cand)
        for s in cand:
            pair = self._ram_cache.get(s.video_key)
            if pair is None or not s.segments:
                continue
            f_arr, a_arr = pair
            t_tot = f_arr.shape[0]
            for seg in s.segments:
                cat = seg.get("category", "")
                if cat not in ("sponsor", "selfpromo", "interaction"):
                    continue
                seg_s = float(seg["start"])
                seg_e = float(seg["end"])
                dur = seg_e - seg_s
                if dur < 4.5 or dur > 90.0:
                    continue
                pool_key = ("sponsor_short" if dur < 22.0 else "sponsor_reg") if cat == "sponsor" else cat
                if len(self._donor_pools[pool_key]) >= caps[pool_key]:
                    continue
                i0 = max(0, int(round(seg_s * self.hz)))
                i1 = min(t_tot, int(round(seg_e * self.hz)))
                if i1 - i0 < max(12, int(round(4.0 * self.hz))):
                    continue
                f_sl = np.ascontiguousarray(f_arr[i0:i1], dtype=np.float16)
                a_sl = np.ascontiguousarray(a_arr[i0:i1], dtype=np.float16)
                self._donor_pools[pool_key].append((cat, f_sl, a_sl))

    def _maybe_apply_ad_splice(
        self,
        sample: FeatureSample,
        feats_fp16: np.ndarray,
        ac_fp16: np.ndarray,
        offset_steps: int,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        t_len = feats_fp16.shape[0]
        if t_len < int(round(35.0 * self.hz)):
            return feats_fp16, ac_fp16, sample.segments
        if any(seg.get("category") in ("sponsor", "selfpromo") for seg in sample.segments):
            return feats_fp16, ac_fp16, sample.segments

        r = random.random()
        if r < 0.38:
            pool_key = "sponsor_short"
        elif r < 0.65:
            pool_key = "sponsor_reg"
        elif r < 0.85:
            pool_key = "selfpromo"
        else:
            pool_key = "interaction"
        pool = (
            self._donor_pools.get(pool_key)
            or self._donor_pools.get("sponsor_reg")
            or self._donor_pools.get("sponsor_short")
            or []
        )
        if not pool:
            return feats_fp16, ac_fp16, sample.segments

        cat, d_feat, d_ac = random.choice(pool)
        seg_steps = d_feat.shape[0]
        max_allowed = int(t_len * 0.48)
        if seg_steps > max_allowed or (t_len - seg_steps) < int(round(14.0 * self.hz)):
            return feats_fp16, ac_fp16, sample.segments

        margin = max(int(round(4.0 * self.hz)), int(t_len * 0.08))
        hi_ins = t_len - seg_steps - margin
        if hi_ins <= margin:
            return feats_fp16, ac_fp16, sample.segments

        ins_idx = -1
        for _ in range(6):
            cand = random.randint(margin, hi_ins)
            cand_s = (offset_steps + cand) * self.step_sec
            cand_e = (offset_steps + cand + seg_steps) * self.step_sec
            overlaps = any(
                not (cand_e + 2.0 <= float(g["start"]) or cand_s - 2.0 >= float(g["end"]))
                for g in sample.segments
            )
            if not overlaps:
                ins_idx = cand
                break
        if ins_idx < 0:
            return feats_fp16, ac_fp16, sample.segments

        out_f = feats_fp16.astype(np.float32, copy=True)
        out_a = ac_fp16.astype(np.float32, copy=True)
        df = d_feat.astype(np.float32, copy=True)
        da = d_ac.astype(np.float32, copy=True)

        host_rms = float(np.mean(out_a[max(0, ins_idx - 16) : min(t_len, ins_idx + seg_steps + 16), 0]))
        donor_rms = float(np.mean(da[:, 0]))
        da[:, 0] = np.clip(da[:, 0] + 0.55 * (host_rms - donor_rms), -2.0, 2.0)

        fade = min(2, seg_steps // 4)
        if fade >= 1:
            alpha = np.linspace(0.25, 0.75, fade, dtype=np.float32)[:, None]
            df[:fade] = alpha * df[:fade] + (1.0 - alpha) * out_f[ins_idx : ins_idx + fade]
            da[:fade] = alpha * da[:fade] + (1.0 - alpha) * out_a[ins_idx : ins_idx + fade]
            df[-fade:] = (1.0 - alpha) * df[-fade:] + alpha * out_f[ins_idx + seg_steps - fade : ins_idx + seg_steps]
            da[-fade:] = (1.0 - alpha) * da[-fade:] + alpha * out_a[ins_idx + seg_steps - fade : ins_idx + seg_steps]

        out_f[ins_idx : ins_idx + seg_steps] = df
        out_a[ins_idx : ins_idx + seg_steps] = da

        syn_seg = {
            "category": cat,
            "start": round((offset_steps + ins_idx) * self.step_sec, 3),
            "end": round((offset_steps + ins_idx + seg_steps) * self.step_sec, 3),
            "votes": 2,
            "locked": 0,
            "support": 2,
        }
        return out_f.astype(np.float16), out_a.astype(np.float16), list(sample.segments) + [syn_seg]

    @staticmethod
    def _read_feat_pair(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with np.load(path) as data:
            feats = np.asarray(data["feats"], dtype=np.float16)
            if "acoustic" in data:
                ac = np.asarray(data["acoustic"], dtype=np.float16)
            else:
                ac = np.zeros((feats.shape[0], ACOUSTIC_DIM), dtype=np.float16)
        if ac.shape[0] != feats.shape[0]:
            n = min(feats.shape[0], ac.shape[0])
            feats = feats[:n]
            ac = ac[:n]
        return feats, ac

    def get_feat_pair(self, sample: FeatureSample) -> tuple[np.ndarray, np.ndarray]:
        cached = self._ram_cache.get(sample.video_key)
        if cached is not None:
            return cached
        return self._read_feat_pair(sample.feat_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        feats_fp16, ac_fp16 = self.get_feat_pair(sample)

        total_t = feats_fp16.shape[0]
        total_dur = max(sample.duration, float(total_t) * self.step_sec)

        offset_steps = 0
        if self.is_train and total_t > self.max_window_steps:
            if sample.segments and random.random() < 0.70:
                seg = random.choice(sample.segments)
                seg_mid_steps = 0.5 * (float(seg["start"]) + float(seg["end"])) * self.hz
                low = max(0, int(seg_mid_steps - self.max_window_steps * 0.85))
                high = min(total_t - self.max_window_steps, int(seg_mid_steps - self.max_window_steps * 0.15))
                offset_steps = random.randint(min(low, high), max(low, high))
                offset_steps = max(0, min(offset_steps, total_t - self.max_window_steps))
            else:
                offset_steps = random.randint(0, total_t - self.max_window_steps)
            feats_fp16 = feats_fp16[offset_steps : offset_steps + self.max_window_steps]
            ac_fp16 = ac_fp16[offset_steps : offset_steps + self.max_window_steps]
        elif self.is_train and total_t > self.min_crop_steps:
            r_crop = random.random()
            max_crop = min(total_t, self.max_window_steps)
            if r_crop < 0.30:
                crop_len = random.randint(self.min_crop_steps, max_crop)
                offset_steps = 0
                feats_fp16 = feats_fp16[:crop_len]
                ac_fp16 = ac_fp16[:crop_len]
            elif r_crop < 0.48:
                crop_len = random.randint(self.min_crop_steps, max_crop)
                offset_steps = random.randint(0, total_t - crop_len)
                feats_fp16 = feats_fp16[offset_steps : offset_steps + crop_len]
                ac_fp16 = ac_fp16[offset_steps : offset_steps + crop_len]

        eff_segments = sample.segments
        if self.is_train and self.splice_prob > 0.0 and random.random() < self.splice_prob:
            feats_fp16, ac_fp16, eff_segments = self._maybe_apply_ad_splice(
                sample, feats_fp16, ac_fp16, offset_steps
            )

        t_len = feats_fp16.shape[0]
        offset_sec = float(offset_steps) * self.step_sec
        eff_dur = total_dur * random.uniform(0.92, 1.08) if self.is_train else total_dur

        pos_feats = build_position_features(
            t_len, eff_dur, offset_sec=offset_sec, step_sec=self.step_sec
        )
        frame_y, boundary_y, offset_y, offset_mask, quality_w, video_y = build_training_targets(
            t_len,
            eff_segments,
            offset_sec=offset_sec,
            step_sec=self.step_sec,
            boundary_sigma=self.boundary_sigma,
        )

        return {
            "video_key": sample.video_key,
            "stratum": sample.stratum,
            "duration": total_dur,
            "segments": sample.segments,
            "feats": torch.from_numpy(np.ascontiguousarray(feats_fp16, dtype=np.float16)),
            "acoustic": torch.from_numpy(np.ascontiguousarray(ac_fp16, dtype=np.float16)),
            "pos_feats": torch.from_numpy(pos_feats),
            "frame_y": torch.from_numpy(frame_y),
            "boundary_y": torch.from_numpy(boundary_y),
            "offset_y": torch.from_numpy(offset_y),
            "offset_mask": torch.from_numpy(offset_mask),
            "quality_w": torch.from_numpy(quality_w),
            "video_y": torch.from_numpy(video_y),
        }


def collate_variable_length_v2(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_t = max(item["feats"].shape[0] for item in batch)
    bsz = len(batch)
    in_dim = batch[0]["feats"].shape[1]
    ac_dim = batch[0]["acoustic"].shape[1]

    feats = torch.zeros((bsz, max_t, in_dim), dtype=batch[0]["feats"].dtype)
    acoustic = torch.zeros((bsz, max_t, ac_dim), dtype=batch[0]["acoustic"].dtype)
    pos_feats = torch.zeros((bsz, max_t, POS_DIM), dtype=torch.float32)
    mask = torch.zeros((bsz, max_t), dtype=torch.float32)
    frame_y = torch.zeros((bsz, max_t, NUM_CLASSES), dtype=torch.float32)
    boundary_y = torch.zeros((bsz, max_t, NUM_CLASSES, 2), dtype=torch.float32)
    offset_y = torch.zeros((bsz, max_t, NUM_CLASSES, 2), dtype=torch.float32)
    offset_mask = torch.zeros((bsz, max_t, NUM_CLASSES), dtype=torch.float32)
    quality_w = torch.ones((bsz, max_t, NUM_CLASSES), dtype=torch.float32)
    video_y = torch.stack([item["video_y"] for item in batch], dim=0)

    lengths: list[int] = []
    for i, item in enumerate(batch):
        t = item["feats"].shape[0]
        lengths.append(t)
        feats[i, :t] = item["feats"]
        acoustic[i, :t] = item["acoustic"]
        pos_feats[i, :t] = item["pos_feats"]
        mask[i, :t] = 1.0
        frame_y[i, :t] = item["frame_y"]
        boundary_y[i, :t] = item["boundary_y"]
        offset_y[i, :t] = item["offset_y"]
        offset_mask[i, :t] = item["offset_mask"]
        quality_w[i, :t] = item["quality_w"]

    return {
        "feats": feats,
        "acoustic": acoustic,
        "pos_feats": pos_feats,
        "mask": mask,
        "frame_y": frame_y,
        "boundary_y": boundary_y,
        "offset_y": offset_y,
        "offset_mask": offset_mask,
        "quality_w": quality_w,
        "video_y": video_y,
        "lengths": lengths,
        "meta": [
            {
                "video_key": item["video_key"],
                "stratum": item["stratum"],
                "duration": item["duration"],
                "segments": item["segments"],
            }
            for item in batch
        ],
    }


def masked_quality_focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
    channel_weight: torch.Tensor | None = None,
    gamma: float = 2.0,
    peak_threshold: float = 0.5,
    ohem_neg_ratio: float = 0.0,
    ohem_neg_boost: float = 2.5,
) -> torch.Tensor:
    """Exact Quality Focal Loss (|y - p|^gamma * BCE) with optional branchless OHEM mining."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    mod = torch.abs(targets - probs).clamp(min=1e-4) ** gamma
    loss = mod * bce

    if pos_weight is not None:
        is_pos = (targets >= peak_threshold).to(loss.dtype)
        weight = 1.0 + (pos_weight - 1.0) * is_pos
        loss = loss * weight

    if channel_weight is not None:
        loss = loss * channel_weight

    if sample_weight is not None:
        sw = sample_weight
        while sw.ndim < loss.ndim:
            sw = sw.unsqueeze(-1)
        loss = loss * sw

    if ohem_neg_ratio > 0.0 and logits.ndim == 3:
        with torch.no_grad():
            neg_valid = (targets < 0.1) & (mask.unsqueeze(-1) > 0.5)
            neg_scores = torch.where(neg_valid, probs, torch.full_like(probs, -1.0))
            k = min(logits.shape[1], max(4, int(round(logits.shape[1] * ohem_neg_ratio))))
            top_idx = torch.topk(neg_scores, k=k, dim=1).indices
            ohem_w = torch.ones_like(loss)
            ohem_w.scatter_(1, top_idx, ohem_neg_boost)
            ohem_w = torch.where(neg_valid, ohem_w, torch.ones_like(loss))
        loss = loss * ohem_w

    m = mask
    while m.ndim < loss.ndim:
        m = m.unsqueeze(-1)
    denom = m.sum() * (loss.numel() / max(1, m.numel()))
    return (loss * m).sum() / denom.clamp(min=1.0)


def masked_per_sample_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    smooth: float = 2.0,
) -> torch.Tensor:
    """Per-sample positive-class Soft 1D Dice loss."""
    probs = torch.sigmoid(logits)
    m = mask.unsqueeze(-1)
    p = probs * m
    y = targets * m
    y_sum = y.sum(dim=1)
    p_sum = p.sum(dim=1)
    inter = (p * y).sum(dim=1)
    dice = 1.0 - (2.0 * inter + smooth) / (p_sum + y_sum + smooth)
    pos_valid = (y_sum > 0.5).to(dice.dtype)
    if class_weights is not None:
        pos_valid = pos_valid * class_weights.unsqueeze(0)
    return (dice * pos_valid).sum() / pos_valid.sum().clamp(min=1.0)


def masked_diou_offset_loss(
    offset_preds: torch.Tensor,
    offset_targets: torch.Tensor,
    offset_mask: torch.Tensor,
    quality_w: torch.Tensor,
) -> torch.Tensor:
    """ActionFormer-style 1D DIoU + log1p Smooth-L1 loss on `(d_left, d_right)` predictions."""
    valid = offset_mask * quality_w
    valid_sum = valid.sum()

    p_l = offset_preds[..., 0].clamp(min=0.01)
    p_r = offset_preds[..., 1].clamp(min=0.01)
    g_l = offset_targets[..., 0].clamp(min=0.01)
    g_r = offset_targets[..., 1].clamp(min=0.01)

    inter = torch.minimum(p_l, g_l) + torch.minimum(p_r, g_r)
    union = torch.maximum(p_l, g_l) + torch.maximum(p_r, g_r)
    iou = inter / union.clamp(min=1e-4)

    p_mid = 0.5 * (p_r - p_l)
    g_mid = 0.5 * (g_r - g_l)
    center_pen = ((p_mid - g_mid) ** 2) / (union.clamp(min=1.0) ** 2)
    diou_loss = (1.0 - iou) + center_pen

    l1_l = F.smooth_l1_loss(torch.log1p(p_l), torch.log1p(g_l), reduction="none", beta=0.25)
    l1_r = F.smooth_l1_loss(torch.log1p(p_r), torch.log1p(g_r), reduction="none", beta=0.25)
    combined = diou_loss + 0.5 * (l1_l + l1_r)

    return (combined * valid).sum() / valid_sum.clamp(min=1.0)


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Creator-balanced length-bucketed batch sampler."""

    def __init__(
        self,
        lengths_sec: list[float],
        batch_size: int,
        sample_weights: list[float] | None = None,
        pool_mult: int = 16,
    ) -> None:
        self.lengths_sec = lengths_sec
        self.batch_size = max(1, int(batch_size))
        self.n_samples = len(lengths_sec)
        self.weights = (
            torch.tensor(sample_weights, dtype=torch.double) if sample_weights is not None else None
        )
        self.pool_size = max(self.batch_size * 4, self.batch_size * pool_mult)

    def __len__(self) -> int:
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        if self.weights is not None:
            indices = torch.multinomial(self.weights, self.n_samples, replacement=True).tolist()
        else:
            indices = list(range(self.n_samples))
            random.shuffle(indices)

        batches: list[list[int]] = []
        for p0 in range(0, len(indices), self.pool_size):
            pool = indices[p0 : p0 + self.pool_size]
            pool.sort(key=lambda idx: self.lengths_sec[idx] * random.uniform(0.85, 1.15))
            for b0 in range(0, len(pool), self.batch_size):
                batches.append(pool[b0 : b0 + self.batch_size])

        random.shuffle(batches)
        yield from batches


class _ThreadedBatchPrefetcher:
    def __init__(self, loader: DataLoader[Any], prefetch: int = 2) -> None:
        self.loader = loader
        self.prefetch = max(1, prefetch)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch)
        sentinel = object()
        err_box: list[BaseException] = []

        def _producer() -> None:
            try:
                for batch in self.loader:
                    q.put(batch)
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)
            finally:
                q.put(sentinel)

        t = threading.Thread(target=_producer, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                yield item
            if err_box:
                raise err_box[0]
        finally:
            t.join(timeout=5.0)


@torch.no_grad()
def infer_single_video_sliding(
    model: nn.Module,
    feats: np.ndarray,
    acoustic: np.ndarray,
    duration: float,
    step_sec: float,
    max_window_steps: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact sliding-window inference for media longer than `max_window_steps`."""
    t_total = feats.shape[0]
    use_bf16 = device.type == "cuda"

    if t_total <= max_window_steps:
        pos = build_position_features(t_total, duration, offset_sec=0.0, step_sec=step_sec)
        f_t = torch.from_numpy(feats)[None].to(device, non_blocking=True)
        a_t = torch.from_numpy(acoustic)[None].to(device, non_blocking=True)
        p_t = torch.from_numpy(pos)[None].to(device, non_blocking=True)
        m_t = torch.ones((1, t_total), dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            fl, bl, off, vl = model(f_t, a_t, p_t, m_t)
        return (
            torch.sigmoid(fl)[0].float().cpu().numpy(),
            torch.sigmoid(bl)[0].float().cpu().numpy(),
            off[0].float().cpu().numpy(),
            torch.sigmoid(vl)[0].float().cpu().numpy(),
        )

    stride = max(1, int(round(max_window_steps * 0.75)))
    starts: list[int] = []
    cur = 0
    while cur < t_total:
        if cur + max_window_steps >= t_total:
            starts.append(max(0, t_total - max_window_steps))
            break
        starts.append(cur)
        cur += stride

    fp_acc = np.zeros((t_total, NUM_CLASSES), dtype=np.float32)
    bp_acc = np.zeros((t_total, NUM_CLASSES, 2), dtype=np.float32)
    off_acc = np.zeros((t_total, NUM_CLASSES, 2), dtype=np.float32)
    w_acc = np.zeros((t_total,), dtype=np.float32)
    vp_max = np.zeros((NUM_CLASSES,), dtype=np.float32)

    for w_idx, s0 in enumerate(starts):
        s1 = min(t_total, s0 + max_window_steps)
        w_len = s1 - s0
        pos = build_position_features(w_len, duration, offset_sec=s0 * step_sec, step_sec=step_sec)
        f_t = torch.from_numpy(feats[s0:s1])[None].to(device, non_blocking=True)
        a_t = torch.from_numpy(acoustic[s0:s1])[None].to(device, non_blocking=True)
        p_t = torch.from_numpy(pos)[None].to(device, non_blocking=True)
        m_t = torch.ones((1, w_len), dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            fl, bl, off, vl = model(f_t, a_t, p_t, m_t)

        fp = torch.sigmoid(fl)[0].float().cpu().numpy()
        bp = torch.sigmoid(bl)[0].float().cpu().numpy()
        op = off[0].float().cpu().numpy()
        vp = torch.sigmoid(vl)[0].float().cpu().numpy()

        w = np.ones((w_len,), dtype=np.float32)
        fade = max(1, (max_window_steps - stride) // 2)
        if w_idx > 0 and fade < w_len:
            w[:fade] = np.linspace(0.05, 1.0, fade, dtype=np.float32)
        if w_idx < len(starts) - 1 and fade < w_len:
            w[-fade:] = np.linspace(1.0, 0.05, fade, dtype=np.float32)

        fp_acc[s0:s1] += fp * w[:, None]
        bp_acc[s0:s1] += bp * w[:, None, None]
        off_acc[s0:s1] += op * w[:, None, None]
        w_acc[s0:s1] += w
        vp_max = np.maximum(vp_max, vp)

    inv_w = 1.0 / np.maximum(w_acc, 1e-6)
    return (
        fp_acc * inv_w[:, None],
        bp_acc * inv_w[:, None, None],
        off_acc * inv_w[:, None, None],
        vp_max,
    )


@torch.no_grad()
def run_validation(
    model: nn.Module,
    val_ds: SponsorFeatureDatasetV2,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    model.eval()
    val_preds: list[ValVideoPrediction] = []
    step_sec = val_ds.step_sec
    max_win = val_ds.max_window_steps
    use_bf16 = device.type == "cuda"

    short_items: list[tuple[FeatureSample, np.ndarray, np.ndarray, float]] = []
    long_items: list[tuple[FeatureSample, np.ndarray, np.ndarray, float]] = []
    for s in val_ds.samples:
        f16, a16 = val_ds.get_feat_pair(s)
        t_len = f16.shape[0]
        dur = max(s.duration, float(t_len) * step_sec)
        if t_len <= max_win:
            short_items.append((s, f16, a16, dur))
        else:
            long_items.append((s, f16, a16, dur))

    for i in range(0, len(short_items), batch_size):
        chunk = short_items[i : i + batch_size]
        bsz = len(chunk)
        lengths = [item[1].shape[0] for item in chunk]
        max_t = max(lengths)
        in_dim = chunk[0][1].shape[1]
        ac_dim = chunk[0][2].shape[1]

        f_cpu = torch.zeros((bsz, max_t, in_dim), dtype=torch.float16)
        a_cpu = torch.zeros((bsz, max_t, ac_dim), dtype=torch.float16)
        p_cpu = torch.zeros((bsz, max_t, POS_DIM), dtype=torch.float32)
        m_cpu = torch.zeros((bsz, max_t), dtype=torch.float32)
        for b, (_, f16, a16, dur) in enumerate(chunk):
            t = f16.shape[0]
            f_cpu[b, :t] = torch.from_numpy(np.ascontiguousarray(f16, dtype=np.float16))
            a_cpu[b, :t] = torch.from_numpy(np.ascontiguousarray(a16, dtype=np.float16))
            p_cpu[b, :t] = torch.from_numpy(build_position_features(t, dur, offset_sec=0.0, step_sec=step_sec))
            m_cpu[b, :t] = 1.0

        f_t = f_cpu.to(device, non_blocking=True).float()
        a_t = a_cpu.to(device, non_blocking=True).float()
        p_t = p_cpu.to(device, non_blocking=True)
        m_t = m_cpu.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            fl, bl, off, vl = model(f_t, a_t, p_t, m_t)

        fp_b = torch.sigmoid(fl).float().cpu().numpy()
        bp_b = torch.sigmoid(bl).float().cpu().numpy()
        op_b = off.float().cpu().numpy()
        vp_b = torch.sigmoid(vl).float().cpu().numpy()

        for b, ((s, _, _, dur), t) in enumerate(zip(chunk, lengths)):
            val_preds.append(
                ValVideoPrediction(
                    video_key=s.video_key,
                    stratum=s.stratum,
                    duration=dur,
                    gt_segments=s.segments,
                    frame_probs=fp_b[b, :t],
                    boundary_probs=bp_b[b, :t],
                    video_probs=vp_b[b],
                    offset_preds=op_b[b, :t],
                    step_sec=step_sec,
                )
            )

    for s, f16, a16, dur in long_items:
        fp, bp, op, vp = infer_single_video_sliding(
            model, f16.astype(np.float32), a16.astype(np.float32), dur, step_sec, max_win, device
        )
        val_preds.append(
            ValVideoPrediction(
                video_key=s.video_key,
                stratum=s.stratum,
                duration=dur,
                gt_segments=s.segments,
                frame_probs=fp,
                boundary_probs=bp,
                video_probs=vp,
                offset_preds=op,
                step_sec=step_sec,
            )
        )

    return compute_full_validation_report(val_preds, target_max_fpr=0.02)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SponsorSkipperNet V2 (4Hz U-Net + Conformer + ActionFormer offsets) from a JSONL manifest."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Path to dataset.jsonl")
    parser.add_argument("--features-dir", type=Path, required=True, help="Directory containing <video_id>.npz")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--run-name", type=str, default="v2_2")
    parser.add_argument("--save-top-k", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=3.0e-2)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.22)
    parser.add_argument("--drop-path", type=float, default=0.10)
    parser.add_argument("--no-multi-horizon", action="store_true")
    parser.add_argument("--no-conformer", action="store_true")
    parser.add_argument("--splice-prob", type=float, default=0.25)
    parser.add_argument("--dice-weight", type=float, default=0.25)
    parser.add_argument("--frame-gamma", type=float, default=0.5)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--noise-max", type=float, default=0.22)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--max-window-sec", type=int, default=1200)
    parser.add_argument("--min-crop-sec", type=int, default=60)
    parser.add_argument("--boundary-sigma", type=float, default=0.65)
    parser.add_argument("--max-creator-epoch-cap", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ram-cache", action="store_true")
    parser.add_argument("--max-ram-cache-gb", type=float, default=12.0)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_samples, clean_stats = load_ready_samples(args.manifest, args.features_dir)
    if len(all_samples) < 4:
        raise RuntimeError(
            f"Found only {len(all_samples)} ready feature samples in {args.features_dir}. "
            "Run `python -m src.extract_features --manifest <dataset.jsonl> --out-dir <features_dir>` first."
        )

    step_sec, in_dim, ac_dim = probe_feature_step_sec(all_samples[0])
    hz = 1.0 / step_sec

    # Strict creator-disjoint GroupSplit (zero creator overlap between train & val)
    train_samples: list[FeatureSample] = []
    val_samples: list[FeatureSample] = []
    for s in all_samples:
        group_key = f"creator:{s.creator_id}" if s.creator_id else f"vid:{s.video_key}"
        if deterministic_group_is_val(group_key, val_ratio=args.val_ratio, seed=args.seed):
            val_samples.append(s)
        else:
            train_samples.append(s)

    if len(val_samples) < 1 or len(train_samples) < 1:
        split = max(1, int(len(all_samples) * args.val_ratio))
        val_samples = all_samples[:split]
        train_samples = all_samples[split:]

    val_samples.sort(key=lambda s: s.duration)
    train_creators = {s.creator_id for s in train_samples if s.creator_id}
    val_creators = {s.creator_id for s in val_samples if s.creator_id}
    console.print(
        f"[bold cyan]SponsorSkipperNet V2 Dataset ({hz:g} Hz, Creator-Disjoint GroupSplit)[/bold cyan] | "
        f"train={len(train_samples):,} ({len(train_creators):,} creators) | "
        f"val={len(val_samples):,} ({len(val_creators):,} creators, overlap={len(train_creators & val_creators)}) | "
        f"dropped_bogus_segs={clean_stats['dropped_bogus_segs']}"
    )

    train_ds = SponsorFeatureDatasetV2(
        train_samples,
        is_train=True,
        step_sec=step_sec,
        max_window_sec=args.max_window_sec,
        min_crop_sec=args.min_crop_sec,
        boundary_sigma=args.boundary_sigma,
        cache_in_ram=not args.no_ram_cache,
        max_ram_cache_gb=args.max_ram_cache_gb,
        splice_prob=args.splice_prob,
    )
    val_ds = SponsorFeatureDatasetV2(
        val_samples,
        is_train=False,
        step_sec=step_sec,
        max_window_sec=args.max_window_sec,
        min_crop_sec=args.min_crop_sec,
        boundary_sigma=args.boundary_sigma,
        cache_in_ram=not args.no_ram_cache,
        max_ram_cache_gb=max(5.0, args.max_ram_cache_gb * 0.45),
        splice_prob=0.0,
    )

    sample_weights: list[float] | None = None
    if args.max_creator_epoch_cap > 0:
        creator_counts = collections.Counter(
            s.creator_id if s.creator_id else f"vid:{s.video_key}" for s in train_samples
        )
        sample_weights = []
        for s in train_samples:
            gk = s.creator_id if s.creator_id else f"vid:{s.video_key}"
            w = min(float(creator_counts[gk]), args.max_creator_epoch_cap) / float(creator_counts[gk])
            if s.stratum == "neg_hard_downvoted":
                w *= 1.35
            sample_weights.append(w)

    eff_lengths_sec = [min(max(1.0, float(s.duration)), float(args.max_window_sec)) for s in train_samples]
    batch_sampler = LengthBucketBatchSampler(
        lengths_sec=eff_lengths_sec,
        batch_size=args.batch_size,
        sample_weights=sample_weights,
        pool_mult=16,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_variable_length_v2,
        pin_memory=(torch.cuda.is_available() and os.name != "nt"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_multi_horizon = not args.no_multi_horizon
    use_conformer = not args.no_conformer
    model = SponsorSkipperNetV2(
        in_dim=in_dim,
        acoustic_dim=ac_dim,
        pos_dim=POS_DIM,
        d_model=args.d_model,
        nhead=8,
        num_transformer_layers=args.layers,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
        multi_horizon=use_multi_horizon,
        use_conformer=use_conformer,
        drop_path=args.drop_path,
    ).to(device)

    if args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        console.print(f"[bold green]Warm-started weights from[/bold green] {args.init_from}")

    ema_model = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(3, max(1, args.epochs // 10))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    class_pos_weight = torch.tensor([1.15, 2.20, 2.20, 1.50, 1.80], device=device)
    dice_class_weight = torch.tensor([1.50, 1.00, 1.00, 0.80, 0.80], device=device)
    bound_pos_weight = torch.tensor(3.0, device=device)
    bound_ch_weight = torch.tensor([1.4, 1.0], device=device)

    best_score = -1.0
    best_report: dict[str, Any] = {}
    top_k_records: list[tuple[float, int, Path]] = []
    ema_decay = 0.994
    use_prefetch = args.num_workers == 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum_t = torch.zeros((), device=device)
        steps = 0

        batch_iter: Any = _ThreadedBatchPrefetcher(train_loader, prefetch=3) if use_prefetch else train_loader
        for batch in batch_iter:
            feats = batch["feats"].to(device, non_blocking=True).float()
            acoustic = batch["acoustic"].to(device, non_blocking=True).float()
            pos_feats = batch["pos_feats"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            frame_y = batch["frame_y"].to(device, non_blocking=True)
            boundary_y = batch["boundary_y"].to(device, non_blocking=True)
            offset_y = batch["offset_y"].to(device, non_blocking=True)
            offset_mask = batch["offset_mask"].to(device, non_blocking=True)
            quality_w = batch["quality_w"].to(device, non_blocking=True)
            video_y = batch["video_y"].to(device, non_blocking=True)

            with torch.no_grad():
                bsz_cur, t_cur, d_cur = feats.shape
                noise_scale = torch.empty((bsz_cur, 1, 1), device=device).uniform_(0.02, args.noise_max)
                gain = 1.0 + torch.empty((bsz_cur, 1, d_cur), device=device).uniform_(-0.08, 0.08)
                feats = feats * gain + torch.randn_like(feats) * noise_scale
                acoustic = acoustic + torch.randn_like(acoustic) * 0.025

                min_mask_steps = max(2, int(round(1.0 * hz)))
                max_mask_steps = max(min_mask_steps + 1, int(round(4.0 * hz)))
                if t_cur >= max_mask_steps * 4:
                    for b_i in range(bsz_cur):
                        if random.random() < 0.65:
                            for _ in range(random.randint(1, 3)):
                                span = random.randint(min_mask_steps, max_mask_steps)
                                m0 = random.randint(0, t_cur - span)
                                feats[b_i, m0 : m0 + span] = 0.0
                                acoustic[b_i, m0 : m0 + span] = 0.0

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                frame_logits, boundary_logits, offset_preds, video_logits = model(
                    feats, acoustic, pos_feats, mask
                )
                loss_frame = masked_quality_focal_bce(
                    frame_logits,
                    frame_y,
                    mask,
                    pos_weight=class_pos_weight,
                    sample_weight=quality_w,
                    gamma=args.frame_gamma,
                    ohem_neg_ratio=0.05,
                    ohem_neg_boost=2.5,
                )
                loss_dice = (
                    masked_per_sample_dice_loss(
                        frame_logits, frame_y, mask, class_weights=dice_class_weight, smooth=2.0
                    )
                    if args.dice_weight > 0.0
                    else torch.zeros((), device=device)
                )
                loss_bound = masked_quality_focal_bce(
                    boundary_logits,
                    boundary_y,
                    mask,
                    pos_weight=bound_pos_weight,
                    sample_weight=quality_w,
                    channel_weight=bound_ch_weight,
                    gamma=2.0,
                    peak_threshold=0.5,
                )
                loss_offset = masked_diou_offset_loss(offset_preds, offset_y, offset_mask, quality_w)
                loss_video = F.binary_cross_entropy_with_logits(video_logits, video_y)
                frame_scale = 5.0 if args.frame_gamma <= 0.75 else 10.0
                loss = (
                    frame_scale * loss_frame
                    + args.dice_weight * loss_dice
                    + 28.0 * loss_bound
                    + 0.18 * loss_offset
                    + 0.35 * loss_video
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
                loss_sum_t += loss.detach()
            steps += 1

        scheduler.step()
        gc.collect()
        eval_model = ema_model if (epoch >= 4 or args.init_from is not None) else model
        report = run_validation(eval_model, val_ds, device)
        dt_ep = time.perf_counter() - t0
        avg_loss = float(loss_sum_t.item()) / max(1, steps)

        pr_auc = report.get("sponsor_pr_auc", 0.0)
        bf1 = report.get("best_f1_iou05", {})
        bsafe = report.get("best_safe_fpr2", {})
        score = (
            bf1.get("f1", 0.0) * 0.38
            + pr_auc * 0.22
            + bsafe.get("f1", 0.0) * 0.25
            + bf1.get("mean_iou", 0.0) * 0.15
        )

        marker = ""
        needs_payload = score > best_score or (
            args.save_top_k > 0
            and epoch >= 6
            and (len(top_k_records) < args.save_top_k or score > top_k_records[-1][0])
        )
        if needs_payload:
            payload = {
                "model_state_dict": eval_model.state_dict(),
                "trained_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "config": {
                    "arch": "v2",
                    "arch_rev": args.run_name,
                    "in_dim": in_dim,
                    "acoustic_dim": ac_dim,
                    "pos_dim": POS_DIM,
                    "step_sec": step_sec,
                    "hz": hz,
                    "d_model": args.d_model,
                    "nhead": 8,
                    "num_transformer_layers": args.layers,
                    "num_classes": NUM_CLASSES,
                    "categories": list(CATEGORIES),
                    "dropout": args.dropout,
                    "multi_horizon": use_multi_horizon,
                    "use_conformer": use_conformer,
                },
                "best_report": report,
                "val_score": round(score, 6),
                "recommended_threshold": bsafe.get("threshold", bf1.get("threshold", 0.88)),
                "epoch": epoch,
            }
            if score > best_score:
                best_score = score
                best_report = report
                marker = " *BEST*"
                torch.save(payload, args.out_dir / "sponsorskippernet_v2_best.pt")
                torch.save(payload, args.out_dir / "sponsorskippernet_best.pt")
                torch.save(payload, args.out_dir / f"sponsorskippernet_{args.run_name}_best.pt")

            if args.save_top_k > 0 and epoch >= 6:
                ep_ckpt_path = args.out_dir / f"sponsorskippernet_{args.run_name}_ep{epoch:02d}.pt"
                torch.save(payload, ep_ckpt_path)
                top_k_records.append((score, epoch, ep_ckpt_path))
                top_k_records.sort(key=lambda x: x[0], reverse=True)
                while len(top_k_records) > args.save_top_k:
                    _, _, drop_path = top_k_records.pop()
                    if drop_path.exists():
                        drop_path.unlink(missing_ok=True)

        console.print(
            f"Ep {epoch:02d}/{args.epochs} ({dt_ep:.1f}s) | loss={avg_loss:.4f} | "
            f"PR-AUC={pr_auc:.4f} | F1@0.5={bf1.get('f1', 0):.4f} "
            f"(P={bf1.get('precision', 0):.3f} R={bf1.get('recall', 0):.3f} th={bf1.get('threshold', 0):.2f}){marker}"
        )

    metrics_path = args.out_dir / "best_metrics.json"
    metrics_path.write_text(json.dumps(best_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    table = Table(title="Best V2 Validation Summary (Held-Out Creators)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold green")
    table.add_row("Val Videos", str(best_report.get("val_videos", 0)))
    table.add_row("Sponsor Frame PR-AUC", f"{best_report.get('sponsor_pr_auc', 0):.4f}")
    bf1 = best_report.get("best_f1_iou05", {})
    table.add_row(
        "Best Segment F1 @ IoU>=0.5",
        f"F1={bf1.get('f1', 0):.4f} (P={bf1.get('precision', 0):.3f}, R={bf1.get('recall', 0):.3f}, th={bf1.get('threshold', 0):.2f})",
    )
    console.print(table)


if __name__ == "__main__":
    main()
