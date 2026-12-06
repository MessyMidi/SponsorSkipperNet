"""Evaluation metrics & training target builders for SponsorSkipperNet V1/V2.

Includes:
  - Exact frame-level PR-AUC per category
  - Segment-level P/R/F1 @ IoU 0.5 & 0.3, Ad-Free FPR, Hard-Neg FPR
  - Start/End boundary localization MAE, median |err|, bias, and +/-2s hit rate
  - Extended threshold sweep (0.35..0.99) for production safe operating points
  - Center-aligned 4Hz frame/boundary/ActionFormer-offset target generation with label-quality weights
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.model import CATEGORIES, CATEGORY_TO_IDX, decode_segments_from_probs


def segment_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0.0 else 0.0


def average_precision_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact PR-AUC without requiring scikit-learn."""
    y_true = (y_true > 0.5).astype(np.int32)
    positives = int(y_true.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    precision = tp / ranks
    return float((precision * y_sorted).sum() / positives)


def segment_quality_weight(seg: dict[str, Any]) -> float:
    """Higher weight for consensus / locked / upvoted segments with cleaner boundaries."""
    locked = int(seg.get("locked", 0) or 0)
    votes = int(seg.get("votes", 0) or 0)
    support = int(seg.get("support", 1) or 1)
    if locked >= 1 or support >= 3 or votes >= 2:
        return 1.0
    if votes >= 1 or support >= 2:
        return 0.8
    return 0.55


@dataclass
class ValVideoPrediction:
    video_key: str
    stratum: str
    duration: float
    gt_segments: list[dict[str, Any]]
    frame_probs: np.ndarray  # [T, C]
    boundary_probs: np.ndarray  # [T, C, 2]
    video_probs: np.ndarray  # [C]
    offset_preds: np.ndarray | None = None  # [T, C, 2]
    step_sec: float = 0.25


def evaluate_sponsor_at_threshold(
    val_items: list[ValVideoPrediction],
    threshold: float,
    category: str = "sponsor",
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    tp = 0
    fp = 0
    fn = 0
    ad_free_total = 0
    ad_free_false_skips = 0
    hard_neg_total = 0
    hard_neg_false_skips = 0
    matched_ious: list[float] = []
    start_errs: list[float] = []
    end_errs: list[float] = []

    for item in val_items:
        gt = [s for s in item.gt_segments if s["category"] == category]
        preds = [
            s
            for s in decode_segments_from_probs(
                item.frame_probs,
                item.boundary_probs,
                item.video_probs,
                step_sec=item.step_sec,
                thresholds={category: threshold},
                offset_preds=item.offset_preds,
                categories=(category,),
            )
            if s["category"] == category
        ]

        if len(gt) == 0:
            ad_free_total += 1
            if len(preds) > 0:
                ad_free_false_skips += 1
            if item.stratum == "neg_hard_downvoted":
                hard_neg_total += 1
                if len(preds) > 0:
                    hard_neg_false_skips += 1

        used_gt: set[int] = set()
        preds_sorted = sorted(preds, key=lambda x: -x["confidence"])
        for p in preds_sorted:
            best_idx = -1
            best_iou = 0.0
            for gi, g in enumerate(gt):
                if gi in used_gt:
                    continue
                iou = segment_iou(p["start"], p["end"], g["start"], g["end"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_idx >= 0 and best_iou >= iou_threshold:
                tp += 1
                used_gt.add(best_idx)
                matched_ious.append(best_iou)
                g_match = gt[best_idx]
                start_errs.append(float(p["start"]) - float(g_match["start"]))
                end_errs.append(float(p["end"]) - float(g_match["end"]))
            else:
                fp += 1

        fn += len(gt) - len(used_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    ad_free_fpr = ad_free_false_skips / ad_free_total if ad_free_total > 0 else 0.0
    hard_neg_fpr = hard_neg_false_skips / hard_neg_total if hard_neg_total > 0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    if start_errs:
        se = np.asarray(start_errs, dtype=np.float64)
        ee = np.asarray(end_errs, dtype=np.float64)
        start_mae = float(np.mean(np.abs(se)))
        start_med_abs = float(np.median(np.abs(se)))
        start_bias = float(np.mean(se))
        start_le2 = float(np.mean(np.abs(se) <= 2.0))
        end_mae = float(np.mean(np.abs(ee)))
        end_med_abs = float(np.median(np.abs(ee)))
        end_bias = float(np.mean(ee))
        end_le2 = float(np.mean(np.abs(ee) <= 2.0))
    else:
        start_mae = start_med_abs = start_bias = start_le2 = 0.0
        end_mae = end_med_abs = end_bias = end_le2 = 0.0

    return {
        "threshold": round(threshold, 3),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
        "start_mae": round(start_mae, 3),
        "start_med_abs": round(start_med_abs, 3),
        "start_bias": round(start_bias, 3),
        "start_within_2s": round(start_le2, 4),
        "end_mae": round(end_mae, 3),
        "end_med_abs": round(end_med_abs, 3),
        "end_bias": round(end_bias, 3),
        "end_within_2s": round(end_le2, 4),
        "ad_free_fpr": round(ad_free_fpr, 4),
        "hard_neg_fpr": round(hard_neg_fpr, 4),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def compute_full_validation_report(
    val_items: list[ValVideoPrediction],
    target_max_fpr: float = 0.02,
) -> dict[str, Any]:
    if not val_items:
        return {}

    frame_ap: dict[str, float] = {}
    for c_idx, cat in enumerate(CATEGORIES):
        gt_all: list[np.ndarray] = []
        prob_all: list[np.ndarray] = []
        for item in val_items:
            t_len = item.frame_probs.shape[0]
            centers = (np.arange(t_len, dtype=np.float32) + 0.5) * float(item.step_sec)
            y = np.zeros(t_len, dtype=np.float32)
            for seg in item.gt_segments:
                if seg["category"] == cat:
                    s = float(seg["start"])
                    e = float(seg["end"])
                    inside = (centers >= s) & (centers < e)
                    y[inside] = 1.0
            gt_all.append(y)
            prob_all.append(item.frame_probs[:, c_idx])
        frame_ap[cat] = round(
            average_precision_binary(np.concatenate(gt_all), np.concatenate(prob_all)), 4
        )

    thresholds = [
        0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70,
        0.74, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90,
        0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99,
    ]
    sweep = [evaluate_sponsor_at_threshold(val_items, th, "sponsor", 0.5) for th in thresholds]

    best_f1 = max(sweep, key=lambda r: (r["f1"], -r["ad_free_fpr"]))
    safe_candidates = [r for r in sweep if r["ad_free_fpr"] <= target_max_fpr]
    if safe_candidates:
        best_safe = max(safe_candidates, key=lambda r: (r["recall"], r["precision"], r["mean_iou"]))
    else:
        best_safe = min(sweep, key=lambda r: (r["ad_free_fpr"], -r["f1"]))

    iou03_at_best = evaluate_sponsor_at_threshold(val_items, best_f1["threshold"], "sponsor", 0.3)

    other_cat_f1: dict[str, dict[str, float]] = {}
    for cat in CATEGORIES[1:]:
        r_cat = evaluate_sponsor_at_threshold(val_items, 0.55, cat, 0.5)
        other_cat_f1[cat] = {
            "f1": r_cat["f1"],
            "precision": r_cat["precision"],
            "recall": r_cat["recall"],
            "start_mae": r_cat["start_mae"],
            "end_mae": r_cat["end_mae"],
        }

    return {
        "val_videos": len(val_items),
        "sponsor_pr_auc": frame_ap.get("sponsor", 0.0),
        "frame_ap_by_category": frame_ap,
        "best_f1_iou05": best_f1,
        "at_best_thresh_iou03": iou03_at_best,
        "best_safe_fpr2": best_safe,
        "other_categories_f1_iou05": other_cat_f1,
    }


def build_training_targets(
    num_steps: int,
    segments: list[dict[str, Any]],
    offset_sec: float = 0.0,
    step_sec: float = 0.25,
    boundary_sigma: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact center-aligned V2 training targets for a crop window."""
    num_classes = len(CATEGORIES)
    frame_y = np.zeros((num_steps, num_classes), dtype=np.float32)
    boundary_y = np.zeros((num_steps, num_classes, 2), dtype=np.float32)
    offset_y = np.zeros((num_steps, num_classes, 2), dtype=np.float32)
    offset_mask = np.zeros((num_steps, num_classes), dtype=np.float32)
    quality_w = np.ones((num_steps, num_classes), dtype=np.float32)
    video_y = np.zeros((num_classes,), dtype=np.float32)

    centers = offset_sec + (np.arange(num_steps, dtype=np.float32) + 0.5) * step_sec
    win_start = offset_sec
    win_end = offset_sec + num_steps * step_sec

    for seg in segments:
        cat = seg.get("category", "")
        c_idx = CATEGORY_TO_IDX.get(cat)
        if c_idx is None:
            continue
        s = float(seg["start"])
        e = float(seg["end"])
        if e <= win_start or s >= win_end or e <= s:
            continue

        qw = segment_quality_weight(seg)

        inside = (centers >= s) & (centers < e)
        if not np.any(inside):
            nearest = int(np.argmin(np.abs(centers - 0.5 * (s + e))))
            if win_start <= centers[nearest] <= win_end:
                inside[nearest] = True

        if np.any(inside):
            frame_y[inside, c_idx] = 1.0
            quality_w[inside, c_idx] = qw
            video_y[c_idx] = 1.0

            if (win_start - 1.0) <= s and e <= (win_end + 1.0):
                d_left = np.maximum(0.05, centers[inside] - s)
                d_right = np.maximum(0.05, e - centers[inside])
                offset_y[inside, c_idx, 0] = d_left
                offset_y[inside, c_idx, 1] = d_right
                offset_mask[inside, c_idx] = 1.0

        if win_start <= s <= win_end:
            g_start = np.exp(-0.5 * ((centers - s) / boundary_sigma) ** 2).astype(np.float32)
            boundary_y[:, c_idx, 0] = np.maximum(boundary_y[:, c_idx, 0], g_start)
            near_s = np.abs(centers - s) <= (3.0 * boundary_sigma)
            quality_w[near_s, c_idx] = np.minimum(quality_w[near_s, c_idx], qw)
        if win_start <= e <= win_end:
            g_end = np.exp(-0.5 * ((centers - e) / boundary_sigma) ** 2).astype(np.float32)
            boundary_y[:, c_idx, 1] = np.maximum(boundary_y[:, c_idx, 1], g_end)
            near_e = np.abs(centers - e) <= (3.0 * boundary_sigma)
            quality_w[near_e, c_idx] = np.minimum(quality_w[near_e, c_idx], qw)

    # Pre-ad lead-in guard: upweight negative frames in [start - 12s, start - 1.25s) for sponsor/selfpromo
    # so the model resists bleeding probability backwards into creator segue sentences without
    # overlapping the start boundary Gaussian peak.
    for seg in segments:
        cat = seg.get("category", "")
        if cat not in ("sponsor", "selfpromo"):
            continue
        c_idx = CATEGORY_TO_IDX[cat]
        s = float(seg["start"])
        if win_start <= s <= win_end:
            guard = (centers >= s - 12.0) & (centers < s - 1.25) & (frame_y[:, c_idx] < 0.5)
            if np.any(guard):
                quality_w[guard, c_idx] = np.maximum(quality_w[guard, c_idx], 2.2)

        if cat == "selfpromo":
            e = float(seg["end"])
            sp_idx = CATEGORY_TO_IDX["sponsor"]
            inside_sp = (centers >= s) & (centers < e) & (frame_y[:, sp_idx] < 0.5)
            if np.any(inside_sp):
                quality_w[inside_sp, sp_idx] = np.maximum(quality_w[inside_sp, sp_idx], 1.8)

    return frame_y, boundary_y, offset_y, offset_mask, quality_w, video_y
