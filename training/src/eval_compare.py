"""Apples-to-apples multi-checkpoint evaluator for SponsorSkipperNet V1 / V2 checkpoints.

Evaluates one or more checkpoints on the exact same held-out unseen-creator validation split
loaded from a standard JSONL manifest, reporting:
  - Sponsor Frame PR-AUC, F1@IoU0.5, F1@IoU0.3, Mean IoU
  - Production Safe operating points (Ad-Free FPR <= 2.0% and <= 1.0%) + Hard-Neg FPR
  - Boundary localization: Start/End MAE, median |err|, bias, <=2s hit rate
  - All 5 categories PR-AUC & best F1@IoU0.5
  - Optional 180s streaming prefix accuracy

Usage:
    python -m src.eval_compare --manifest data/dataset.jsonl --features-dir data/features_4hz \
        --ckpts checkpoints/sponsorskippernet_v2_soup.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console
from rich.table import Table

from src.metrics import (
    ValVideoPrediction,
    compute_full_validation_report,
    evaluate_sponsor_at_threshold,
    segment_iou,
)
from src.model import (
    ACOUSTIC_DIM,
    CATEGORIES,
    POS_DIM,
    SponsorSkipperNet,
    SponsorSkipperNetV2,
    build_position_features,
    decode_segments_from_probs,
)
from src.train import (
    FeatureSample,
    deterministic_group_is_val,
    infer_single_video_sliding,
    load_ready_samples,
)

console = Console()


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    is_v2 = cfg.get("arch") == "v2" or "acoustic_dim" in cfg
    if is_v2:
        model: torch.nn.Module = SponsorSkipperNetV2(
            in_dim=cfg["in_dim"],
            acoustic_dim=cfg.get("acoustic_dim", ACOUSTIC_DIM),
            pos_dim=cfg.get("pos_dim", POS_DIM),
            d_model=cfg["d_model"],
            nhead=cfg.get("nhead", 8),
            num_transformer_layers=cfg["num_transformer_layers"],
            num_classes=cfg["num_classes"],
            dropout=0.0,
            multi_horizon=bool(cfg.get("multi_horizon", False)),
            use_conformer=bool(cfg.get("use_conformer", False)),
            drop_path=0.0,
        )
    else:
        model = SponsorSkipperNet(
            in_dim=cfg["in_dim"],
            pos_dim=cfg["pos_dim"],
            d_model=cfg["d_model"],
            nhead=cfg.get("nhead", 8),
            num_transformer_layers=cfg["num_transformer_layers"],
            num_classes=cfg["num_classes"],
            dropout=0.0,
        )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict_val_set(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    val_samples: list[FeatureSample],
    device: torch.device,
    prefix_sec: float | None = None,
    batch_size: int = 16,
    preloaded: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[ValVideoPrediction]:
    is_v2 = cfg.get("arch") == "v2" or "acoustic_dim" in cfg
    step_sec = float(cfg.get("step_sec", 0.25 if is_v2 else 1.0))
    max_win = int(round(1200.0 / step_sec))
    use_bf16 = device.type == "cuda"

    short_items: list[tuple[FeatureSample, np.ndarray, np.ndarray, float, list[dict[str, Any]]]] = []
    long_items: list[tuple[FeatureSample, np.ndarray, np.ndarray, float, list[dict[str, Any]]]] = []

    for s in val_samples:
        if preloaded is not None and s.video_key in preloaded:
            f4, a4 = preloaded[s.video_key]
        else:
            with np.load(s.feat_path) as data:
                f4 = np.asarray(data["feats"], dtype=np.float16)
                a4 = (
                    np.asarray(data["acoustic"], dtype=np.float16)
                    if "acoustic" in data
                    else np.zeros((f4.shape[0], ACOUSTIC_DIM), dtype=np.float16)
                )
        if not is_v2:
            n1 = max(1, f4.shape[0] // 4)
            f_arr = f4[: n1 * 4].astype(np.float32).reshape(n1, 4, f4.shape[1]).mean(axis=1)
            if f4.shape[0] % 4 > 0:
                f_arr = np.vstack([f_arr, f4[n1 * 4 :].astype(np.float32).mean(axis=0, keepdims=True)])
            a_arr = np.zeros((f_arr.shape[0], ACOUSTIC_DIM), dtype=np.float16)
            f_arr = f_arr.astype(np.float16)
        else:
            f_arr, a_arr = f4, a4

        full_dur = max(s.duration, float(f_arr.shape[0]) * step_sec)
        gt_segs = s.segments
        if prefix_sec is not None:
            p_steps = min(f_arr.shape[0], max(4, int(round(prefix_sec / step_sec))))
            f_arr = f_arr[:p_steps]
            a_arr = a_arr[:p_steps]
            eff_end = float(p_steps) * step_sec
            gt_segs = [g for g in s.segments if float(g["end"]) <= eff_end - 2.0]

        if f_arr.shape[0] <= max_win:
            short_items.append((s, f_arr, a_arr, full_dur, gt_segs))
        else:
            long_items.append((s, f_arr, a_arr, full_dur, gt_segs))

    preds: list[ValVideoPrediction] = []
    if is_v2:
        for i in range(0, len(short_items), batch_size):
            chunk = short_items[i : i + batch_size]
            bsz = len(chunk)
            lengths = [x[1].shape[0] for x in chunk]
            max_t = max(lengths)
            f_cpu = torch.zeros((bsz, max_t, chunk[0][1].shape[1]), dtype=torch.float16)
            a_cpu = torch.zeros((bsz, max_t, chunk[0][2].shape[1]), dtype=torch.float16)
            p_cpu = torch.zeros((bsz, max_t, POS_DIM), dtype=torch.float32)
            m_cpu = torch.zeros((bsz, max_t), dtype=torch.float32)
            for b, (_, f16, a16, dur, _) in enumerate(chunk):
                t = f16.shape[0]
                f_cpu[b, :t] = torch.from_numpy(np.ascontiguousarray(f16))
                a_cpu[b, :t] = torch.from_numpy(np.ascontiguousarray(a16))
                p_cpu[b, :t] = torch.from_numpy(build_position_features(t, dur, 0.0, step_sec))
                m_cpu[b, :t] = 1.0
            with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
                fl, bl, off, vl = model(
                    f_cpu.to(device, non_blocking=True).float(),
                    a_cpu.to(device, non_blocking=True).float(),
                    p_cpu.to(device, non_blocking=True),
                    m_cpu.to(device, non_blocking=True),
                )
            fp_b = torch.sigmoid(fl).float().cpu().numpy()
            bp_b = torch.sigmoid(bl).float().cpu().numpy()
            op_b = off.float().cpu().numpy()
            vp_b = torch.sigmoid(vl).float().cpu().numpy()
            for b, ((s, _, _, dur, gt_segs), t) in enumerate(zip(chunk, lengths)):
                preds.append(
                    ValVideoPrediction(
                        s.video_key,
                        s.stratum,
                        dur,
                        gt_segs,
                        fp_b[b, :t],
                        bp_b[b, :t],
                        vp_b[b],
                        op_b[b, :t],
                        step_sec,
                    )
                )

        for s, f16, a16, dur, gt_segs in long_items:
            fp, bp, op, vp = infer_single_video_sliding(
                model, f16.astype(np.float32), a16.astype(np.float32), dur, step_sec, max_win, device
            )
            preds.append(ValVideoPrediction(s.video_key, s.stratum, dur, gt_segs, fp, bp, vp, op, step_sec))
    else:
        for s, f16, _, dur, gt_segs in short_items + long_items:
            f1 = f16.astype(np.float32)
            t1 = f1.shape[0]
            fp_acc = np.zeros((t1, cfg["num_classes"]), dtype=np.float32)
            bp_acc = np.zeros((t1, cfg["num_classes"], 2), dtype=np.float32)
            cnt = np.zeros((t1,), dtype=np.float32)
            vp_max = np.zeros((cfg["num_classes"],), dtype=np.float32)
            for s0 in range(0, t1, 900):
                s1 = min(t1, s0 + 1200)
                p_win = build_position_features(s1 - s0, dur, float(s0), 1.0)[:, : cfg["pos_dim"]]
                fl, bl, vl = model(
                    torch.from_numpy(f1[s0:s1])[None].to(device),
                    torch.from_numpy(p_win)[None].to(device),
                    torch.ones((1, s1 - s0), device=device),
                )
                fp_acc[s0:s1] += torch.sigmoid(fl)[0].cpu().numpy()
                bp_acc[s0:s1] += torch.sigmoid(bl)[0].cpu().numpy()
                cnt[s0:s1] += 1.0
                vp_max = np.maximum(vp_max, torch.sigmoid(vl)[0].cpu().numpy())
                if s1 >= t1:
                    break
            preds.append(
                ValVideoPrediction(
                    s.video_key,
                    s.stratum,
                    dur,
                    gt_segs,
                    fp_acc / np.maximum(cnt[:, None], 1.0),
                    bp_acc / np.maximum(cnt[:, None, None], 1.0),
                    vp_max,
                    None,
                    1.0,
                )
            )
    return preds


def compute_detailed_diagnostics(val_preds: list[ValVideoPrediction], threshold: float) -> dict[str, Any]:
    start_errs: list[float] = []
    end_errs: list[float] = []
    dur_buckets = {"<15s": [0, 0], "15-45s": [0, 0], "45-120s": [0, 0], ">120s": [0, 0]}

    for item in val_preds:
        gt = [g for g in item.gt_segments if g["category"] == "sponsor"]
        preds = decode_segments_from_probs(
            item.frame_probs,
            item.boundary_probs,
            item.video_probs,
            step_sec=item.step_sec,
            thresholds={"sponsor": threshold},
            offset_preds=item.offset_preds,
            categories=("sponsor",),
        )
        used: set[int] = set()
        for p in sorted(preds, key=lambda x: -x["confidence"]):
            bi, biou = -1, 0.0
            for gi, g in enumerate(gt):
                if gi in used:
                    continue
                iou = segment_iou(p["start"], p["end"], float(g["start"]), float(g["end"]))
                if iou > biou:
                    biou, bi = iou, gi
            if bi >= 0 and biou >= 0.5:
                used.add(bi)
                start_errs.append(float(p["start"]) - float(gt[bi]["start"]))
                end_errs.append(float(p["end"]) - float(gt[bi]["end"]))

        for gi, g in enumerate(gt):
            d = float(g["end"]) - float(g["start"])
            key = "<15s" if d < 15 else ("15-45s" if d < 45 else ("45-120s" if d < 120 else ">120s"))
            dur_buckets[key][1] += 1
            if gi in used:
                dur_buckets[key][0] += 1

    se = np.asarray(start_errs, dtype=np.float64) if start_errs else np.zeros(1)
    ee = np.asarray(end_errs, dtype=np.float64) if end_errs else np.zeros(1)
    return {
        "start_gt10s_pct": round(float(np.mean(np.abs(se) > 10.0)) * 100, 2) if start_errs else 0.0,
        "start_le5s_pct": round(float(np.mean(np.abs(se) <= 5.0)) * 100, 2) if start_errs else 0.0,
        "end_le2s_pct": round(float(np.mean(np.abs(ee) <= 2.0)) * 100, 2) if end_errs else 0.0,
        "recall_by_dur": {
            k: f"{v[0]}/{v[1]} ({(100.0 * v[0] / v[1]):.1f}%)" if v[1] > 0 else "0/0"
            for k, v in dur_buckets.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-checkpoint SponsorSkipperNet evaluator on a JSONL manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--ckpts", type=Path, nargs="+", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-prefix", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    all_samples, _ = load_ready_samples(args.manifest, args.features_dir)
    val_samples = [
        s
        for s in all_samples
        if deterministic_group_is_val(
            f"creator:{s.creator_id}" if s.creator_id else f"vid:{s.video_key}",
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    ]
    val_samples.sort(key=lambda s: s.duration)
    val_creators = {s.creator_id for s in val_samples if s.creator_id}
    console.print(f"[bold cyan]Shared Val Set: {len(val_samples):,} videos ({len(val_creators):,} unseen creators)[/bold cyan]")

    preloaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in val_samples:
        with np.load(s.feat_path) as data:
            f4 = np.asarray(data["feats"], dtype=np.float16)
            a4 = (
                np.asarray(data["acoustic"], dtype=np.float16)
                if "acoustic" in data
                else np.zeros((f4.shape[0], ACOUSTIC_DIM), dtype=np.float16)
            )
            preloaded[s.video_key] = (f4, a4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results: dict[str, Any] = {}

    table = Table(title=f"Head-to-Head Comparison ({len(val_samples):,} Unseen-Creator Videos)")
    table.add_column("Model", style="cyan")
    table.add_column("PR-AUC", justify="right")
    table.add_column("Best F1@0.5 (P/R)", justify="right")
    table.add_column("Safe<=2% (R/P/th)", justify="right")
    table.add_column("Safe<=1% (R/P/th)", justify="right")
    table.add_column("mIoU", justify="right")
    table.add_column("Start MAE/Med", justify="right")
    table.add_column("End MAE/<=2s", justify="right")

    for ckpt_path in args.ckpts:
        model, ckpt = load_model_from_ckpt(ckpt_path, device)
        cfg = ckpt["config"]
        label = f"{ckpt_path.stem} (ep{ckpt.get('epoch', '?')})"
        val_preds = predict_val_set(model, cfg, val_samples, device, preloaded=preloaded)
        rep2 = compute_full_validation_report(val_preds, target_max_fpr=0.02)
        rep1 = compute_full_validation_report(val_preds, target_max_fpr=0.01)

        bf1 = rep2["best_f1_iou05"]
        bs2 = rep2["best_safe_fpr2"]
        bs1 = rep1["best_safe_fpr2"]
        diag = compute_detailed_diagnostics(val_preds, bf1["threshold"])

        cat_best: dict[str, dict[str, float]] = {}
        for cat in CATEGORIES[1:]:
            best_c = max(
                (evaluate_sponsor_at_threshold(val_preds, th, cat, 0.5) for th in (0.40, 0.50, 0.60, 0.70, 0.80)),
                key=lambda r: r["f1"],
            )
            cat_best[cat] = {
                "ap": rep2["frame_ap_by_category"].get(cat, 0.0),
                "f1": best_c["f1"],
                "p": best_c["precision"],
                "r": best_c["recall"],
                "th": best_c["threshold"],
            }

        prefix_res = None
        if args.check_prefix:
            p_preds = predict_val_set(model, cfg, val_samples, device, prefix_sec=180.0, preloaded=preloaded)
            prefix_res = evaluate_sponsor_at_threshold(p_preds, bs2["threshold"], "sponsor", 0.5)

        all_results[label] = {
            "report_fpr2": rep2,
            "safe_fpr1": bs1,
            "diagnostics": diag,
            "other_cats_best": cat_best,
            "prefix_180s": prefix_res,
        }

        table.add_row(
            label,
            f"{rep2['sponsor_pr_auc']:.4f}",
            f"{bf1['f1']:.4f} ({bf1['precision']*100:.1f}/{bf1['recall']*100:.1f})",
            f"{bs2['recall']*100:.1f}%/{bs2['precision']*100:.1f}% @{bs2['threshold']:.2f}",
            f"{bs1['recall']*100:.1f}%/{bs1['precision']*100:.1f}% @{bs1['threshold']:.2f}",
            f"{bf1['mean_iou']:.3f}",
            f"{bf1['start_mae']:.2f}s / {bf1['start_med_abs']:.2f}s",
            f"{bf1['end_mae']:.2f}s / {bf1['end_within_2s']*100:.1f}%",
        )

    console.print(table)
    if args.out_json:
        args.out_json.write_text(json.dumps(all_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
