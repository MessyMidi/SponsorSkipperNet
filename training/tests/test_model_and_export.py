"""CPU smoke tests for SponsorSkipperNet V2, training losses, dataset schema, soup, and ONNX export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from src.dataset_schema import load_jsonl_manifest, write_jsonl_manifest
from src.export_onnx import export_sponsor_head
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
    decode_segments_from_probs,
)
from src.soup import build_model_soup
from src.train import (
    masked_diou_offset_loss,
    masked_per_sample_dice_loss,
    masked_quality_focal_bce,
)


def test_jsonl_manifest_schema_validation_and_bogus_filtering(tmp_path: Path) -> None:
    manifest = tmp_path / "dataset.jsonl"
    write_jsonl_manifest(
        [
            {
                "video_id": "clip_001",
                "creator_id": "creator_a",
                "duration": 120.0,
                "audio_path": "audio/clip_001.opus",
                "stratum": "pos_sponsor",
                "segments": [
                    {"category": "sponsor", "start": 30.0, "end": 60.0, "votes": 3},
                    # Bogus full-video spam (>85% duration) must be dropped
                    {"category": "sponsor", "start": 1.0, "end": 115.0, "votes": 0},
                    # Invalid category must be dropped
                    {"category": "unknown_tag", "start": 5.0, "end": 10.0},
                ],
            },
            {
                "video_id": "clip_002",
                "creator_id": "creator_b",
                "duration": 90.0,
                "segments": [],
            },
        ],
        manifest,
    )

    records, stats = load_jsonl_manifest(manifest)
    assert len(records) == 2
    assert stats["dropped_bogus_segs"] == 2
    assert records[0].video_id == "clip_001"
    assert records[0].creator_id == "creator_a"
    assert len(records[0].segments) == 1
    assert records[0].segments[0]["start"] == 30.0
    assert records[0].segments[0]["end"] == 60.0


def test_sponsorskippernet_v2_forward_shapes_and_losses_on_cpu() -> None:
    torch.manual_seed(7)
    model = SponsorSkipperNetV2(
        in_dim=64,
        acoustic_dim=ACOUSTIC_DIM,
        pos_dim=POS_DIM,
        d_model=32,
        nhead=4,
        num_transformer_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.1,
        multi_horizon=True,
        use_conformer=True,
        drop_path=0.1,
    )

    # Verify both odd length (T=17) and regular length (T=80)
    for t_len in (17, 80):
        feats = torch.randn(2, t_len, 64)
        ac = torch.randn(2, t_len, ACOUSTIC_DIM)
        pos = torch.rand(2, t_len, POS_DIM)
        mask = torch.ones(2, t_len)
        mask[1, -3:] = 0.0

        fl, bl, off, vl = model(feats, ac, pos, mask)
        assert fl.shape == (2, t_len, NUM_CLASSES)
        assert bl.shape == (2, t_len, NUM_CLASSES, 2)
        assert off.shape == (2, t_len, NUM_CLASSES, 2)
        assert vl.shape == (2, NUM_CLASSES)
        assert torch.all(off > 0.0)

    # Exercise training targets and multi-task loss backward pass
    segs = [{"category": "sponsor", "start": 5.0, "end": 14.0, "votes": 2, "support": 2}]
    fy, by, oy, omask, qw, vy = build_training_targets(80, segs, offset_sec=0.0, step_sec=0.25)
    assert fy.shape == (80, NUM_CLASSES)
    assert vy[0] == 1.0
    assert float(omask[:, 0].sum()) > 20.0

    feats = torch.randn(1, 80, 64)
    ac = torch.randn(1, 80, ACOUSTIC_DIM)
    pos = torch.from_numpy(build_position_features(80, 20.0, 0.0, 0.25))[None]
    mask = torch.ones(1, 80)

    fl, bl, off, vl = model(feats, ac, pos, mask)
    loss_f = masked_quality_focal_bce(
        fl, torch.from_numpy(fy)[None], mask, sample_weight=torch.from_numpy(qw)[None], gamma=0.5, ohem_neg_ratio=0.1
    )
    loss_d = masked_per_sample_dice_loss(fl, torch.from_numpy(fy)[None], mask)
    loss_b = masked_quality_focal_bce(bl, torch.from_numpy(by)[None], mask, gamma=2.0)
    loss_o = masked_diou_offset_loss(
        off, torch.from_numpy(oy)[None], torch.from_numpy(omask)[None], torch.from_numpy(qw)[None]
    )
    total = loss_f + loss_d + loss_b + loss_o
    assert torch.isfinite(total)
    total.backward()


def test_decoder_and_validation_report_metrics() -> None:
    t_len = 240  # 60s at 4Hz
    fp = np.zeros((t_len, NUM_CLASSES), dtype=np.float32)
    bp = np.zeros((t_len, NUM_CLASSES, 2), dtype=np.float32)
    op = np.zeros((t_len, NUM_CLASSES, 2), dtype=np.float32)
    vp = np.array([0.96, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Synthetic sponsor segment [15.0s, 35.0s] -> bins [60..140)
    fp[60:140, 0] = 0.94
    bp[60, 0, 0] = 0.90
    bp[139, 0, 1] = 0.90
    for idx in range(60, 140):
        c = (idx + 0.5) * 0.25
        op[idx, 0, 0] = max(0.1, c - 15.0)
        op[idx, 0, 1] = max(0.1, 35.0 - c)

    decoded = decode_segments_from_probs(
        fp, bp, vp, step_sec=0.25, thresholds={"sponsor": 0.85}, offset_preds=op
    )
    assert len(decoded) == 1
    assert decoded[0]["category"] == "sponsor"
    assert abs(decoded[0]["start"] - 15.0) < 0.6
    assert abs(decoded[0]["end"] - 35.0) < 0.6

    val_items = [
        ValVideoPrediction(
            video_key="pos_1",
            stratum="pos_sponsor",
            duration=60.0,
            gt_segments=[{"category": "sponsor", "start": 15.0, "end": 35.0}],
            frame_probs=fp,
            boundary_probs=bp,
            video_probs=vp,
            offset_preds=op,
            step_sec=0.25,
        ),
        ValVideoPrediction(
            video_key="neg_1",
            stratum="neg_clean",
            duration=60.0,
            gt_segments=[],
            frame_probs=np.zeros_like(fp),
            boundary_probs=np.zeros_like(bp),
            video_probs=np.zeros_like(vp),
            offset_preds=np.zeros_like(op),
            step_sec=0.25,
        ),
    ]
    report = compute_full_validation_report(val_items)
    assert report["val_videos"] == 2
    assert report["sponsor_pr_auc"] >= 0.99
    assert report["best_f1_iou05"]["f1"] == 1.0
    assert report["best_f1_iou05"]["ad_free_fpr"] == 0.0


def test_model_soup_and_onnx_fp16_export_parity(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = {
        "arch": "v2",
        "arch_rev": "smoke",
        "in_dim": 64,
        "acoustic_dim": ACOUSTIC_DIM,
        "pos_dim": POS_DIM,
        "step_sec": 0.25,
        "hz": 4.0,
        "d_model": 32,
        "nhead": 4,
        "num_transformer_layers": 2,
        "num_classes": NUM_CLASSES,
        "categories": list(CATEGORIES),
        "dropout": 0.0,
        "multi_horizon": True,
        "use_conformer": True,
    }

    m1 = SponsorSkipperNetV2(
        in_dim=64,
        acoustic_dim=ACOUSTIC_DIM,
        pos_dim=POS_DIM,
        d_model=32,
        nhead=4,
        num_transformer_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.0,
        multi_horizon=True,
        use_conformer=True,
    ).eval()
    m2 = SponsorSkipperNetV2(
        in_dim=64,
        acoustic_dim=ACOUSTIC_DIM,
        pos_dim=POS_DIM,
        d_model=32,
        nhead=4,
        num_transformer_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.0,
        multi_horizon=True,
        use_conformer=True,
    ).eval()

    c1 = tmp_path / "ep1.pt"
    c2 = tmp_path / "ep2.pt"
    soup_path = tmp_path / "soup.pt"
    torch.save({"model_state_dict": m1.state_dict(), "config": cfg, "epoch": 1, "recommended_threshold": 0.88}, c1)
    torch.save({"model_state_dict": m2.state_dict(), "config": cfg, "epoch": 2, "recommended_threshold": 0.88}, c2)

    build_model_soup([c1, c2], soup_path)
    assert soup_path.exists()

    exports = export_sponsor_head(
        soup_path,
        tmp_path / "exports",
        quantize=True,
        frame_temp=2.1,
        recommended_threshold=0.88,
        model_version="v2.2-smoke",
    )
    assert exports["head_fp32"].exists()
    assert exports["head_deploy"].exists()
    assert exports["meta"].exists()

    meta = json.loads(exports["meta"].read_text(encoding="utf-8"))
    assert meta["arch"] == "v2"
    assert meta["frame_temp"] == pytest.approx(2.1)
    assert meta["weight_format"] == "fp16_weights_fp32_compute"

    # Run exported FP16-weight ONNX model on an odd sequence length via onnxruntime CPU
    sess = ort.InferenceSession(str(exports["head_deploy"]), providers=["CPUExecutionProvider"])
    outs = sess.run(
        None,
        {
            "feats": np.random.randn(1, 37, 64).astype(np.float32),
            "acoustic_feats": np.random.randn(1, 37, ACOUSTIC_DIM).astype(np.float32),
            "pos_feats": np.random.rand(1, 37, POS_DIM).astype(np.float32),
            "mask": np.ones((1, 37), dtype=np.float32),
        },
    )
    assert outs[0].shape == (1, 37, NUM_CLASSES)
    assert outs[1].shape == (1, 37, NUM_CLASSES, 2)
    assert outs[2].shape == (1, 37, NUM_CLASSES, 2)
    assert outs[3].shape == (1, NUM_CLASSES)
