"""Verify exact DSP & formatting parity for standalone `inference/predict.py`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICT_PATH = REPO_ROOT / "inference" / "predict.py"
FIXTURES_DIR = REPO_ROOT / "extension" / "tests" / "fixtures"


def _load_predict_module():
    spec = importlib.util.spec_from_file_location("standalone_predict", PREDICT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_standalone_fbank_lfr_cmvn_matches_funasr_fixture() -> None:
    pred = _load_predict_module()
    fixture = json.loads((FIXTURES_DIR / "fbank_parity.json").read_text(encoding="utf-8"))

    wav = np.asarray(fixture["waveform"], dtype=np.float32)
    means = np.asarray(fixture["cmvn"][0], dtype=np.float32)
    vars_ = np.asarray(fixture["cmvn"][1], dtype=np.float32)

    fb = pred.compute_kaldi_fbank_np(wav)
    assert list(fb.shape) == fixture["fbank_shape"]
    assert float(np.max(np.abs(fb - np.asarray(fixture["fbank"], dtype=np.float32)))) < 1e-3

    lfr = pred.apply_lfr_np(fb)
    feats = pred.apply_cmvn_np(lfr, means, vars_)
    assert list(feats.shape) == fixture["expected_shape"]
    assert float(np.max(np.abs(feats - np.asarray(fixture["expected"], dtype=np.float32)))) < 1e-3


def test_standalone_acoustic_features_match_v2_fixture() -> None:
    pred = _load_predict_module()
    fixture = json.loads((FIXTURES_DIR / "v2_parity.json").read_text(encoding="utf-8"))

    wav = np.asarray(fixture["waveform"], dtype=np.float32)
    fb = pred.compute_kaldi_fbank_np(wav)
    expected = np.asarray(fixture["acoustic_4hz"], dtype=np.float32)
    out_ac = np.zeros_like(expected)
    out_cnt = np.zeros((expected.shape[0],), dtype=np.float32)

    pred.compute_acoustic_boundary_features_slice_np(
        wav, fb, 0.0, 0.0, 1.0, out_ac, out_cnt, step_sec=0.25
    )
    assert np.all(out_cnt == 1.0)
    assert float(np.max(np.abs(out_ac - expected))) < 1e-4


def test_standalone_srt_and_chapters_formatting() -> None:
    pred = _load_predict_module()
    segs = [{"category": "sponsor", "start": 65.5, "end": 120.25, "confidence": 0.93}]

    srt = pred.format_srt(segs)
    assert "00:01:05,500 --> 00:02:00,250" in srt
    assert "[SPONSOR] SponsorSkipperNet (93%)" in srt

    chapters = pred.format_ffmpeg_chapters(segs, duration_sec=300.0)
    assert ";FFMETADATA1" in chapters
    assert "START=65500" in chapters
    assert "END=120250" in chapters
    assert "title=[SPONSOR] (93%)" in chapters
