#!/usr/bin/env python3
"""Standalone pure-audio ONNX inference CLI for SponsorSkipperNet.

Detects sponsored reads, self-promotions, interaction reminders, intros, and outros
from ANY local audio or video file using only `numpy`, `onnxruntime`, and `ffmpeg`
(no PyTorch, FunASR, or network calls required!).

Pipeline (1:1 identical to the browser extension):
  Media file -> ffmpeg (16 kHz mono PCM)
    -> Kaldi 80-mel Fbank + LFR(7, 6) + CMVN (sensevoice_cmvn.json)
    -> SenseVoice-Small Encoder ONNX (30s overlapping chunks) -> 4.0 Hz pooled embeddings
    -> 8-dim local acoustic boundary features (4.0 Hz)
    -> SponsorSkipperNet V2 ONNX (sliding 20-min windows with feathering)
    -> Asymmetric hysteresis + boundary centroid + ActionFormer offset consensus decoder
    -> JSON / SRT / FFmpeg Chapters output

Usage:
    python inference/predict.py path/to/video.mp4 --models-dir weights
    python inference/predict.py path/to/podcast.mp3 --format srt --output segments.srt
    python inference/predict.py path/to/video.mkv --format chapters --output chapters.txt
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
NUM_MELS = 80
FRAME_LENGTH = 400  # 25 ms @ 16 kHz
FRAME_SHIFT = 160  # 10 ms @ 16 kHz
FFT_SIZE = 512
LFR_M = 7
LFR_N = 6
LFR_FRAME_SEC = 0.06
ACOUSTIC_DIM = 8
POS_DIM = 3
CHUNK_SEC = 30.0
OVERLAP_SEC = 2.0
MIN_TAIL_CHUNK_SEC = 6.0
FBANK_SHIFT_SEC = 0.01
FBANK_CENTER_OFFSET_SEC = 0.0125

UPSCALE_FACTOR = 32768.0
PREEMPH_COEFF = 0.97
LOW_FREQ_HZ = 20.0
HIGH_FREQ_HZ = 8000.0
FLOAT32_EPS = 1.1920928955078125e-7

CATEGORIES: tuple[str, ...] = ("sponsor", "selfpromo", "interaction", "intro", "outro")

_MEL_BANK_CACHE: np.ndarray | None = None
_HAMMING_CACHE: np.ndarray | None = None


def _mel_scale(freq_hz: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def _get_hamming_and_mel_bank() -> tuple[np.ndarray, np.ndarray]:
    global _MEL_BANK_CACHE, _HAMMING_CACHE
    if _HAMMING_CACHE is not None and _MEL_BANK_CACHE is not None:
        return _HAMMING_CACHE, _MEL_BANK_CACHE

    n = np.arange(FRAME_LENGTH, dtype=np.float64)
    _HAMMING_CACHE = 0.54 - 0.46 * np.cos((2.0 * math.pi * n) / (FRAME_LENGTH - 1))

    num_fft_bins = FFT_SIZE // 2  # 256
    fft_bin_width = SAMPLE_RATE / FFT_SIZE
    fft_mel = _mel_scale(np.arange(num_fft_bins, dtype=np.float64) * fft_bin_width)

    mel_low = float(_mel_scale(LOW_FREQ_HZ))
    mel_high = float(_mel_scale(HIGH_FREQ_HZ))
    mel_delta = (mel_high - mel_low) / (NUM_MELS + 1)

    mel_bank = np.zeros((NUM_MELS, num_fft_bins), dtype=np.float64)
    for b in range(NUM_MELS):
        left = mel_low + b * mel_delta
        center = mel_low + (b + 1) * mel_delta
        right = mel_low + (b + 2) * mel_delta
        up = (fft_mel - left) / (center - left)
        down = (right - fft_mel) / (right - center)
        mel_bank[b] = np.maximum(0.0, np.minimum(up, down))

    _MEL_BANK_CACHE = mel_bank
    return _HAMMING_CACHE, _MEL_BANK_CACHE


def compute_kaldi_fbank_np(waveform: np.ndarray) -> np.ndarray:
    """Compute exact 80-bin Kaldi log Mel filterbank `[T, 80]` matching FunASR WavFrontend."""
    wav = np.asarray(waveform, dtype=np.float64).reshape(-1)
    n_samples = wav.shape[0]
    if n_samples < FRAME_LENGTH:
        return np.zeros((0, NUM_MELS), dtype=np.float32)

    hamming, mel_bank = _get_hamming_and_mel_bank()
    num_frames = 1 + (n_samples - FRAME_LENGTH) // FRAME_SHIFT

    starts = np.arange(num_frames, dtype=np.int64)[:, None] * FRAME_SHIFT
    indices = starts + np.arange(FRAME_LENGTH, dtype=np.int64)[None, :]
    frames = wav[indices] * UPSCALE_FACTOR

    # Remove DC offset
    frames = frames - np.mean(frames, axis=1, keepdims=True)

    # Pre-emphasis (matches Kaldi y[0] = (1-a)*x[0], y[i] = x[i] - a*x[i-1])
    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0] * (1.0 - PREEMPH_COEFF)
    pre[:, 1:] = frames[:, 1:] - PREEMPH_COEFF * frames[:, :-1]

    windowed = pre * hamming[None, :]
    spec = np.fft.rfft(windowed, n=FFT_SIZE, axis=1)[:, : FFT_SIZE // 2]
    power = spec.real * spec.real + spec.imag * spec.imag

    mel_energies = power @ mel_bank.T
    fbank = np.log(np.maximum(mel_energies, FLOAT32_EPS))
    return fbank.astype(np.float32)


def apply_lfr_np(fbank: np.ndarray, lfr_m: int = LFR_M, lfr_n: int = LFR_N) -> np.ndarray:
    """Apply FunASR Low Frame Rate (LFR) stacking with left/right edge replication."""
    t_len, num_mels = fbank.shape
    if t_len == 0:
        return np.zeros((0, num_mels * lfr_m), dtype=np.float32)

    t_lfr = int(math.ceil(t_len / float(lfr_n)))
    left_pad = (lfr_m - 1) // 2
    padded = np.vstack([np.repeat(fbank[:1], left_pad, axis=0), fbank])
    t_padded = padded.shape[0]

    out = np.empty((t_lfr, num_mels * lfr_m), dtype=np.float32)
    for i in range(t_lfr):
        start = i * lfr_n
        if start + lfr_m <= t_padded:
            out[i] = padded[start : start + lfr_m].reshape(-1)
        else:
            avail = padded[start:]
            need = lfr_m - avail.shape[0]
            tail = np.repeat(padded[-1:], need, axis=0)
            out[i] = np.vstack([avail, tail]).reshape(-1)
    return out


def load_cmvn_json(cmvn_path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = json.loads(cmvn_path.read_text(encoding="utf-8"))
    if "cmvn" in raw and isinstance(raw["cmvn"], list) and len(raw["cmvn"]) >= 2:
        means = np.asarray(raw["cmvn"][0], dtype=np.float32)
        vars_ = np.asarray(raw["cmvn"][1], dtype=np.float32)
    else:
        means = np.asarray(raw["means"], dtype=np.float32)
        vars_ = np.asarray(raw["vars"], dtype=np.float32)
    return means, vars_


def apply_cmvn_np(lfr: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    return ((lfr + means[None, :]) * vars_[None, :]).astype(np.float32)


def build_chunk_plan(
    total_samples: int,
    chunk_sec: float = CHUNK_SEC,
    overlap_sec: float = OVERLAP_SEC,
    min_tail_sec: float = MIN_TAIL_CHUNK_SEC,
) -> list[tuple[float, float, float, float]]:
    total_dur = total_samples / float(SAMPLE_RATE)
    if total_dur < 0.5:
        return []
    core_edges: list[tuple[float, float]] = []
    cur = 0.0
    while cur < total_dur:
        nxt = min(total_dur, cur + chunk_sec)
        rem = total_dur - nxt
        if 0.0 < rem < min_tail_sec:
            nxt = total_dur
        core_edges.append((cur, nxt))
        cur = nxt
    return [
        (max(0.0, ks - overlap_sec), min(total_dur, ke + overlap_sec), ks, ke)
        for ks, ke in core_edges
    ]


def compute_acoustic_boundary_features_slice_np(
    wav_chunk: np.ndarray,
    fbank_chunk: np.ndarray,
    chunk_start_sec: float,
    keep_start_sec: float,
    keep_end_sec: float,
    out_acoustic: np.ndarray,
    out_counts: np.ndarray,
    step_sec: float = 0.25,
) -> None:
    """Compute exact 8-dim acoustic boundary channels matching extension & training 1:1."""
    total_bins = out_acoustic.shape[0]
    if total_bins <= 0 or wav_chunk.size == 0:
        return
    b_start = max(0, int(math.floor(keep_start_sec / step_sec)))
    b_end = min(total_bins, int(math.ceil(keep_end_sec / step_sec)))
    n_samples = wav_chunk.shape[0]
    n_fbank = fbank_chunk.shape[0]

    for b in range(b_start, b_end):
        t0 = b * step_sec
        t1 = (b + 1) * step_sec
        mid = 0.5 * (t0 + t1)
        if mid < keep_start_sec - 1e-6 or mid >= keep_end_sec + 1e-6:
            continue
        s0 = max(0, min(n_samples, int(round((t0 - chunk_start_sec) * SAMPLE_RATE))))
        s1 = max(0, min(n_samples, int(round((t1 - chunk_start_sec) * SAMPLE_RATE))))
        if s1 <= s0:
            continue

        w = wav_chunk[s0:s1].astype(np.float64, copy=False)
        rms_all = math.sqrt(float(np.mean(w * w)))
        ch0 = float(np.clip((math.log10(rms_all + 1e-5) + 2.5) / 2.0, -2.0, 2.0))

        sub_n = 10
        sub_len = max(1, w.shape[0] // sub_n)
        sub_rms = []
        sub_log = []
        for k in range(sub_n):
            a = k * sub_len
            if a >= w.shape[0]:
                break
            b_idx = w.shape[0] if k == sub_n - 1 else min(w.shape[0], a + sub_len)
            sw = w[a:b_idx]
            r = math.sqrt(float(np.mean(sw * sw)))
            sub_rms.append(r)
            sub_log.append(math.log10(r + 1e-5))
        ch1 = float(np.mean(np.asarray(sub_rms) < 0.008)) if sub_rms else 1.0
        ch2 = float(np.clip(np.std(sub_log), 0.0, 2.0)) if len(sub_log) > 1 else 0.0

        zcr = float(np.mean((w[:-1] >= 0.0) != (w[1:] >= 0.0))) if w.shape[0] >= 2 else 0.0
        ch3 = float(np.clip(zcr * 4.0, 0.0, 2.0))

        ch4 = ch5 = ch6 = ch7 = 0.0
        if n_fbank > 0:
            f0 = max(0, min(n_fbank, int(math.ceil(((t0 - chunk_start_sec) - FBANK_CENTER_OFFSET_SEC - 1e-9) / FBANK_SHIFT_SEC))))
            f1 = max(0, min(n_fbank, int(math.ceil(((t1 - chunk_start_sec) - FBANK_CENTER_OFFSET_SEC - 1e-9) / FBANK_SHIFT_SEC))))
            if f1 > f0:
                fb = fbank_chunk[f0:f1].astype(np.float64, copy=False)
                mel_mean = np.mean(fb, axis=0)
                overall = float(np.mean(mel_mean))
                ch4 = float(np.clip((float(np.mean(mel_mean[:20])) - overall) / 10.0, -2.0, 2.0))
                ch5 = float(np.clip((float(np.mean(mel_mean[55:80])) - overall) / 10.0, -2.0, 2.0))
                if fb.shape[0] >= 2:
                    diffs = fb[1:] - fb[:-1]
                    flux = float(np.mean(np.sqrt(np.sum(diffs * diffs, axis=1))))
                    ch6 = float(np.clip(flux / 30.0, 0.0, 2.5))
                ch7 = float(np.clip(float(np.std(mel_mean)) / 5.0, 0.0, 2.5))

        out_acoustic[b] = (ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7)
        out_counts[b] = 1.0


def build_position_features(
    num_steps: int,
    total_duration: float,
    offset_sec: float = 0.0,
    step_sec: float = 0.25,
) -> np.ndarray:
    dur = max(float(total_duration), offset_sec + float(num_steps) * step_sec, 1.0)
    t = offset_sec + (np.arange(num_steps, dtype=np.float32) + 0.5) * step_sec
    rel = np.clip(t / dur, 0.0, 1.0)
    from_start = np.clip(t / 600.0, 0.0, 1.0)
    from_end = np.clip((dur - t) / 600.0, 0.0, 1.0)
    return np.stack([rel, from_start, from_end], axis=-1).astype(np.float32)


def _weighted_median_np(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    if values.size == 1:
        return float(values[0])
    order = np.argsort(values)
    v_s = values[order]
    w_s = np.maximum(weights[order], 1e-6)
    cum = np.cumsum(w_s)
    idx = min(int(np.searchsorted(cum, 0.5 * cum[-1])), v_s.size - 1)
    return float(v_s[idx])


def _centroid_peak_time(
    b_probs: np.ndarray, peak_idx: int, step_sec: float, offset_sec: float, floor: float = 0.12
) -> float:
    t_len = b_probs.shape[0]
    radius = max(1, int(round(0.5 / step_sec)))
    lo = max(0, peak_idx - radius)
    hi = min(t_len, peak_idx + radius + 1)
    weights = np.maximum(0.0, b_probs[lo:hi] - floor)
    w_sum = float(weights.sum())
    if w_sum <= 1e-6:
        return offset_sec + (float(peak_idx) + 0.5) * step_sec
    indices = np.arange(lo, hi, dtype=np.float64)
    return offset_sec + (float(np.sum(indices * weights) / w_sum) + 0.5) * step_sec


def decode_segments_np(
    frame_probs: np.ndarray,
    boundary_probs: np.ndarray | None,
    video_probs: np.ndarray | None,
    offset_preds: np.ndarray | None = None,
    step_sec: float = 0.25,
    offset_sec: float = 0.0,
    sponsor_threshold: float = 0.88,
    other_threshold: float = 0.65,
    video_gate: float = 0.25,
    merge_gap_sec: float = 2.5,
) -> list[dict[str, Any]]:
    t_len = frame_probs.shape[0]
    if t_len == 0:
        return []

    min_dur_map = {"sponsor": 6.0, "selfpromo": 5.0, "interaction": 3.0, "intro": 3.0, "outro": 3.0}
    is_high_res = step_sec <= 0.5 + 1e-6
    lo_ratio_start = 0.80 if (is_high_res or offset_preds is not None) else 0.65
    lo_ratio_end = 0.68 if (is_high_res or offset_preds is not None) else 0.65
    win_start_sec = offset_sec
    win_end_sec = offset_sec + t_len * step_sec
    results: list[dict[str, Any]] = []

    for c_idx, cat in enumerate(CATEGORIES):
        hi_th = sponsor_threshold if cat == "sponsor" else other_threshold
        lo_th_start = hi_th * lo_ratio_start
        lo_th_end = hi_th * lo_ratio_end
        min_dur = min_dur_map[cat]

        if video_probs is not None and float(video_probs[c_idx]) < min(video_gate, hi_th * 0.5):
            continue

        probs = frame_probs[:, c_idx]
        if t_len >= 3:
            kernel = np.array([0.2, 0.6, 0.2] if is_high_res else [0.25, 0.5, 0.25], dtype=np.float32)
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
                                k_start = ks0 + int(np.argmax(b_start_col[ks0:ks1]))
                                if b_start_col[k_start] >= 0.45:
                                    valley = float(np.min(smooth[scan : k_start + 1]))
                                    strong_pair = b_end_col[scan] >= 0.65 and b_start_col[k_start] >= 0.65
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
                blocked = False
                if b_start_col is not None and b_end_col is not None:
                    has_end = float(np.max(b_end_col[max(0, prev_e - 1) : min(t_len, s + 1)])) >= 0.50
                    has_start = float(np.max(b_start_col[max(0, prev_e) : min(t_len, s + 2)])) >= 0.50
                    blocked = has_end and has_start
                if not blocked:
                    merged_spans[-1][1] = e
                    continue
            merged_spans.append([s, e])

        prev_cat_end: float | None = None
        for span_idx, (s, e) in enumerate(merged_spans):
            prev_span_end = merged_spans[span_idx - 1][1] if span_idx > 0 else -1
            next_span_start = merged_spans[span_idx + 1][0] if span_idx + 1 < len(merged_spans) else t_len
            raw_start = offset_sec + float(s) * step_sec
            raw_end = offset_sec + float(e + 1) * step_sec
            t_b_start = t_b_end = None
            peak_s_val = peak_e_val = 0.0

            if b_start_col is not None and b_end_col is not None:
                min_guard = max(1, int(round(2.0 / step_sec)))
                w_s0 = max(prev_span_end + 1, max(0, s - int(round(4.0 / step_sec))))
                w_s1 = min(t_len, min(e - min_guard + 1, s + int(round((10.0 if is_high_res else 6.0) / step_sec)) + 1))
                if w_s1 > w_s0:
                    peak_s = w_s0 + int(np.argmax(b_start_col[w_s0:w_s1]))
                    peak_s_val = float(b_start_col[peak_s])
                    if peak_s_val >= 0.25:
                        t_b_start = _centroid_peak_time(b_start_col, peak_s, step_sec, offset_sec)

                w_e0 = max(0, max(s + min_guard, e - int(round((8.0 if is_high_res else 5.0) / step_sec))))
                w_e1 = min(next_span_start, min(t_len, e + int(round(5.0 / step_sec)) + 1))
                if w_e1 > w_e0:
                    peak_e = w_e0 + int(np.argmax(b_end_col[w_e0:w_e1]))
                    peak_e_val = float(b_end_col[peak_e])
                    if peak_e_val >= 0.25:
                        t_b_end = _centroid_peak_time(b_end_col, peak_e, step_sec, offset_sec)

            t_off_start = t_off_end = None
            if offset_preds is not None:
                span_probs = probs[s : e + 1]
                conf_mask = span_probs >= max(lo_th_end, hi_th * 0.85)
                if not np.any(conf_mask):
                    conf_mask = np.ones_like(span_probs, dtype=bool)
                rel_idx = np.nonzero(conf_mask)[0] + s
                centers = offset_sec + (rel_idx.astype(np.float64) + 0.5) * step_sec
                w_votes = probs[rel_idx].astype(np.float64)
                t_off_start = _weighted_median_np(centers - offset_preds[rel_idx, c_idx, 0], w_votes)
                t_off_end = _weighted_median_np(centers + offset_preds[rel_idx, c_idx, 1], w_votes)

            if t_b_start is not None:
                if peak_s_val >= 0.45:
                    start_sec = 0.70 * t_b_start + 0.30 * t_off_start if (t_off_start is not None and abs(t_b_start - t_off_start) <= 6.0) else t_b_start
                else:
                    start_sec = 0.55 * t_b_start + 0.45 * t_off_start if (t_off_start is not None and abs(t_b_start - t_off_start) <= 10.0) else t_b_start
            elif t_off_start is not None:
                start_sec = 0.65 * float(np.clip(t_off_start, raw_start - 5.0, raw_end - min_dur)) + 0.35 * raw_start
            else:
                start_sec = raw_start

            if t_b_end is not None:
                if peak_e_val >= 0.45:
                    end_sec = 0.70 * t_b_end + 0.30 * t_off_end if (t_off_end is not None and abs(t_b_end - t_off_end) <= 6.0) else t_b_end
                else:
                    end_sec = 0.55 * t_b_end + 0.45 * t_off_end if (t_off_end is not None and abs(t_b_end - t_off_end) <= 10.0) else t_b_end
            elif t_off_end is not None:
                end_sec = 0.65 * float(np.clip(t_off_end, start_sec + min_dur, raw_end + 5.0)) + 0.35 * raw_end
            else:
                end_sec = raw_end

            start_sec = max(win_start_sec, min(start_sec, win_end_sec))
            if prev_cat_end is not None and start_sec < prev_cat_end:
                start_sec = prev_cat_end
            end_sec = max(start_sec, min(end_sec, win_end_sec))
            if end_sec - start_sec < min_dur:
                continue

            slice_s = max(0, int(math.floor((start_sec - offset_sec) / step_sec)))
            slice_e = min(t_len, max(slice_s + 1, int(math.ceil((end_sec - offset_sec) / step_sec))))
            conf = float(np.mean(probs[slice_s:slice_e]))
            if video_probs is not None:
                conf = float(0.75 * conf + 0.25 * float(video_probs[c_idx]))

            rounded_end = round(end_sec, 2)
            results.append(
                {
                    "category": cat,
                    "start": round(start_sec, 2),
                    "end": rounded_end,
                    "confidence": round(conf, 4),
                }
            )
            prev_cat_end = rounded_end

    results.sort(key=lambda x: (x["start"], x["end"]))
    return results


def decode_media_to_16k_mono(media_path: Path) -> np.ndarray:
    """Decode any audio/video file via `ffmpeg` (with stdlib `.wav` fallback for 16 kHz mono WAV)."""
    if media_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(media_path), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getframerate() == SAMPLE_RATE and wf.getsampwidth() == 2:
                    raw = wf.readframes(wf.getnframes())
                    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except wave.Error:
            pass

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not res.stdout:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg failed to decode {media_path}: {err}")
    usable = (len(res.stdout) // 4) * 4
    return np.frombuffer(res.stdout[:usable], dtype=np.float32).copy()


def run_onnx_inference(
    waveform: np.ndarray,
    models_dir: Path,
    providers: list[str],
    sponsor_threshold: float | None = None,
    other_threshold: float = 0.65,
) -> dict[str, Any]:
    enc_path = models_dir / "sensevoice_encoder.onnx"
    head_path = models_dir / "sponsor_head.onnx"
    cmvn_path = models_dir / "sensevoice_cmvn.json"
    meta_path = models_dir / "sponsor_head_meta.json"

    for req in (enc_path, head_path, cmvn_path):
        if not req.exists():
            raise FileNotFoundError(
                f"Missing required model file: {req}. Place compressed ONNX weights inside {models_dir} first."
            )

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    step_sec = float(meta.get("step_sec", 0.25))
    hz = 1.0 / step_sec
    eff_sponsor_th = (
        float(sponsor_threshold)
        if sponsor_threshold is not None
        else float(meta.get("recommended_threshold", 0.88))
    )

    means, vars_ = load_cmvn_json(cmvn_path)
    enc_sess = ort.InferenceSession(str(enc_path), providers=providers)
    head_sess = ort.InferenceSession(str(head_path), providers=providers)
    head_inputs = {inp.name for inp in head_sess.get_inputs()}
    is_v2 = "acoustic_feats" in head_inputs

    total_samples = waveform.shape[0]
    total_dur = total_samples / float(SAMPLE_RATE)
    total_steps = int(math.ceil(total_dur * hz))
    if total_steps <= 0:
        return {"duration_sec": round(total_dur, 2), "model_version": meta.get("model_version", "v2"), "segments": []}

    plan = build_chunk_plan(total_samples)
    feat_acc = np.zeros((total_steps, 512), dtype=np.float32)
    feat_cnt = np.zeros((total_steps,), dtype=np.float32)
    ac_acc = np.zeros((total_steps, ACOUSTIC_DIM), dtype=np.float32)
    ac_cnt = np.zeros((total_steps,), dtype=np.float32)

    for pad_s, pad_e, keep_s, keep_e in plan:
        s0 = max(0, int(round(pad_s * SAMPLE_RATE)))
        s1 = min(total_samples, int(round(pad_e * SAMPLE_RATE)))
        seg = waveform[s0:s1]
        if seg.shape[0] < FRAME_LENGTH:
            continue
        actual_pad_s = s0 / float(SAMPLE_RATE)

        fbank = compute_kaldi_fbank_np(seg)
        compute_acoustic_boundary_features_slice_np(
            seg, fbank, actual_pad_s, keep_s, keep_e, ac_acc, ac_cnt, step_sec=step_sec
        )
        lfr = apply_lfr_np(fbank)
        speech = apply_cmvn_np(lfr, means, vars_)[None, :, :]
        speech_lengths = np.array([speech.shape[1]], dtype=np.int32)
        enc_out = enc_sess.run(None, {"speech": speech, "speech_lengths": speech_lengths})[0][0]

        frame_times = actual_pad_s + (np.arange(enc_out.shape[0], dtype=np.float32) + 0.5) * LFR_FRAME_SEC
        in_core = (frame_times >= keep_s - 1e-6) & (frame_times < keep_e + 1e-6)
        bins = np.floor(frame_times / step_sec).astype(np.int64)
        valid = in_core & (bins >= 0) & (bins < total_steps)
        for idx, b in zip(np.flatnonzero(valid), bins[valid]):
            feat_acc[b] += enc_out[idx]
            feat_cnt[b] += 1.0

    nz = feat_cnt > 0
    feat_acc[nz] /= feat_cnt[nz, None]
    for arr, cnt in ((feat_acc, feat_cnt), (ac_acc, ac_cnt)):
        for i in range(1, total_steps):
            if cnt[i] == 0 and cnt[i - 1] > 0:
                arr[i] = arr[i - 1]
                cnt[i] = 1.0
        for i in range(total_steps - 2, -1, -1):
            if cnt[i] == 0 and cnt[i + 1] > 0:
                arr[i] = arr[i + 1]
                cnt[i] = 1.0

    # Sliding-window head inference (max 20-min window with 75% stride feathering)
    max_win = int(round(1200.0 / step_sec))
    stride = max(1, int(round(max_win * 0.75)))
    starts: list[int] = []
    cur = 0
    while cur < total_steps:
        if cur + max_win >= total_steps:
            starts.append(max(0, total_steps - max_win))
            break
        starts.append(cur)
        cur += stride

    fp_acc = np.zeros((total_steps, len(CATEGORIES)), dtype=np.float32)
    bp_acc = np.zeros((total_steps, len(CATEGORIES), 2), dtype=np.float32)
    op_acc = np.zeros((total_steps, len(CATEGORIES), 2), dtype=np.float32) if is_v2 else None
    w_acc = np.zeros((total_steps,), dtype=np.float32)
    vp_max = np.zeros((len(CATEGORIES),), dtype=np.float32)

    for w_idx, s0 in enumerate(starts):
        s1 = min(total_steps, s0 + max_win)
        w_len = s1 - s0
        pos = build_position_features(w_len, total_dur, offset_sec=s0 * step_sec, step_sec=step_sec)
        mask = np.ones((1, w_len), dtype=np.float32)
        if is_v2:
            fp, bp, op, vp = head_sess.run(
                None,
                {
                    "feats": feat_acc[s0:s1][None],
                    "acoustic_feats": ac_acc[s0:s1][None],
                    "pos_feats": pos[None],
                    "mask": mask,
                },
            )
        else:
            fp, bp, vp = head_sess.run(
                None,
                {"feats": feat_acc[s0:s1][None], "pos_feats": pos[None], "mask": mask},
            )
            op = None

        w = np.ones((w_len,), dtype=np.float32)
        fade = max(1, (max_win - stride) // 2)
        if w_idx > 0 and fade < w_len:
            w[:fade] = np.linspace(0.05, 1.0, fade, dtype=np.float32)
        if w_idx < len(starts) - 1 and fade < w_len:
            w[-fade:] = np.linspace(1.0, 0.05, fade, dtype=np.float32)

        fp_acc[s0:s1] += fp[0] * w[:, None]
        bp_acc[s0:s1] += bp[0] * w[:, None, None]
        if op_acc is not None and op is not None:
            op_acc[s0:s1] += op[0] * w[:, None, None]
        w_acc[s0:s1] += w
        vp_max = np.maximum(vp_max, vp[0])

    inv_w = 1.0 / np.maximum(w_acc, 1e-6)
    frame_probs = fp_acc * inv_w[:, None]
    boundary_probs = bp_acc * inv_w[:, None, None]
    offset_preds = op_acc * inv_w[:, None, None] if op_acc is not None else None

    segments = decode_segments_np(
        frame_probs=frame_probs,
        boundary_probs=boundary_probs,
        video_probs=vp_max,
        offset_preds=offset_preds,
        step_sec=step_sec,
        sponsor_threshold=eff_sponsor_th,
        other_threshold=other_threshold,
    )
    return {
        "duration_sec": round(total_dur, 2),
        "model_version": meta.get("model_version", "v2"),
        "sponsor_threshold": eff_sponsor_th,
        "segments": segments,
    }


def _format_srt_timestamp(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_srt(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for i, seg in enumerate(segments, start=1):
        pct = int(round(float(seg["confidence"]) * 100))
        lines.append(str(i))
        lines.append(f"{_format_srt_timestamp(float(seg['start']))} --> {_format_srt_timestamp(float(seg['end']))}")
        lines.append(f"[{seg['category'].upper()}] SponsorSkipperNet ({pct}%)")
        lines.append("")
    return "\n".join(lines)


def format_ffmpeg_chapters(segments: list[dict[str, Any]], duration_sec: float) -> str:
    """Format detected segments as FFmpeg `;FFMETADATA1` chapter markers."""
    lines = [";FFMETADATA1"]
    cursor = 0.0
    chapter_idx = 1

    def add_chapter(s: float, e: float, title: str) -> None:
        nonlocal chapter_idx
        if e - s < 0.2:
            return
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={int(round(s * 1000))}",
                f"END={int(round(e * 1000))}",
                f"title={title}",
                "",
            ]
        )
        chapter_idx += 1

    for seg in segments:
        s = max(cursor, float(seg["start"]))
        e = min(duration_sec, float(seg["end"]))
        if s > cursor + 0.5:
            add_chapter(cursor, s, f"Content {chapter_idx}")
        pct = int(round(float(seg["confidence"]) * 100))
        add_chapter(s, e, f"[{seg['category'].upper()}] ({pct}%)")
        cursor = max(cursor, e)

    if duration_sec > cursor + 0.5:
        add_chapter(cursor, duration_sec, f"Content {chapter_idx}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="SponsorSkipperNet standalone pure-audio ONNX CLI.")
    parser.add_argument("input_media", type=Path, help="Path to any local audio or video file")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "weights",
        help="Directory containing sensevoice_encoder.onnx, sponsor_head.onnx, sensevoice_cmvn.json",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Sponsor threshold (default: model meta 0.88)")
    parser.add_argument("--other-threshold", type=float, default=0.65, help="Threshold for non-sponsor categories")
    parser.add_argument("--format", choices=("json", "srt", "chapters"), default="json")
    parser.add_argument("--output", type=Path, default=None, help="Write output to file instead of stdout")
    parser.add_argument(
        "--providers",
        type=str,
        nargs="+",
        default=["CPUExecutionProvider"],
        help="ONNX Runtime execution providers (e.g. CUDAExecutionProvider CPUExecutionProvider)",
    )
    args = parser.parse_args()

    if not args.input_media.exists():
        print(f"Error: input media not found: {args.input_media}", file=sys.stderr)
        sys.exit(1)

    wav = decode_media_to_16k_mono(args.input_media)
    result = run_onnx_inference(
        waveform=wav,
        models_dir=args.models_dir,
        providers=args.providers,
        sponsor_threshold=args.threshold,
        other_threshold=args.other_threshold,
    )
    result["media"] = str(args.input_media)

    if args.format == "json":
        text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    elif args.format == "srt":
        text = format_srt(result["segments"])
    else:
        text = format_ffmpeg_chapters(result["segments"], float(result["duration_sec"]))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
