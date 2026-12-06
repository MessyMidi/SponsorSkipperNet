"""Generic SenseVoice-Small Encoder + 8-dim Acoustic Boundary Feature Extractor.

Reads a platform-neutral JSONL manifest (`video_id`, `audio_path`, `duration`, `segments`),
decodes each media file to 16 kHz mono float32 via `ffmpeg`, extracts 4.0 Hz (0.25s)
SenseVoice-Small encoder representations `[T, 512]` FP16 alongside 8 local acoustic
boundary channels `[T, 8]` FP16, and writes `<out-dir>/<video_id>.npz`.

Requires optional `[extract]` dependencies (`funasr`, `torchaudio`, `modelscope`) and `ffmpeg`.

Usage:
    python -m src.extract_features --manifest data/dataset.jsonl --out-dir data/features_4hz
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from src.dataset_schema import load_jsonl_manifest, sanitize_video_id

console = Console()

SAMPLE_RATE = 16000
CHUNK_SEC = 30.0
OVERLAP_SEC = 2.0
MIN_TAIL_CHUNK_SEC = 6.0
LFR_FRAME_SEC = 0.06  # 10ms frame_shift * lfr_n=6 = 60ms per LFR token
FBANK_SHIFT_SEC = 0.01
FBANK_CENTER_OFFSET_SEC = 0.0125  # 25ms window center
ACOUSTIC_DIM = 8
PREFIX_TOKEN_IDS = [0, 1, 2, 15]  # auto-language, event, emotion, woitn (official SenseVoice order)


def decode_audio_16k_mono(audio_path: Path) -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono float32 via pure-C ffmpeg pipe."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    creationflags = (
        subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        if os.name == "nt"
        else 0
    )
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
        creationflags=creationflags,
    )
    if res.returncode != 0 or not res.stdout:
        err = res.stderr.decode("utf-8", errors="ignore").strip()[:160]
        raise RuntimeError(f"ffmpeg decode rc={res.returncode}: {err}")
    usable = (len(res.stdout) // 4) * 4
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(res.stdout[:usable], dtype=np.float32).copy()


def build_chunk_plan(
    total_samples: int,
    chunk_sec: float = CHUNK_SEC,
    overlap_sec: float = OVERLAP_SEC,
    min_tail_sec: float = MIN_TAIL_CHUNK_SEC,
) -> list[tuple[float, float, float, float]]:
    """Build `(pad_start_sec, pad_end_sec, keep_start_sec, keep_end_sec)` covering `[0, total_dur]`."""
    total_dur = total_samples / SAMPLE_RATE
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

    plan: list[tuple[float, float, float, float]] = []
    for keep_s, keep_e in core_edges:
        pad_s = max(0.0, keep_s - overlap_sec)
        pad_e = min(total_dur, keep_e + overlap_sec)
        plan.append((pad_s, pad_e, keep_s, keep_e))
    return plan


def _compute_acoustic_bin_scalar(
    wav_chunk: np.ndarray,
    fbank_chunk: np.ndarray,
    s0: int,
    s1: int,
    f0: int,
    f1: int,
    out_row: np.ndarray,
) -> None:
    w = wav_chunk[s0:s1].astype(np.float64, copy=False)
    rms_all = math.sqrt(float(np.mean(w * w)))
    ch0 = float(np.clip((math.log10(rms_all + 1e-5) + 2.5) / 2.0, -2.0, 2.0))

    sub_n = 10
    sub_len = max(1, w.shape[0] // sub_n)
    sub_rms = np.empty(sub_n, dtype=np.float64)
    sub_log = np.empty(sub_n, dtype=np.float64)
    actual_subs = 0
    for k in range(sub_n):
        a = k * sub_len
        if a >= w.shape[0]:
            break
        b_idx = w.shape[0] if k == sub_n - 1 else min(w.shape[0], a + sub_len)
        sw = w[a:b_idx]
        r = math.sqrt(float(np.mean(sw * sw)))
        sub_rms[actual_subs] = r
        sub_log[actual_subs] = math.log10(r + 1e-5)
        actual_subs += 1
    ch1 = float(np.mean(sub_rms[:actual_subs] < 0.008)) if actual_subs > 0 else 1.0
    ch2 = float(np.clip(np.std(sub_log[:actual_subs]), 0.0, 2.0)) if actual_subs > 1 else 0.0

    if w.shape[0] >= 2:
        zcr = float(np.mean((w[:-1] >= 0.0) != (w[1:] >= 0.0)))
    else:
        zcr = 0.0
    ch3 = float(np.clip(zcr * 4.0, 0.0, 2.0))

    ch4 = ch5 = ch6 = ch7 = 0.0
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

    out_row[0] = ch0
    out_row[1] = ch1
    out_row[2] = ch2
    out_row[3] = ch3
    out_row[4] = ch4
    out_row[5] = ch5
    out_row[6] = ch6
    out_row[7] = ch7


def _compute_fbank_bin_scalar(fbank_chunk: np.ndarray, f0: int, f1: int, out_row: np.ndarray) -> None:
    if f1 <= f0:
        out_row[4:8] = 0.0
        return
    fb = fbank_chunk[f0:f1].astype(np.float64, copy=False)
    mel_mean = np.mean(fb, axis=0)
    overall = float(np.mean(mel_mean))
    out_row[4] = float(np.clip((float(np.mean(mel_mean[:20])) - overall) / 10.0, -2.0, 2.0))
    out_row[5] = float(np.clip((float(np.mean(mel_mean[55:80])) - overall) / 10.0, -2.0, 2.0))
    if fb.shape[0] >= 2:
        diffs = fb[1:] - fb[:-1]
        flux = float(np.mean(np.sqrt(np.sum(diffs * diffs, axis=1))))
        out_row[6] = float(np.clip(flux / 30.0, 0.0, 2.5))
    else:
        out_row[6] = 0.0
    out_row[7] = float(np.clip(float(np.std(mel_mean)) / 5.0, 0.0, 2.5))


def _find_contiguous_uniform_run(starts: np.ndarray, ends: np.ndarray, target_len: int) -> tuple[int, int]:
    n = starts.shape[0]
    if n == 0 or target_len <= 0:
        return 0, 0
    ok = (ends - starts) == target_len
    if not np.any(ok):
        return 0, 0
    best_s = best_e = 0
    i = 0
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i + 1
        while j < n and ok[j] and starts[j] == ends[j - 1]:
            j += 1
        if (j - i) > (best_e - best_s):
            best_s, best_e = i, j
        i = j
    return best_s, best_e


def compute_acoustic_boundary_features_slice(
    wav_chunk: np.ndarray,
    fbank_chunk: np.ndarray,
    chunk_start_sec: float,
    keep_start_sec: float,
    keep_end_sec: float,
    out_acoustic: np.ndarray,
    out_counts: np.ndarray,
    step_sec: float = 0.25,
) -> None:
    """Populate 8 strictly local acoustic boundary channels matching `extension/src/core/fbank.ts` 1:1."""
    total_bins = out_acoustic.shape[0]
    if total_bins <= 0 or wav_chunk.size == 0:
        return

    b_start = max(0, int(math.floor(keep_start_sec / step_sec)))
    b_end = min(total_bins, int(math.ceil(keep_end_sec / step_sec)))
    if b_end <= b_start:
        return

    n_samples = wav_chunk.shape[0]
    n_fbank = fbank_chunk.shape[0]

    bins_all = np.arange(b_start, b_end, dtype=np.int64)
    bin_t0 = bins_all * step_sec
    bin_t1 = (bins_all + 1) * step_sec
    bin_mid = 0.5 * (bin_t0 + bin_t1)
    in_keep = (bin_mid >= keep_start_sec - 1e-6) & (bin_mid < keep_end_sec + 1e-6)
    if not np.any(in_keep):
        return

    bins = bins_all[in_keep]
    t0 = bin_t0[in_keep]
    t1 = bin_t1[in_keep]
    s0 = np.clip(np.rint((t0 - chunk_start_sec) * SAMPLE_RATE).astype(np.int64), 0, n_samples)
    s1 = np.clip(np.rint((t1 - chunk_start_sec) * SAMPLE_RATE).astype(np.int64), 0, n_samples)
    valid_w = s1 > s0
    if not np.any(valid_w):
        return

    bins = bins[valid_w]
    t0 = t0[valid_w]
    t1 = t1[valid_w]
    s0 = s0[valid_w]
    s1 = s1[valid_w]
    m_bins = bins.shape[0]

    if n_fbank > 0:
        rel_t0 = t0 - chunk_start_sec
        rel_t1 = t1 - chunk_start_sec
        f0 = np.clip(np.ceil((rel_t0 - FBANK_CENTER_OFFSET_SEC - 1e-9) / FBANK_SHIFT_SEC).astype(np.int64), 0, n_fbank)
        f1 = np.clip(np.ceil((rel_t1 - FBANK_CENTER_OFFSET_SEC - 1e-9) / FBANK_SHIFT_SEC).astype(np.int64), 0, n_fbank)
    else:
        f0 = np.zeros(m_bins, dtype=np.int64)
        f1 = np.zeros(m_bins, dtype=np.int64)

    win_samples = int(round(step_sec * SAMPLE_RATE))
    wav_vec_s, wav_vec_e = (
        _find_contiguous_uniform_run(s0, s1, win_samples)
        if (win_samples >= 20 and win_samples % 10 == 0)
        else (0, 0)
    )

    if wav_vec_e - wav_vec_s >= 4:
        n_v = wav_vec_e - wav_vec_s
        w_slice = wav_chunk[s0[wav_vec_s] : s1[wav_vec_e - 1]].astype(np.float32, copy=False)
        w_mat = w_slice.reshape(n_v, win_samples)
        w_sq = w_mat * w_mat

        rms_all = np.sqrt(np.mean(w_sq, axis=1, dtype=np.float64))
        ch0 = np.clip((np.log10(rms_all + 1e-5) + 2.5) / 2.0, -2.0, 2.0)

        sub_rms = np.sqrt(np.mean(w_sq.reshape(n_v, 10, win_samples // 10), axis=2, dtype=np.float64))
        ch1 = np.mean(sub_rms < 0.008, axis=1)
        ch2 = np.clip(np.std(np.log10(sub_rms + 1e-5), axis=1), 0.0, 2.0)

        pos = w_mat >= 0.0
        zcr = np.mean(pos[:, :-1] != pos[:, 1:], axis=1)
        ch3 = np.clip(zcr * 4.0, 0.0, 2.0)

        v_bins = bins[wav_vec_s:wav_vec_e]
        out_acoustic[v_bins, 0] = ch0
        out_acoustic[v_bins, 1] = ch1
        out_acoustic[v_bins, 2] = ch2
        out_acoustic[v_bins, 3] = ch3
        out_counts[v_bins] = 1.0

        win_fbank = int(round(step_sec / FBANK_SHIFT_SEC))
        f0_sub = f0[wav_vec_s:wav_vec_e]
        f1_sub = f1[wav_vec_s:wav_vec_e]
        fb_s, fb_e = (
            _find_contiguous_uniform_run(f0_sub, f1_sub, win_fbank)
            if (n_fbank > 0 and win_fbank >= 2)
            else (0, 0)
        )
        if fb_e - fb_s >= 4:
            k_v = fb_e - fb_s
            fb_slice = fbank_chunk[f0_sub[fb_s] : f1_sub[fb_e - 1]].astype(np.float32, copy=False)
            fb_mat = fb_slice.reshape(k_v, win_fbank, fbank_chunk.shape[1])
            mel_mean = np.mean(fb_mat, axis=1, dtype=np.float64)
            overall = np.mean(mel_mean, axis=1)
            ch4 = np.clip((np.mean(mel_mean[:, :20], axis=1) - overall) / 10.0, -2.0, 2.0)
            ch5 = np.clip((np.mean(mel_mean[:, 55:80], axis=1) - overall) / 10.0, -2.0, 2.0)
            diffs = fb_mat[:, 1:, :] - fb_mat[:, :-1, :]
            flux = np.mean(np.sqrt(np.sum(diffs * diffs, axis=2, dtype=np.float64)), axis=1)
            ch6 = np.clip(flux / 30.0, 0.0, 2.5)
            ch7 = np.clip(np.std(mel_mean, axis=1) / 5.0, 0.0, 2.5)

            fb_bins = v_bins[fb_s:fb_e]
            out_acoustic[fb_bins, 4] = ch4
            out_acoustic[fb_bins, 5] = ch5
            out_acoustic[fb_bins, 6] = ch6
            out_acoustic[fb_bins, 7] = ch7

            for local_i in range(0, fb_s):
                _compute_fbank_bin_scalar(fbank_chunk, int(f0_sub[local_i]), int(f1_sub[local_i]), out_acoustic[v_bins[local_i]])
            for local_i in range(fb_e, n_v):
                _compute_fbank_bin_scalar(fbank_chunk, int(f0_sub[local_i]), int(f1_sub[local_i]), out_acoustic[v_bins[local_i]])
        else:
            for local_i in range(n_v):
                _compute_fbank_bin_scalar(fbank_chunk, int(f0_sub[local_i]), int(f1_sub[local_i]), out_acoustic[v_bins[local_i]])

        for i in range(0, wav_vec_s):
            b = int(bins[i])
            _compute_acoustic_bin_scalar(wav_chunk, fbank_chunk, int(s0[i]), int(s1[i]), int(f0[i]), int(f1[i]), out_acoustic[b])
            out_counts[b] = 1.0
        for i in range(wav_vec_e, m_bins):
            b = int(bins[i])
            _compute_acoustic_bin_scalar(wav_chunk, fbank_chunk, int(s0[i]), int(s1[i]), int(f0[i]), int(f1[i]), out_acoustic[b])
            out_counts[b] = 1.0
    else:
        for i in range(m_bins):
            b = int(bins[i])
            _compute_acoustic_bin_scalar(wav_chunk, fbank_chunk, int(s0[i]), int(s1[i]), int(f0[i]), int(f1[i]), out_acoustic[b])
            out_counts[b] = 1.0


@torch.no_grad()
def extract_chunk_frontend_and_acoustic_np(
    wav: np.ndarray,
    frontend: Any,
    hz: float = 4.0,
    overlap_sec: float = OVERLAP_SEC,
) -> tuple[list[tuple[np.ndarray, float, float, float]], np.ndarray, int, float]:
    """Compute SenseVoice LFR+CMVN chunks (with overlap context) + 8-dim acoustic boundary features."""
    import torchaudio.compliance.kaldi as kaldi
    from funasr.frontends.wav_frontend import apply_cmvn, apply_lfr

    total_samples = wav.shape[0]
    total_dur_sec = total_samples / SAMPLE_RATE
    step_sec = 1.0 / hz
    total_steps = int(math.ceil(total_dur_sec * hz))
    if total_samples < int(SAMPLE_RATE * 0.5) or total_steps <= 0:
        return [], np.zeros((0, ACOUSTIC_DIM), dtype=np.float16), 0, 0.0

    plan = build_chunk_plan(total_samples, chunk_sec=CHUNK_SEC, overlap_sec=overlap_sec)
    chunk_specs: list[tuple[np.ndarray, float, float, float]] = []
    acoustic_acc = np.zeros((total_steps, ACOUSTIC_DIM), dtype=np.float32)
    acoustic_cnt = np.zeros((total_steps,), dtype=np.float32)

    for pad_s, pad_e, keep_s, keep_e in plan:
        s0 = max(0, int(round(pad_s * SAMPLE_RATE)))
        s1 = min(total_samples, int(round(pad_e * SAMPLE_RATE)))
        seg = wav[s0:s1]
        if seg.shape[0] < 400:
            continue
        actual_pad_s = s0 / SAMPLE_RATE

        seg_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))
        if frontend.upsacle_samples:
            seg_t = seg_t * (1 << 15)
        fbank_t = kaldi.fbank(
            seg_t.unsqueeze(0),
            num_mel_bins=frontend.n_mels,
            frame_length=min(frontend.frame_length, seg.shape[0] / frontend.fs * 1000.0),
            frame_shift=frontend.frame_shift,
            dither=frontend.dither,
            energy_floor=0.0,
            window_type=frontend.window,
            sample_frequency=frontend.fs,
            snip_edges=frontend.snip_edges,
        )

        compute_acoustic_boundary_features_slice(
            wav_chunk=seg,
            fbank_chunk=fbank_t.numpy(),
            chunk_start_sec=actual_pad_s,
            keep_start_sec=keep_s,
            keep_end_sec=keep_e,
            out_acoustic=acoustic_acc,
            out_counts=acoustic_cnt,
            step_sec=step_sec,
        )

        mat = fbank_t
        if frontend.lfr_m != 1 or frontend.lfr_n != 1:
            mat = apply_lfr(mat, frontend.lfr_m, frontend.lfr_n)
        if frontend.cmvn is not None:
            mat = apply_cmvn(mat, frontend.cmvn)

        chunk_specs.append((mat.numpy().astype(np.float16, copy=False), actual_pad_s, keep_s, keep_e))

    for b in range(1, total_steps):
        if acoustic_cnt[b] == 0 and acoustic_cnt[b - 1] > 0:
            acoustic_acc[b] = acoustic_acc[b - 1]
            acoustic_cnt[b] = 1.0
    for b in range(total_steps - 2, -1, -1):
        if acoustic_cnt[b] == 0 and acoustic_cnt[b + 1] > 0:
            acoustic_acc[b] = acoustic_acc[b + 1]
            acoustic_cnt[b] = 1.0

    return chunk_specs, acoustic_acc.astype(np.float16), total_steps, total_dur_sec


def pool_chunk_outputs_to_grid(
    chunk_enc_specs: list[tuple[np.ndarray, float, float, float]],
    total_steps: int,
    step_sec: float = 0.25,
) -> np.ndarray:
    """Pool 60ms SenseVoice encoder chunk outputs into uniform `1/step_sec` Hz `[total_steps, 512]`."""
    if total_steps <= 0 or not chunk_enc_specs:
        return np.zeros((0, 512), dtype=np.float16)

    dim = chunk_enc_specs[0][0].shape[-1]
    out_t = torch.zeros((total_steps, dim), dtype=torch.float32)
    counts = np.zeros((total_steps,), dtype=np.float32)

    for enc, pad_start_sec, keep_start_sec, keep_end_sec in chunk_enc_specs:
        if enc.shape[0] == 0:
            continue
        frame_times = pad_start_sec + (np.arange(enc.shape[0], dtype=np.float32) + 0.5) * LFR_FRAME_SEC
        in_core = (frame_times >= keep_start_sec - 1e-6) & (frame_times < keep_end_sec + 1e-6)
        bin_indices = np.floor(frame_times / step_sec).astype(np.int64)
        valid = in_core & (bin_indices >= 0) & (bin_indices < total_steps)
        bin_indices = bin_indices[valid]
        if bin_indices.size == 0:
            continue
        enc_valid = np.ascontiguousarray(enc[valid], dtype=np.float32)
        out_t.index_add_(0, torch.from_numpy(bin_indices), torch.from_numpy(enc_valid))
        counts += np.bincount(bin_indices, minlength=total_steps).astype(np.float32, copy=False)

    out = out_t.numpy()
    nonzero = counts > 0
    out[nonzero] /= counts[nonzero, None]

    for s in range(1, total_steps):
        if counts[s] == 0 and counts[s - 1] > 0:
            out[s] = out[s - 1]
            counts[s] = 1.0
    for s in range(total_steps - 2, -1, -1):
        if counts[s] == 0 and counts[s + 1] > 0:
            out[s] = out[s + 1]
            counts[s] = 1.0

    return out.astype(np.float16)


def patch_sensevoice_sdpa(model: Any) -> int:
    """Replace FunASR MultiHeadedAttentionSANM unfused attention with PyTorch SDPA."""
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return 0
    patched = 0
    for mod in encoder.modules():
        if type(mod).__name__ != "MultiHeadedAttentionSANM":
            continue
        if not (hasattr(mod, "forward_qkv") and hasattr(mod, "forward_fsmn") and hasattr(mod, "linear_out")):
            continue

        def _make_fwd(m: Any):
            def _fwd_sdpa(
                x: torch.Tensor,
                mask: torch.Tensor | None,
                mask_shfit_chunk: torch.Tensor | None = None,
                mask_att_chunk_encoder: torch.Tensor | None = None,
            ) -> torch.Tensor:
                q_h, k_h, v_h, v = m.forward_qkv(x)
                fsmn_memory = m.forward_fsmn(v, mask, mask_shfit_chunk)
                attn_mask = None
                if mask is not None:
                    eff_mask = mask * mask_att_chunk_encoder if mask_att_chunk_encoder is not None else mask
                    attn_mask = eff_mask.unsqueeze(1).ne(0)
                ctx = F.scaled_dot_product_attention(
                    q_h,
                    k_h,
                    v_h,
                    attn_mask=attn_mask,
                    dropout_p=0.0,
                    is_causal=False,
                )
                ctx = ctx.transpose(1, 2).contiguous().view(ctx.size(0), -1, m.h * m.d_k)
                return m.linear_out(ctx) + fsmn_memory

            return _fwd_sdpa

        mod.forward = _make_fwd(mod)
        patched += 1
    return patched


@torch.no_grad()
def encode_chunks_batched(
    chunk_feats: list[np.ndarray],
    model: Any,
    prefix_embed: torch.Tensor,
    device: torch.device,
    batch_size: int = 48,
) -> list[np.ndarray]:
    """Run SenseVoiceEncoderSmall over LFR chunks in length-sorted GPU/CPU batches."""
    n_chunks = len(chunk_feats)
    if n_chunks == 0:
        return []

    use_bf16 = device.type == "cuda"
    order = (
        sorted(range(n_chunks), key=lambda k: chunk_feats[k].shape[0], reverse=True)
        if n_chunks > batch_size
        else list(range(n_chunks))
    )
    results: list[np.ndarray | None] = [None] * n_chunks

    for i in range(0, n_chunks, batch_size):
        batch_indices = order[i : i + batch_size]
        bsz = len(batch_indices)
        lengths = [chunk_feats[idx].shape[0] for idx in batch_indices]
        max_len = max(lengths)
        feat_dim = chunk_feats[batch_indices[0]].shape[1]

        if use_bf16:
            padded_cpu = torch.zeros((bsz, max_len, feat_dim), dtype=torch.float16)
            for b, idx in enumerate(batch_indices):
                c = chunk_feats[idx]
                padded_cpu[b, : c.shape[0]] = torch.from_numpy(c.astype(np.float16, copy=False))
            padded = padded_cpu.to(device, non_blocking=True).float()
        else:
            padded = torch.zeros((bsz, max_len, feat_dim), dtype=torch.float32)
            for b, idx in enumerate(batch_indices):
                c = chunk_feats[idx]
                padded[b, : c.shape[0]] = torch.from_numpy(c.astype(np.float32, copy=False))
            padded = padded.to(device, non_blocking=True)

        lens_gpu = torch.tensor(lengths, dtype=torch.int32, device=device)
        prefix = prefix_embed.expand(bsz, -1, -1)
        inp = torch.cat([prefix, padded], dim=1)
        inp_lens = lens_gpu + 4

        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            enc_out, _ = model.encoder(inp, inp_lens)

        enc_cpu = enc_out[:, 4:, :].to(torch.float16).cpu().numpy()
        for b, (idx, orig_len) in enumerate(zip(batch_indices, lengths)):
            results[idx] = enc_cpu[b, :orig_len]

    return [r for r in results if r is not None]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 4Hz SenseVoice + 8-dim acoustic features from a JSONL manifest."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Path to dataset.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .npz features")
    parser.add_argument("--model-id", type=str, default="iic/SenseVoiceSmall")
    parser.add_argument("--hz", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--decode-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from funasr import AutoModel

    records, _ = load_jsonl_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    todo: list[tuple[str, Path, Path]] = []
    for rec in records:
        if rec.audio_path is None or not rec.audio_path.exists():
            continue
        out_path = args.out_dir / f"{sanitize_video_id(rec.video_id)}.npz"
        if out_path.exists() and not args.overwrite:
            continue
        todo.append((rec.video_id, rec.audio_path, out_path))

    if not todo:
        console.print("[yellow]No pending audio files to extract.[/yellow]")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.print(f"Loading {args.model_id} on {device} for {len(todo):,} media files...")
    auto = AutoModel(model=args.model_id, device=str(device), disable_update=True)
    sv_model = auto.model.eval().to(device)
    patched = patch_sensevoice_sdpa(sv_model)
    frontend = auto.kwargs["frontend"]
    prefix_ids = torch.tensor([PREFIX_TOKEN_IDS], dtype=torch.long, device=device)
    with torch.no_grad():
        prefix_embed = sv_model.embed(prefix_ids).detach()
    console.print(f"Patched {patched} SANM attention layers with SDPA.")

    step_sec = 1.0 / args.hz
    ok_count = 0
    err_count = 0

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.decode_workers)) as pool,
        Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress,
    ):
        task = progress.add_task("Extracting features", total=len(todo))
        futs = {pool.submit(decode_audio_16k_mono, audio_p): (vid, out_p) for vid, audio_p, out_p in todo}
        for fut in concurrent.futures.as_completed(futs):
            vid, out_p = futs[fut]
            try:
                wav = fut.result()
                chunk_specs, acoustic_fp16, total_steps, total_dur = extract_chunk_frontend_and_acoustic_np(
                    wav, frontend, hz=args.hz
                )
                if not chunk_specs or total_steps <= 0:
                    err_count += 1
                    progress.advance(task)
                    continue
                enc_list = encode_chunks_batched(
                    [c[0] for c in chunk_specs],
                    sv_model,
                    prefix_embed,
                    device,
                    batch_size=args.batch_size,
                )
                enc_specs = [
                    (enc, pad_s, keep_s, keep_e)
                    for enc, (_, pad_s, keep_s, keep_e) in zip(enc_list, chunk_specs)
                ]
                feats_fp16 = pool_chunk_outputs_to_grid(enc_specs, total_steps=total_steps, step_sec=step_sec)
                tmp_path = out_p.with_suffix(".tmp.npz")
                np.savez(
                    tmp_path,
                    feats=feats_fp16,
                    acoustic=acoustic_fp16,
                    step_sec=np.float32(step_sec),
                    duration=np.float32(total_dur),
                )
                tmp_path.replace(out_p)
                ok_count += 1
            except Exception as exc:  # noqa: BLE001
                err_count += 1
                console.print(f"[red]Failed {vid}:[/red] {exc}")
            progress.advance(task)

    console.print(f"[bold green]Extraction finished[/bold green] ok={ok_count:,} err={err_count:,}")


if __name__ == "__main__":
    main()
