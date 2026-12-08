# Architecture

This document describes the internal design of SponsorSkipperNet: platform-neutral audio acquisition, heuristic timeline overlay discovery, local ONNX inference, and playback safety guardrails.

## End-to-End Pipeline

```mermaid
flowchart LR
    M["HTML5 Video / Audio Page"] --> A["3-Tier Audio Acquisition<br/>Prefetch / MSE Tap / Live Web Audio"]
    A --> B["Offscreen Audio Frontend<br/>16 kHz Mono -> Kaldi 80-Mel Fbank<br/>+ LFR(7,6) + CMVN + 8-Dim Acoustic"]
    B --> C["Audio Encoder ONNX<br/>(WebGPU / WASM)"]
    C --> D["SponsorSkipperNet v1.2 Head ONNX<br/>(4 Hz Temporal Localization)"]
    D --> E["Streaming Stabilizer &<br/>Skip Engine"]
    E --> F["Heuristic Progress Bar Overlay<br/>+ Inline Fallback Bar + Undo Notice"]
```

## 1. Platform-Neutral Audio Acquisition (3-Tier Cascade)

Because SponsorSkipperNet contains zero site-specific scrapers or API integrations, the extension captures audio from standard browser media primitives using a three-tier cascade:

1. **Strategy A — Speculative ISO BMFF `sidx` & Byte-Range Prefetch** (`extension/src/core/prefetch-guesser.ts`)
   - Observes standard audio media URLs and `Range` headers via the MAIN-world media hook (`extension/src/injected/media-hook.ts`).
   - Parses ISO BMFF `sidx` boxes (v0/v1) when available, or extrapolates HTTP `Range: bytes=start-end` slices on range-capable streams to scan ahead of the playhead.
2. **Strategy B — Sequential Segment Template Guesser** (`extension/src/core/prefetch-guesser.ts`)
   - Detects numbered audio segment URL patterns (e.g. `seg-12.m4s`, `chunk_004.webm`, `?sq=18`) and prefetches upcoming segments with exponential backoff and automatic circuit-breaking on `403`/`404`.
3. **Strategy C — MSE Buffer Tap & Live Web Audio Fallback** (`extension/src/core/media-sniffer.ts`, `extension/src/core/live-audio-capture.ts`)
   - Taps `MediaSource` / `SourceBuffer.appendBuffer` audio chunks in memory as the player buffers them.
   - If media streams are opaque or non-prefetchable, transparently attaches a non-destructive `AudioContext.createMediaElementSource` -> `destination` tap to analyze audio as it plays.

## 2. Heuristic Progress-Bar Discovery & Inline Fallback Bar

To render color-coded segment markers across arbitrary web players without site-specific CSS selectors, `extension/src/core/progress-bar-finder.ts` runs a scored multi-signal heuristic:

- Walks the active player container and open ShadowDOM roots for `role="slider"`, `<input type="range">`, `<progress>`, and horizontal timeline track elements.
- Uses a two-tick `TimelineCorrelationTracker` to verify that candidate inner fill elements advance proportionally to `media.currentTime / media.duration`.
- When a site renders a canvas-only or closed-ShadowDOM timeline that cannot be overlaid directly, gracefully draws a slim flush timeline bar along the bottom inside edge of the `<video>` element.

## 3. Local ONNX Inference (`v1.2`)

Inference runs inside a Chromium Manifest V3 Offscreen Document (`extension/src/offscreen/index.ts`) using `onnxruntime-web` (WebGPU preferred, automatic CPU WASM SIMD fallback):

1. **Audio Frontend (`extension/src/core/fbank.ts`)**: Resamples chunks to 16 kHz mono, computes Kaldi-compatible 80-bin Mel filterbanks (`25 ms` window / `10 ms` hop), applies LFR(`m=7, n=6`) and CMVN (`weights/sensevoice_cmvn.json`), and extracts 8-dimensional 4.0 Hz local acoustic cues (RMS, silence ratio, RMS-std, ZCR, low/high Mel energy, spectral flux, spectral contrast).
2. **Audio Encoder (`sensevoice_encoder.onnx`, `28.85 MiB`)**: Stage-2 bit-exact Mixed-QAT distilled 14-layer SANM encoder quantized with mixed-precision `MatMulNBits` (top-3 `tp_encoders` in 8-bit `block_size=128` symmetric, remaining 11 layers in 4-bit `block_size=64` symmetric; `1.0000` real-audio quantization parity), processed in 30s chunks with 2s overlap.
3. **Temporal Localization Head (`sponsor_head.onnx`, `5.76 MiB`)**: 4.0 Hz 1D Temporal U-Net + 5-layer SwiGLU RoPE Conformer + 10-channel symmetric/local-contrast cues + ActionFormer boundary offset regression head (`d_model=256`, Stage-1 + bit-exact Q4-QAT 50/50 hybrid soup quantized to 4-bit `MatMulNBits`, calibrated `T=1.8`).
4. **Post-Processing (`extension/src/core/sponsor-decoder.ts`)**: Asymmetric hysteresis thresholding, double-boundary splitting, sub-step centroid peak snapping, and offset median consensus.

### ONNX Tensor Contract

| Model | Inputs | Outputs |
| --- | --- | --- |
| `sensevoice_encoder.onnx` | `speech: float32[B, T_lfr, 560]`<br>`speech_lengths: int32[B]` | `encoder_out: float32[B, T_lfr, 512]` |
| `sponsor_head.onnx` | `feats: float32[B, T, 512]`<br>`acoustic_feats: float32[B, T, 8]`<br>`pos_feats: float32[B, T, 3]`<br>`mask: float32[B, T]` | `frame_probs: float32[B, T, 5]`<br>`boundary_probs: float32[B, T, 5, 2]`<br>`offset_preds: float32[B, T, 5, 2]`<br>`video_probs: float32[B, 5]` |

## 4. Playback Safety Guardrails

- **Streaming Stabilization**: Prevents detected segment boundaries from jittering as new audio windows finish scanning (`extension/src/content/index.ts`).
- **Manual-Seek Respect**: Seeking manually into a marked segment does not force an immediate re-skip unless explicitly enabled in Settings.
- **Instant Undo**: Every auto-skip displays a dismissible Undo pill (`Enter` to undo / skip, `Backspace` to dismiss) and blocks re-skipping the undone segment.
- **Full-Video Guardrail**: Segments spanning `≥ 75%` of total duration (such as dedicated product reviews) are automatically demoted from auto-skip to a manual prompt so playback never jumps straight to the end.

## 5. Repository Layout

```text
.
├── docs/                   # Architecture & training documentation
├── extension/              # Chromium MV3 extension (TypeScript + ONNX Runtime Web)
│   ├── public/             # manifest.json, popup, offscreen, styles, icons
│   ├── src/
│   │   ├── core/           # fbank, decoder, skip-engine, prefetch-guesser, progress-bar-finder
│   │   ├── injected/       # Generic MAIN-world MediaSource / fetch / XHR observer
│   │   ├── content/        # SkipController, PlayerUI, inline fallback bar, orchestrator
│   │   ├── offscreen/      # WebGPU / WASM ONNX inference worker
│   │   ├── background/     # Cache, range fetcher, offscreen lifecycle
│   │   └── popup/          # Settings UI & custom head loader
│   └── tests/              # Vitest unit, heuristic & DSP parity tests
├── inference/              # Standalone pure-NumPy + ONNX Runtime CLI (`predict.py`)
├── training/               # JSONL-manifest PyTorch training, Model Soup & ONNX export
├── weights/                # Pretrained `v1.2` ONNX weights & metadata
├── scripts/                # `sync-weights.mjs` helper
├── MODEL_CARD.md           # Full model card & benchmarks
└── .github/workflows/      # CI tests & tagged GitHub Releases
```
