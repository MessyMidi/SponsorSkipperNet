---
language:
  - zh
  - en
  - multilingual
license: mit
library_name: onnxruntime
pipeline_tag: audio-classification
tags:
  - audio
  - sponsor-detection
  - ad-skipping
  - temporal-action-localization
  - sensevoice
  - conformer
  - actionformer
  - onnx
  - webgpu
  - local-ai
metrics:
  - f1
  - precision
  - recall
  - pr_auc
model-index:
  - name: SponsorSkipperNet-v1.2
    results:
      - task:
          type: temporal-action-localization
          name: Pure-Audio Sponsor Segment Localization (Default Shipped v1.2)
        dataset:
          name: Unseen-Creator Held-Out Online Video Audio Benchmark
          type: creator-disjoint-validation
          split: validation (1,249 frozen videos, 0 creator overlap)
        metrics:
          - name: Sponsor Frame PR-AUC
            type: pr_auc
            value: 0.9427
          - name: Sponsor Segment F1 @ IoU>=0.5 (default th=0.85)
            type: f1
            value: 0.9043
          - name: Sponsor Segment Precision @ IoU>=0.5 (th=0.85)
            type: precision
            value: 0.9824
          - name: Sponsor Segment Recall @ IoU>=0.5 (th=0.85)
            type: recall
            value: 0.8377
          - name: Sponsor Mean IoU (matched TP, th=0.85)
            type: mean_iou
            value: 0.9414
          - name: Ad-Free False Positive Rate (th=0.85 / strict th=0.90)
            type: fpr
            value: 0.0068
  - name: SponsorSkipperNet-v1.1
    results:
      - task:
          type: temporal-action-localization
          name: Pure-Audio Sponsor Segment Localization (Previous Shipped v1.1)
        dataset:
          name: Unseen-Creator Held-Out Online Video Audio Benchmark
          type: creator-disjoint-validation
          split: validation (1,249 frozen videos, 0 creator overlap)
        metrics:
          - name: Sponsor Frame PR-AUC
            type: pr_auc
            value: 0.9351
          - name: Sponsor Segment F1 @ IoU>=0.5 (default th=0.85)
            type: f1
            value: 0.8994
          - name: Sponsor Segment Precision @ IoU>=0.5 (th=0.85)
            type: precision
            value: 0.9656
          - name: Sponsor Segment Recall @ IoU>=0.5 (th=0.85)
            type: recall
            value: 0.8417
          - name: Sponsor Mean IoU (matched TP, th=0.85)
            type: mean_iou
            value: 0.9368
          - name: Ad-Free False Positive Rate (th=0.85 / strict th=0.90)
            type: fpr
            value: 0.022
  - name: SponsorSkipperNet-v1-Full
    results:
      - task:
          type: temporal-action-localization
          name: Pure-Audio Sponsor Segment Localization (70-Layer Reference)
        dataset:
          name: Unseen-Creator Held-Out Online Video Audio Benchmark
          type: creator-disjoint-validation
          split: validation (1,249 videos, 0 creator overlap)
        metrics:
          - name: Sponsor Frame PR-AUC
            type: pr_auc
            value: 0.9455
          - name: Sponsor Segment F1 @ IoU>=0.5 (th=0.88)
            type: f1
            value: 0.9095
          - name: Sponsor Segment Precision @ IoU>=0.5 (th=0.88)
            type: precision
            value: 0.9780
          - name: Sponsor Segment Recall @ IoU>=0.5 (th=0.88)
            type: recall
            value: 0.8499
          - name: Sponsor Mean IoU (matched TP)
            type: mean_iou
            value: 0.9366
          - name: Ad-Free False Positive Rate (th=0.88)
            type: fpr
            value: 0.0085
---

# Model Card: SponsorSkipperNet v1.2

## 1. Model Summary

**SponsorSkipperNet v1.2** is a compact, **pure-audio** temporal segment localization system that detects in-video sponsor reads, self-promotions, interaction reminders, intros, and outros directly from raw audio — without ASR transcripts, video frames, metadata scraping, or cloud APIs.

The default shipped **`v1.2`** release pairs a **Stage-2 bit-exact Mixed-QAT distilled 14-layer SenseVoice audio encoder** trained for 22.8k total steps over 40,000 videos (`44.3M` params → **`28.85 MiB` mixed Q4/Q8 `MatMulNBits`**: top-3 `tp_encoders` in Q8 `b128`, remaining 11 layers in Q4 `b64`, **`67.3%`** non-blank 25k-vocab CTC match, **`1.0000`** real-audio quantization parity, **5× fewer layers** than the 70-layer teacher) with a **5-layer SwiGLU RoPE Conformer 4.0 Hz temporal localization head** featuring 10-channel symmetric/local-contrast cues and bit-exact Q4-QAT 50/50 hybrid soup (`d_model=256`, `6.68M` params → **`5.76 MiB` Q4 `MatMulNBits`**, calibrated temperature `T = 1.8`). Both stages export to standard ONNX opset-17, keeping the complete browser extension archive around **38 MiB**.

On the frozen **1,249-video unseen-creator benchmark** (zero creator overlap between train and validation):
- **Shipped `v1.2` (`34.66 MiB` total weights)**: **0.9427 Sponsor Frame PR-AUC** (`+0.76%` vs `v1.1`), **0.9108 Peak Segment F1 @ IoU ≥ 0.5** (surpassing the 166 MB 70L `v1-full` reference!), **0.9043 F1** at default `th=0.85` (**`98.24%`** precision, `83.77%` recall, **`0.9414`** mean IoU, **`0.68%`** ad-free FPR — **3.2× lower** than `v1.1`, **`2.08%`** hard-neg FPR — **2× lower**, **`3.12s`** start MAE with **`0.96s`** median, **`0.68s`** end MAE; safe `th=0.88` reaches `0.51%` FPR / `98.21%` precision / `0.8970` F1; strict `th=0.90` reaches **`0.34%`** FPR / **`98.50%`** precision / **`0.8859`** F1).
- **Previous `v1.1` (`34.59 MiB` total weights)**: `0.9351` PR-AUC, `0.8994` F1 @ `th=0.85` (`96.56%` P, `84.17%` R, `2.20%` FPR, `4.17%` hard-neg FPR, `3.43s` start MAE, `0.72s` end MAE; `0.8779` F1 / `0.34%` FPR @ `th=0.90`).
- **High-Accuracy Reference `v1-full` (`~166 MB` weights, 70-layer backbone)**: `0.9455` PR-AUC, `0.9095` F1 @ IoU ≥ 0.5 (`97.80%` precision, `84.99%` recall, `0.85%` ad-free FPR, `0.89s` end MAE).

---

## 2. Model Details & Architecture

### Specifications

| Property | Shipped `v1.2` (Default) | Reference `v1-full` |
| --- | --- | --- |
| **Model Name** | `SponsorSkipperNet-v1.2` | `SponsorSkipperNet-v1-Full` |
| **Audio Backbone** | 22.8k-step Stage-2 bit-exact Mixed-QAT 14-layer SenseVoice SANM encoder (`44.3M` params, `67.3%` non-blank CTC match) | 70-layer SenseVoice-Small encoder (`221.1M` params) |
| **Localization Head** | 4.0 Hz 1D U-Net + 5L SwiGLU RoPE Conformer + 10-ch symmetric/local-contrast cues + ActionFormer offsets (`d_model=256`, `ffn_mult=2.5`, `6.68M` params, Stage-1 + bit-exact Q4-QAT 50/50 soup) | 4.0 Hz 1D U-Net + 6L RoPE Conformer + ActionFormer offsets (`d_model=384`, `11.8M` params) |
| **Temporal Resolution** | `4.0 Hz` (`0.25s` per step) / `1.0 Hz` global reasoning bottleneck | `4.0 Hz` (`0.25s` per step) / `1.0 Hz` global reasoning bottleneck |
| **Output Categories (5)** | `sponsor`, `selfpromo`, `interaction`, `intro`, `outro` | `sponsor`, `selfpromo`, `interaction`, `intro`, `outro` |
| **Default Operating Threshold** | `0.85` (`T = 1.8` baked into ONNX); `0.88` safe / `0.90` strict | `0.88` (`T = 2.1` baked into ONNX) |
| **Quantized Weight Size** | **`34.66 MiB`** (`28.85 MiB` Q4/Q8 enc + `5.76 MiB` Q4 b32 head) | `~166.2 MB` (`142.6 MB` Q4 b32 enc + `23.6 MB` FP16 head) |
| **License** | MIT | MIT |

### End-to-End Architecture

```mermaid
flowchart TD
    A["16 kHz Mono Audio Waveform"] --> B["Kaldi 80-Mel Fbank (25ms/10ms)<br/>+ LFR(7, 6) + CMVN [T_lfr, 560]"]
    A --> C["8-Dim Local Acoustic Cues (4.0 Hz)<br/>RMS, Silence, RMS-Std, ZCR,<br/>Low/High Mel, Flux, Contrast"]
    B --> D["Distilled 14L Audio Encoder ONNX<br/>(30s chunks, 2s overlap)<br/>[B, T_lfr, 512]"]
    D --> E["4.0 Hz Temporal Grid Pooling<br/>[B, T, 512]"]
    E --> F["ONNX-Native 10-Ch Symmetric Cues<br/>bwd/fwd jumps (0.25s/1s/4s),<br/>4s & 12s L/R contrast, global_dev, norm"]
    E --> G["Stem Fusion (d_model = 256)"]
    C --> G
    F --> G
    P["3-Ch Position Features<br/>rel_pos, dist_start, dist_end"] --> G
    G --> H["4.0 Hz Local Conv Encoder (k=7, dil=1,2)"]
    H --> I["2.0 Hz Downsample + Local Conv"]
    I --> J["1.0 Hz Bottleneck: Local Conv +<br/>5-Layer SwiGLU RoPE Conformer (dw k=15)"]
    J --> K["2.0 Hz Skip-Connected U-Net Decoder"]
    K --> L["4.0 Hz Skip-Connected U-Net Decoder"]
    L --> M1["Frame Probs [B, T, 5]<br/>(Temperature T=1.8)"]
    L --> M2["Boundary Probs [B, T, 5, 2]<br/>(Start / End Gaussian Peaks)"]
    L --> M3["ActionFormer Offsets [B, T, 5, 2]<br/>(d_left, d_right in seconds)"]
    J --> M4["Attention-Pooled Video Probs [B, 5]"]
    M1 --> N["Post-Processing Decoder<br/>Asymmetric Hysteresis + Double-Boundary Split<br/>+ Sub-Step Centroid + Offset Median Consensus"]
    M2 --> N
    M3 --> N
    M4 --> N
    N --> O["Continuous Skip Segments<br/>(category, start, end, confidence)"]
```

### ONNX Tensor I/O Contract

All model versions share the exact same ONNX tensor contract:

| Model File | Input Tensors | Output Tensors |
| --- | --- | --- |
| `sensevoice_encoder.onnx` | `speech: float32[B, T_lfr, 560]`<br>`speech_lengths: int32[B]` | `encoder_out: float32[B, T_lfr, 512]` |
| `sponsor_head.onnx` | `feats: float32[B, T, 512]`<br>`acoustic_feats: float32[B, T, 8]`<br>`pos_feats: float32[B, T, 3]`<br>`mask: float32[B, T]` | `frame_probs: float32[B, T, 5]`<br>`boundary_probs: float32[B, T, 5, 2]`<br>`offset_preds: float32[B, T, 5, 2]`<br>`video_probs: float32[B, 5]` |

---

## 3. Intended Use & Out-of-Scope Uses

### Intended Uses
- Client-side browser playback enhancement for skipping or marking embedded sponsor reads, intros, outros, and promos on standard HTML5 `<video>` / `<audio>` players.
- Offline media indexing, subtitle generation, and chapter extraction via `inference/predict.py`.
- Open-source research on pure-audio temporal action localization and edge WebGPU model compression.

### Out-of-Scope Uses
- Automated content moderation, legal compliance adjudication, or ad-billing verification without human review.
- Zero-latency (<1s) live broadcast streams (SponsorSkipperNet uses bidirectional temporal windows for high boundary precision).
- Platform-specific API scraping or bypassing DRM/access controls (inference operates strictly on local decoded PCM audio).

---

## 4. Training Data & Privacy

- **Corpus Composition**: Trained on a diverse crowd-labeled online video audio corpus spanning **40,000 videos across 9,523 unique creators** (tech reviews, commentary, tutorials, gaming, vlogs, science, and podcasts), including both sponsored videos and verified ad-free / hard-negative videos.
- **Data Hygiene**:
  - Malformed and full-video spam annotations (`>= 85%` of total duration) are stripped prior to target generation.
  - Strict **creator-disjoint GroupSplit** guarantees **0 creator overlap** between training and validation so metrics measure generalization to unseen speakers, microphones, and transition styles.
- **Privacy**:
  - No transcripts or text are generated, stored, or transmitted.
  - All runtime inference executes locally on-device (WebGPU or CPU WASM / ONNX Runtime).

---

## 5. Training & Distillation Procedure

1. **Encoder Distillation (`SenseVoice-Lite-14L v1.2`)**: Distilled from the 70-layer SenseVoice-Small teacher over 40,000 videos using **Stage-2 Bit-Exact Mixed-QAT Triple-KD**:
   - Exact ONNX Runtime `MatMulNBits` symmetric signed-max STE quantization (`Q4 b64` on `encoders0+encoders`, `Q8 b128` on top-3 `tp_encoders`), achieving **`1.0000`** real-audio parity between PyTorch and ONNX Runtime;
   - Relaxed intermediate layer constraint (`0.35`) paired with 60 ms + 4.0 Hz + 1.0 Hz pooled alignment and 10-channel symmetric boundary-contrast alignment;
   - Boosted non-blank top-64 sparse 25,055-token CTC logit KL distillation (`67.3%` lexical match) and 25k-video 70L Super-Teacher task-KD (`0.9506` PR-AUC / `0.9219` F1) with hard-negative oversampling.
2. **Head Training & Multi-Teacher Ensemble KD (`SponsorSkipperNet v1.2`)**: Trained on **26,582 bit-faithful quantized 14L sequences** (`21,061` train / `3,552` unseen-creator val) with:
   - Creator-balanced length-bucketed sampling (per-creator weight capped at `15` videos/epoch; `1.35×` hard-negative boost) and expanded Ad-Splice CutMix (`p = 0.25`).
   - Multi-task loss: Quality Focal Loss + top-5% OHEM + **3-second negative-window Peak-FP suppression BCE** (crushing ad-free and hard-negative false-positive spikes) + refined pre-ad lead-in guard + short-ad boost + Soft 1D Dice + Gaussian boundary focal loss + asymmetric start-weighted ActionFormer DIoU/Smooth-L1 offsets + video-level presence BCE + **2-teacher 70L ensemble KD** (frame + all-5-class boundaries + sponsor offsets + video).
3. **Bit-Exact Q4-QAT Cooldown, Hybrid Soup & Calibration**:
   - 1,316-step bit-exact ORT `Q4 b32` STE QAT cooldown from Stage-1 `soup3`, followed by 50/50 Stage-1 + QAT hybrid weight averaging (`zero` inference overhead).
   - Post-hoc temperature calibration (`T = 1.8`) baked into `sponsor_head.onnx` so user thresholds map cleanly across `[0.85, 0.90]`.

---

## 6. Evaluation Results

All primary metrics below are measured on the **1,249-video unseen-creator held-out validation set** (`0` creator overlap with training), alongside expanded **1,783-video** and **3,552-video (989 unseen creators)** splits.

### Sponsor Localization Operating Points

#### Shipped Default: `SponsorSkipperNet v1.2` (`34.66 MiB` Total Weights, `5×` Faster)

| Operating Point | Threshold | IoU | F1 | Precision | Recall | Mean IoU | Ad-Free FPR | Hard-Neg FPR | Start MAE (Med) | End MAE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **High Recall / Peak F1** | `0.60` | `≥ 0.5` | **`0.9108`** | `95.51%` | **`87.04%`** | `0.9367` | `2.37%` | **`2.08%`** | **`3.10s`** (`0.96s`) | `0.77s` |
| **Default (Recommended)** | `0.85` | `≥ 0.5` | **`0.9043`** | **`98.24%`** | **`83.77%`** | **`0.9414`** | **`0.68%`** | **`2.08%`** | **`3.12s`** (`0.96s`) | **`0.68s`** |
| **Safe (`≤ 0.6%` FPR)** | `0.88` | `≥ 0.5` | **`0.8970`** | **`98.21%`** | **`82.54%`** | **`0.9419`** | **`0.51%`** | **`2.08%`** | `3.15s` | **`0.69s`** |
| **Strict (`≤ 0.4%` FPR)** | `0.90` | `≥ 0.5` | **`0.8859`** | **`98.50%`** | **`80.49%`** | **`0.9425`** | **`0.34%`** | **`2.08%`** | `3.12s` | `0.75s` |

- **Overall `v1.2` Sponsor Frame PR-AUC**: **`0.9427`** on Frozen-1249 (`+0.76%` vs `v1.1`).
- **Expanded 1,783-video unseen-creator split**: **`0.9457`** PR-AUC (`+0.97%` vs `v1.1`), Peak F1 **`0.9027`** (`+1.06%`), Default `@0.85` F1 **`0.8965`** (`98.04%` P / `82.58%` R / **`1.06%`** FPR / **`3.03%`** hard-neg FPR / `3.05s` start MAE / `0.81s` end MAE), Strict `@0.90` F1 **`0.8724`** (`0.53%` FPR / `1.52%` hard-neg FPR).
- **Full 3,552-video (989 unseen creators) split**: **`0.9433`** PR-AUC, Peak F1 **`0.8954`**, Default `@0.85` F1 **`0.8826`** (`97.42%` P / `80.67%` R / `1.73%` FPR / **`2.95s`** start MAE / `0.90s` end MAE), Strict `@0.90` F1 **`0.8562`** (`1.01%` FPR).

#### Previous Release: `SponsorSkipperNet v1.1` (`34.59 MiB` Total Weights)

| Operating Point | Threshold | IoU | F1 | Precision | Recall | Mean IoU | Ad-Free FPR | Hard-Neg FPR | Start MAE (Med) | End MAE (≤2s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **High Recall / Peak F1** | `0.80` | `≥ 0.5` | `0.9022` | `96.14%` | `84.99%` | `0.9356` | `2.54%` | `4.17%` | `3.44s` | `0.72s` |
| **Default** | `0.85` | `≥ 0.5` | `0.8994` | `96.56%` | `84.17%` | `0.9368` | `2.20%` | `4.17%` | `3.43s` (`1.32s`) | `0.72s` (`94.5%`) |
| **Safe ≈ 1% FPR** | `0.88` | `≥ 0.5` | `0.8897` | `98.03%` | `81.45%` | `0.9396` | `1.19%` | `2.08%` | `3.30s` | `0.71s` |
| **Strict (`≤ 0.4%` FPR)** | `0.90` | `≥ 0.5` | `0.8779` | `98.81%` | `78.99%` | `0.9402` | `0.34%` | `2.08%` | `3.32s` | `0.72s` |

- **Overall `v1.1` Sponsor Frame PR-AUC**: `0.9351` (`0.9360` on Expanded-1783).

#### High-Accuracy Reference: `SponsorSkipperNet v1-Full` (70-Layer Backbone)

| Operating Point | Threshold | IoU | F1 | Precision | Recall | Mean IoU | Ad-Free FPR | Hard-Neg FPR | Start MAE (Med) | End MAE (Med / ≤2s) | TP / FP / FN |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Default / Safe ≤ 1% FPR** | `0.88` | `≥ 0.5` | **0.9095** | **97.80%** | **84.99%** | **0.9366** | **0.85%** | **2.08%** | `3.27s` (`1.20s`) | `0.89s` (`0.35s` / `92.9%`) | `623 / 14 / 110` |
| **Default (relaxed IoU)** | `0.88` | `≥ 0.3` | **0.9153** | **98.43%** | **85.54%** | `0.9335` | `0.85%` | `2.08%` | — | — | `627 / 10 / 106` |
| **High Recall / Safe ≤ 2% FPR** | `0.84` | `≥ 0.5` | `0.9082` | `96.62%` | `85.68%` | `0.9364` | `1.86%` | `2.08%` | `3.23s` | `0.89s` | — |

- **Overall `v1-full` Sponsor Frame PR-AUC**: **0.9455** (`59.71%` of matched starts within ±2s; `92.94%` of matched ends within ±2s).

### All 5 Categories (Unseen-Creator Validation, Frozen-1249)

| Category | `v1.2` Frame PR-AUC | `v1.1` Frame PR-AUC | `v1-full` Frame PR-AUC | Default Action |
| --- | :---: | :---: | :---: | :---: |
| **`sponsor`** | **`0.9427`** | `0.9351` | `0.9455` | Auto Skip |
| `intro` | `0.6060` | `0.6147` | `0.6358` | Manual Prompt |
| `selfpromo` | **`0.4508`** (`2.19×` vs `v1.1`!) | `0.2059` | `0.0925` | Manual Prompt |
| `interaction` | **`0.2256`** | `0.2036` | `0.1837` | Manual Prompt |
| `outro` | `0.1174` | `0.1193` | `0.1384` | Manual Prompt |

> [!NOTE]
> `sponsor` and `intro` carry the strongest audio-only signal. Secondary classes (`selfpromo`, `interaction`, `outro`) default to **Manual Prompt** to avoid unwanted auto-skips.

### Compression & Real-Audio Quantization Parity

Verified end-to-end on real unseen-creator raw audio files (including short `< 20s` segments and hard negatives) at `th = 0.85`:

| Variant | Encoder Size | Head Size | Total Weights | Real-Audio Feat Cos | Real-Audio F1@0.5 (ONNX vs Offline) | 1,249-Video Val PR-AUC / F1 (`@0.85`) | Ad-Free FPR (`@0.85`) | Status |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 Reference (70L)** | `885.98 MB` | `47.1 MB` | `933.1 MB` | `1.000` | Reference | `0.9455` / `0.9095` (`@0.88`) | `0.85%` | Reference |
| **`v1-full` Q4 (`b32`) + FP16 Head (70L)** | `142.61 MB` | `23.6 MB` | `166.2 MB` | `0.967` | Exact E2E parity | `0.9455` / `0.9095` (`@0.88`) | `0.85%` | Reference |
| **`v1.1` QAD Mix Q4(`b64`)+TP-Q8(`b128`) + QAT Q4 Head (14L)** | `28.85 MiB` | `5.69 MiB` | `34.59 MiB` | `0.9935` (`MAE 0.0037`) | `0.9333` vs `0.9333` (`0.0%` FPR) | `0.9351` / `0.8994` (`0.9026` peak) | `2.20%` (`0.34%` @0.90) | Superseded (`v1.3.0`) |
| **Shipped `v1.2` Bit-Exact QAT Mix Q4(`b64`)+TP-Q8(`b128`) + 5L SwiGLU Q4 Head (14L)** | **`28.85 MiB`** | **`5.76 MiB`** | **`34.66 MiB`** | **`1.0000`** (`MAE 0.0000`) | **`0.9231` vs `0.9231` (`P=100% / R=85.7%`, `0.0%` FPR)** | **`0.9427` / `0.9043` (`0.9108` peak)** | **`0.68%` (`0.34%` @0.90)** | **Shipped Default (`v1.3.1+`)** |

---

## 7. Limitations & Risks

- **Soft-Segue Start Variance**: Creators often bridge naturally from content into a sponsor read ("speaking of which..."). End boundaries are sharp (`0.68s` MAE), while start boundaries have higher natural annotation ambiguity (`3.12s` MAE, `0.96s` median). The player UI always provides a one-click **Undo** action.
- **Language Distribution**: Although the SenseVoice backbone is multilingual (Mandarin, Cantonese, English, Japanese, Korean), the localization head was primarily trained on Chinese-dominant and bilingual creator speech; other languages benefit from fine-tuning via `docs/training.md`.
- **Full-Video Sponsored Reviews**: Dedicated product-review videos whose entire duration sounds promotional are protected by the **≥75% Full-Video Guardrail**, which demotes full-length spans to a manual prompt instead of skipping to EOF.
- **DRM / Opaque Streams**: When a site blocks range prefetching, the extension falls back to live Web Audio capture and analyzes audio as it plays.

---

## 8. Compute Footprint

- **Training**: Single consumer RTX-class GPU (BF16 mixed precision); 12-epoch `SponsorSkipperNet v1.2` head training completes in under 1.5 hours on pre-extracted 4 Hz features.
- **Inference**: Runs locally on WebGPU (~30–100× realtime) or CPU WASM / ONNX Runtime (~10–30× realtime) with zero cloud server footprint.

---

## 9. Citation

```bibtex
@software{sponsorskippernet,
  title   = {SponsorSkipperNet: Local Pure-Audio Neural Sponsor Localization},
  author  = {SponsorSkipperNet Contributors},
  year    = {2026},
  version = {1.2},
  license = {MIT}
}
```
