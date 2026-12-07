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
  - name: SponsorSkipperNet-v1.1
    results:
      - task:
          type: temporal-action-localization
          name: Pure-Audio Sponsor Segment Localization (Default Shipped v1.1)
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
  - name: SponsorSkipperNet-v1
    results:
      - task:
          type: temporal-action-localization
          name: Pure-Audio Sponsor Segment Localization (Default Shipped v1)
        dataset:
          name: Unseen-Creator Held-Out Online Video Audio Benchmark
          type: creator-disjoint-validation
          split: validation (1,249 videos, 0 creator overlap)
        metrics:
          - name: Sponsor Frame PR-AUC
            type: pr_auc
            value: 0.9121
          - name: Sponsor Segment F1 @ IoU>=0.5 (default th=0.85)
            type: f1
            value: 0.8685
          - name: Sponsor Segment Precision @ IoU>=0.5 (th=0.85)
            type: precision
            value: 0.9603
          - name: Sponsor Segment Recall @ IoU>=0.5 (th=0.85)
            type: recall
            value: 0.7926
          - name: Sponsor Mean IoU (matched TP, th=0.85)
            type: mean_iou
            value: 0.9249
          - name: Ad-Free False Positive Rate (th=0.85)
            type: fpr
            value: 0.0153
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

# Model Card: SponsorSkipperNet v1.1

## 1. Model Summary

**SponsorSkipperNet v1.1** is a compact, **pure-audio** temporal segment localization system that detects in-video sponsor reads, self-promotions, interaction reminders, intros, and outros directly from raw audio — without ASR transcripts, video frames, metadata scraping, or cloud APIs.

The default shipped **`v1.1`** release pairs a **16.8k-step QAD-distilled 14-layer SenseVoice audio encoder** trained over 25,000 videos (`44.3M` params → **`28.85 MiB` mixed Q4/Q8 `MatMulNBits`**: top-3 `tp_encoders` in Q8 `b128`, remaining 11 layers in Q4 `b64`, `0.9989` synthetic / `0.9935` real-audio cosine fidelity vs BF16, **5× fewer layers** than the 70-layer teacher) with a **Stage-1 + Q4-QAT hybrid-soup 4.0 Hz temporal localization head** (`d_model=256`, 4 RoPE Conformer layers, `6.72M` params → **`5.69 MiB` Q4 `MatMulNBits`**, calibrated temperature `T = 2.5`). Both stages export to standard ONNX opset-17, keeping the complete browser extension archive around **38 MiB** (`62.4 MiB` unpacked).

On the frozen **1,249-video unseen-creator benchmark** (zero creator overlap between train and validation):
- **Shipped `v1.1` (`34.59 MiB` total weights)**: **0.9351 Sponsor Frame PR-AUC** (`+2.30%` vs `v1`), **0.8994 Segment F1 @ IoU ≥ 0.5** at default `th=0.85` (`96.56%` precision, `84.17%` recall, **`0.9368`** mean IoU, `2.20%` ad-free FPR, `3.43s` start MAE, **`0.72s`** end MAE with **`94.5%`** within ±2s; peak F1 **`0.9022`** @ `th=0.80`; safe `th=0.88` reaches `1.19%` FPR / `98.03%` precision / `0.8897` F1; strict `th=0.90` reaches **`0.34%`** ad-free FPR / **`98.81%`** precision / **`0.8779`** F1).
- **Previous `v1` (`34.58 MiB` total weights)**: `0.9121` PR-AUC, `0.8685` F1 @ `th=0.85` (`96.03%` P, `79.26%` R, `1.53%` FPR, `0.98s` end MAE; `0.8545` F1 / `0.51%` FPR @ `th=0.90`).
- **High-Accuracy Reference `v1-full` (`~166 MB` weights, 70-layer backbone)**: `0.9455` PR-AUC, `0.9095` F1 @ IoU ≥ 0.5 (`97.80%` precision, `84.99%` recall, `0.85%` ad-free FPR, `0.89s` end MAE).

---

## 2. Model Details & Architecture

### Specifications

| Property | Shipped `v1.1` (Default) | Reference `v1-full` |
| --- | --- | --- |
| **Model Name** | `SponsorSkipperNet-v1.1` | `SponsorSkipperNet-v1-Full` |
| **Audio Backbone** | 16.8k-step QAD-distilled 14-layer SenseVoice SANM encoder (`44.3M` params, `65.2%` non-blank CTC match) | 70-layer SenseVoice-Small encoder (`221.1M` params) |
| **Localization Head** | 4.0 Hz 1D U-Net + 4L RoPE Conformer + ActionFormer offsets (`d_model=256`, `6.72M` params, Stage-1 + Q4-QAT hybrid soup) | 4.0 Hz 1D U-Net + 6L RoPE Conformer + ActionFormer offsets (`d_model=384`, `11.8M` params) |
| **Temporal Resolution** | `4.0 Hz` (`0.25s` per step) / `1.0 Hz` global reasoning bottleneck | `4.0 Hz` (`0.25s` per step) / `1.0 Hz` global reasoning bottleneck |
| **Output Categories (5)** | `sponsor`, `selfpromo`, `interaction`, `intro`, `outro` | `sponsor`, `selfpromo`, `interaction`, `intro`, `outro` |
| **Default Operating Threshold** | `0.85` (`T = 2.5` baked into ONNX); `0.88` safe / `0.90` strict | `0.88` (`T = 2.1` baked into ONNX) |
| **Quantized Weight Size** | **`34.59 MiB`** (`28.85 MiB` Q4/Q8 enc + `5.69 MiB` Q4 b32 head) | `~166.2 MB` (`142.6 MB` Q4 b32 enc + `23.6 MB` FP16 head) |
| **License** | MIT | MIT |

### End-to-End Architecture

```mermaid
flowchart TD
    A["16 kHz Mono Audio Waveform"] --> B["Kaldi 80-Mel Fbank (25ms/10ms)<br/>+ LFR(7, 6) + CMVN [T_lfr, 560]"]
    A --> C["8-Dim Local Acoustic Cues (4.0 Hz)<br/>RMS, Silence, RMS-Std, ZCR,<br/>Low/High Mel, Flux, Contrast"]
    B --> D["Distilled 14L Audio Encoder ONNX<br/>(30s chunks, 2s overlap)<br/>[B, T_lfr, 512]"]
    D --> E["4.0 Hz Temporal Grid Pooling<br/>[B, T, 512]"]
    E --> F["ONNX-Native 5-Ch Multi-Horizon Cues<br/>jump1 (0.25s), jump4 (1s), jump16 (4s),<br/>global_dev, feat_norm_rel"]
    E --> G["Stem Fusion (d_model = 256)"]
    C --> G
    F --> G
    P["3-Ch Position Features<br/>rel_pos, dist_start, dist_end"] --> G
    G --> H["4.0 Hz Local Conv Encoder (k=7, dil=1,2)"]
    H --> I["2.0 Hz Downsample + Local Conv"]
    I --> J["1.0 Hz Bottleneck: Local Conv +<br/>4-Layer RoPE Conformer (dw k=15)"]
    J --> K["2.0 Hz Skip-Connected U-Net Decoder"]
    K --> L["4.0 Hz Skip-Connected U-Net Decoder"]
    L --> M1["Frame Probs [B, T, 5]<br/>(Temperature T=2.2)"]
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

Both `v1` and `v1-full` share the exact same ONNX tensor contract:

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

- **Corpus Composition**: Trained on a diverse crowd-labeled online video audio corpus spanning tech reviews, commentary, tutorials, gaming, vlogs, science, and podcasts, including both sponsored videos and verified ad-free / hard-negative videos.
- **Data Hygiene**:
  - Malformed and full-video spam annotations (`>= 85%` of total duration) are stripped prior to target generation.
  - Strict **creator-disjoint GroupSplit** guarantees **0 creator overlap** between training and validation so metrics measure generalization to unseen speakers, microphones, and transition styles.
- **Privacy**:
  - No transcripts or text are generated, stored, or transmitted.
  - All runtime inference executes locally on-device (WebGPU or CPU WASM / ONNX Runtime).

---

## 5. Training & Distillation Procedure

1. **Encoder Distillation (`SenseVoice-Lite-14L`)**: Distilled from the 70-layer SenseVoice-Small teacher using **Triple-KD**:
   - 8-tap progressive 60 ms intermediate layer alignment;
   - Top-32 sparse 25,055-token CTC logit KL distillation to preserve lexical Mandarin + English semantics inside 14 layers;
   - 4.0 Hz frozen `v1-full` task-level feature distillation.
2. **Head Training & Distillation (`SponsorSkipperNet-v1`)**: Trained on 4.0 Hz distilled features + 8-dim acoustic cues with:
   - Creator-balanced length-bucketed sampling (per-creator weight capped at `15` videos/epoch; `1.35×` hard-negative boost).
   - Ad-splice CutMix (`p = 0.25`), Q4 quantization-scale Gaussian feature noise (`std <= 0.30`), channel gain jitter, SpecAugment time masking, and streaming prefix crops.
   - Multi-task loss: Quality Focal Loss + branchless top-5% OHEM + pre-ad lead-in negative guard + Soft 1D Dice + Gaussian boundary focal loss + ActionFormer DIoU/Smooth-L1 offsets + video-level presence BCE + response-level teacher KD (`lambda = 0.35`).
3. **Model Soup & Calibration**:
   - Uniform weight averaging across top validation checkpoints (`epochs 9, 10, 14, 18`) with zero inference overhead.
   - Post-hoc temperature calibration (`T = 2.2`) baked into `sponsor_head.onnx` so user thresholds map cleanly across `[0.80, 0.90]`.

---

## 6. Evaluation Results

All metrics below are measured on the **1,249-video unseen-creator held-out validation set** (`0` creator overlap with training).

### Sponsor Localization Operating Points

#### Shipped Default: `SponsorSkipperNet v1.1` (`34.59 MiB` Total Weights, `5×` Faster)

| Operating Point | Threshold | IoU | F1 | Precision | Recall | Mean IoU | Ad-Free FPR | Hard-Neg FPR | Start MAE (Med) | End MAE (≤2s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **High Recall / Peak F1** | `0.80` | `≥ 0.5` | **`0.9022`** | `96.14%` | **`84.99%`** | `0.9356` | `2.54%` | `4.17%` | `3.44s` | **`0.72s`** |
| **Default (Recommended)** | `0.85` | `≥ 0.5` | **`0.8994`** | **`96.56%`** | **`84.17%`** | **`0.9368`** | `2.20%` | `4.17%` | **`3.43s`** (`1.32s`) | **`0.72s`** (`94.5%`) |
| **Safe ≈ 1% FPR** | `0.88` | `≥ 0.5` | **`0.8897`** | **`98.03%`** | **`81.45%`** | **`0.9396`** | **`1.19%`** | **`2.08%`** | **`3.30s`** | **`0.71s`** |
| **Strict (≤ 0.4% FPR)** | `0.90` | `≥ 0.5` | **`0.8779`** | **`98.81%`** | **`78.99%`** | **`0.9402`** | **`0.34%`** | **`2.08%`** | `3.32s` | **`0.72s`** |

- **Overall `v1.1` Sponsor Frame PR-AUC**: **`0.9351`** (`+2.30%` over `v1`; on expanded **1,783-video / 523 unseen-creator** val set: `F1 = 0.8901` @ `th=0.85`, `0.8752` @ `th=0.88` with `1.46%` FPR, `0.8606` @ `th=0.90` with `0.80%` FPR).

#### Previous Release: `SponsorSkipperNet v1` (`34.58 MiB` Total Weights)

| Operating Point | Threshold | IoU | F1 | Precision | Recall | Mean IoU | Ad-Free FPR | Hard-Neg FPR | Start MAE (Med) | End MAE (Med / ≤2s) | TP / FP / FN |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Default (Recommended)** | `0.85` | `≥ 0.5` | **0.8685** | **96.03%** | **79.26%** | **0.9249** | **1.53%** | **2.08%** | `4.23s` (`1.82s`) | **0.98s** (`0.38s` / `91.7%`) | `581 / 24 / 152` |
| **Default (relaxed IoU)** | `0.85` | `≥ 0.3` | **0.8849** | **97.85%** | **80.76%** | `0.9151` | `1.53%` | `2.08%` | — | — | `592 / 13 / 141` |
| **High Recall / Peak F1** | `0.80` | `≥ 0.5` | **0.8742** | `94.89%` | **81.04%** | `0.9239` | `2.54%` | `2.08%` | `4.19s` (`1.67s`) | `0.98s` (`0.38s` / `91.6%`) | `594 / 32 / 139` |
| **Safe ≈ 1% FPR** | `0.88` | `≥ 0.5` | `0.8621` | `96.93%` | `77.63%` | `0.9242` | `1.02%` | `2.08%` | `4.37s` (`1.82s`) | `0.97s` (`0.38s` / `91.7%`) | `569 / 18 / 164` |
| **Strict (≤ 0.6% FPR)** | `0.90` | `≥ 0.5` | `0.8545` | **97.38%** | `76.13%` | `0.9266` | **0.51%** | `2.08%` | `4.22s` (`1.86s`) | **0.90s** (`0.38s` / `92.3%`) | `558 / 15 / 175` |

- **Overall `v1` Sponsor Frame PR-AUC**: **0.9121** (`intro` AP `0.6288`, F1 `0.7224`).

#### High-Accuracy Reference: `SponsorSkipperNet v1-Full` (70-Layer Backbone)

| Operating Point | Threshold | IoU | F1 | Precision | Recall | Mean IoU | Ad-Free FPR | Hard-Neg FPR | Start MAE (Med) | End MAE (Med / ≤2s) | TP / FP / FN |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Default / Safe ≤ 1% FPR** | `0.88` | `≥ 0.5` | **0.9095** | **97.80%** | **84.99%** | **0.9366** | **0.85%** | **2.08%** | `3.27s` (`1.20s`) | `0.89s` (`0.35s` / `92.9%`) | `623 / 14 / 110` |
| **Default (relaxed IoU)** | `0.88` | `≥ 0.3` | **0.9153** | **98.43%** | **85.54%** | `0.9335` | `0.85%` | `2.08%` | — | — | `627 / 10 / 106` |
| **High Recall / Safe ≤ 2% FPR** | `0.84` | `≥ 0.5` | `0.9082` | `96.62%` | `85.68%` | `0.9364` | `1.86%` | `2.08%` | `3.23s` | `0.89s` | — |

- **Overall `v1-full` Sponsor Frame PR-AUC**: **0.9455** (`59.71%` of matched starts within ±2s; `92.94%` of matched ends within ±2s).

### All 5 Categories (Unseen-Creator Validation)

| Category | `v1.1` Frame PR-AUC | `v1.1` F1 @ IoU ≥ 0.5 | `v1` PR-AUC / F1 | `v1-full` PR-AUC / F1 | Default Action |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`sponsor`** | **`0.9351`** | **`0.8994`** (`@0.85`) | `0.9121` / `0.8685` | `0.9455` / `0.9095` | Auto Skip |
| `intro` | `0.615` | **`0.728`** | `0.6288` / `0.7224` | `0.6358` / `0.7291` | Manual Prompt |
| `interaction` | **`0.203`** | **`0.296`** | `0.1073` / `0.1910` | `0.1837` / `0.2941` | Manual Prompt |
| `selfpromo` | **`0.206`** | **`0.227`** | `0.0501` / `0.0748` | `0.0925` / `0.0978` | Manual Prompt |
| `outro` | **`0.119`** | **`0.108`** | `0.0968` / — | `0.1384` / `0.0397` | Manual Prompt |

> [!NOTE]
> `sponsor` and `intro` carry the strongest audio-only signal. Secondary classes (`selfpromo`, `interaction`, `outro`) default to **Manual Prompt** to avoid unwanted auto-skips.

### Compression & Real-Audio Quantization Parity

Verified end-to-end on **20 real unseen-creator audio files** (14 positive including short `< 20s` segments + 6 negative including hard negatives) at `th = 0.85`:

| Variant | Encoder Size | Head Size | Total Weights | Real-Audio Feat Cos | Real-Audio F1@0.5 (vs BF16 Ref) | 1,249-Video Val PR-AUC / F1 | Ad-Free FPR | Status |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 Reference (70L)** | `885.98 MB` | `47.1 MB` | `933.1 MB` | `1.000` | Reference | `0.9455` / `0.9095` | `0.85%` | Reference |
| **`v1-full` Q4 (`b32`) + FP16 Head (70L)** | `142.61 MB` | `23.6 MB` | `166.2 MB` | `0.967` | Exact E2E parity | `0.9455` / `0.9095` | `0.85%` | Reference |
| **`v1` Q4 (`b32`) + FP16 Head (14L)** | `28.59 MB` | `14.56 MB` | `43.15 MB` | `0.9490` | `0.8000` vs `0.8000` (`0.0%` FPR) | `0.9121` / `0.8685` | `1.53%` | Verified |
| **`v1` Q4 (`b32`) + Q4 Head (14L)** | `28.59 MB` | `5.96 MB` | `34.55 MB` | `0.9490` | `0.8000` vs `0.8000` (`0.0%` FPR) | `0.9121` / `0.8685` | `1.53%` | Verified |
| **`v1` Q4 (`b64`) + Q4 Head (14L)** | `24.64 MiB` | `5.69 MiB` | `30.36 MiB` | `0.9264` (`MAE 0.0238`) | `0.8000` vs `0.8000` (`mIoU 0.9096`, `0.0%` FPR) | `0.9121` / `0.8685` (`0.8742` peak) | `1.53%` (`0.51%` @0.90) | Superseded (`v1.0–1.1.0`) |
| `v1` Mix Q4(`b64`)+TP-Q8(`b128`) + Q4 Head (14L) | `28.85 MiB` | `5.69 MiB` | `34.58 MiB` | `0.9951` (`MAE 0.0036`) | `0.8000` vs `0.8000` (`mIoU 0.9066`, `End MAE 1.68s`, `0.0%` FPR) | `0.9121` / `0.8685` (`0.8742` peak) | `1.53%` (`0.51%` @0.90) | Superseded (`v1.2.0`) |
| **Shipped `v1.1` QAD Mix Q4(`b64`)+TP-Q8(`b128`) + QAT Q4 Head (14L)** | **`28.85 MiB`** | **`5.69 MiB`** | **`34.59 MiB`** | **`0.9935`** (`MAE 0.0037`) | **`0.9333` vs `0.9333` (`P=100% / R=87.5%`, `End MAE 1.53s`, `0.0%` FPR)** | **`0.9351` / `0.8994` (`0.9022` @0.80)** | **`2.20%` (`0.34%` @0.90)** | **Shipped Default (`v1.3.0+`)** |

---

## 7. Limitations & Risks

- **Soft-Segue Start Variance**: Creators often bridge naturally from content into a sponsor read ("speaking of which..."). End boundaries are sharp (`0.98s` MAE), while start boundaries have higher natural annotation ambiguity (`4.23s` MAE, `1.82s` median). The player UI always provides a one-click **Undo** action.
- **Language Distribution**: Although the SenseVoice backbone is multilingual (Mandarin, Cantonese, English, Japanese, Korean), the localization head was primarily trained on Chinese-dominant and bilingual creator speech; other languages benefit from fine-tuning via `docs/training.md`.
- **Full-Video Sponsored Reviews**: Dedicated product-review videos whose entire duration sounds promotional are protected by the **≥75% Full-Video Guardrail**, which demotes full-length spans to a manual prompt instead of skipping to EOF.
- **DRM / Opaque Streams**: When a site blocks range prefetching, the extension falls back to live Web Audio capture and analyzes audio as it plays.

---

## 8. Compute Footprint

- **Training**: Single consumer RTX-class GPU (BF16 mixed precision); 24-epoch `SponsorSkipperNet v1` head training completes in under 1 hour on pre-extracted 4 Hz features.
- **Inference**: Runs locally on WebGPU (~30–100× realtime) or CPU WASM / ONNX Runtime (~10–30× realtime) with zero cloud server footprint.

---

## 9. Citation

```bibtex
@software{sponsorskippernet_v1,
  title   = {SponsorSkipperNet: Local Pure-Audio Neural Sponsor Localization},
  author  = {SponsorSkipperNet Contributors},
  year    = {2026},
  version = {1.0},
  license = {MIT}
}
```
