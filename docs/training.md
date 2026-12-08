# Training & Exporting Custom Models

SponsorSkipperNet includes a dataset-agnostic PyTorch training pipeline (`training/`) that reads standard JSONL manifests, trains `SponsorSkipperNet` with creator-disjoint splits, averages top checkpoints (Model Soup), and exports ONNX weights compatible with both the browser extension and CLI.

## 1. Prepare a JSONL Manifest

Create a `dataset.jsonl` file with one JSON object per line:

```json
{
  "video_id": "clip_001",
  "creator_id": "creator_42",
  "duration": 612.4,
  "audio_path": "audio/clip_001.opus",
  "segments": [
    {"category": "sponsor", "start": 124.5, "end": 188.0}
  ]
}
```

Supported categories: `sponsor`, `selfpromo`, `interaction`, `intro`, `outro`.

- `creator_id` is used for deterministic **creator-disjoint GroupSplit** so training and validation never share speakers or channels.
- Ad-free negative samples use `"segments": []` (optionally `"stratum": "neg_hard"` for hard negatives).
- Malformed or full-video spam labels (`>= 85%` of total duration) are automatically filtered.

## 2. Install Training Dependencies

```bash
cd training
pip install -e ".[extract,dev]"
```

Verify the local setup with CPU smoke tests:

```bash
PYTHONPATH=. pytest -v tests
```

## 3. Extract 4.0 Hz Audio Features

```bash
python -m src.extract_features \
  --manifest data/dataset.jsonl \
  --out-dir data/features_4hz
```

This extracts aligned 4.0 Hz encoder embeddings (`512-d`) and 8-dimensional local acoustic cues into compressed `.npz` files.

## 4. Train `SponsorSkipperNet`

```bash
python -m src.train \
  --manifest data/dataset.jsonl \
  --features-dir data/features_4hz \
  --out-dir checkpoints \
  --epochs 24 \
  --d-model 256 \
  --num-layers 4
```

Key training recipes built into `src/train.py`:

- Creator-balanced length-bucketed sampling (caps per-creator weight to prevent prolific channels from dominating gradients).
- Ad-splice CutMix, Q4 quantization-scale Gaussian feature noise, channel gain jitter, SpecAugment time masking, and streaming prefix crops.
- Multi-task objective: Quality Focal Loss + OHEM + pre-ad lead-in negative guard + Soft 1D Dice + Gaussian boundary focal loss + ActionFormer DIoU/Smooth-L1 offsets + video-level presence gate.

## 5. Model Soup & ONNX Export

Average the top validation checkpoints for free boundary stability and calibration:

```bash
python -m src.soup \
  --out checkpoints/sponsorskippernet_soup.pt \
  --ckpts checkpoints/ep09.pt checkpoints/ep10.pt checkpoints/ep14.pt checkpoints/ep18.pt
```

Export the temperature-calibrated ONNX head (with optional 4-bit `MatMulNBits` quantization) and copy to `weights/`:

```bash
python -m src.export_onnx \
  --ckpt checkpoints/sponsorskippernet_soup.pt \
  --out-dir exports \
  --frame-temp 1.8 \
  --recommended-threshold 0.85 \
  --model-version v1.2 \
  --copy-to-weights
```

## 6. Sync Weights & Rebuild Extension

```bash
cd ..
node scripts/sync-weights.mjs
cd extension
pnpm test && pnpm build
```

You can also load any exported `sponsor_head.onnx` directly from the extension's **Settings -> Detection Head -> Import Model (.onnx)** panel.
