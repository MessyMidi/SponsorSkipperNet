# Pretrained Model Weights (`v1.1`)

This directory stores the pretrained **`v1.1`** ONNX model bundle synced into the browser extension and used by the standalone CLI.

| File | Description | Size |
| --- | --- | :---: |
| `sensevoice_encoder.onnx` | Distilled 14-layer `v1.1` QAD audio encoder (16.8k distillation steps over 25k videos + mixed Q4/Q8 QAT: `Q4 b64` + top-3 `tp_encoders` `Q8 b128` `MatMulNBits`, `cos=0.9989` synthetic / `0.9935` real-audio vs BF16) | `28.85 MiB` |
| `sponsor_head.onnx` | `SponsorSkipperNet v1.1` 4.0 Hz localization head (Stage-1 + Q4-QAT hybrid soup, `Q4 MatMulNBits`, `b32 sym`) | `5.69 MiB` |
| `sensevoice_cmvn.json` | Kaldi 80-mel Fbank + LFR(`7, 6`) + CMVN parameters | `30.5 KiB` |
| `sponsor_head_meta.json` | Model metadata (`v1.1`), calibrated temperature (`T=2.5`), default threshold (`0.85`), and dual-split benchmark metrics | `~10 KiB` |

## Syncing into the Extension

```bash
node scripts/sync-weights.mjs
cd extension && pnpm build
```

See [MODEL_CARD.md](../MODEL_CARD.md) for the ONNX tensor contract and evaluation benchmarks.
