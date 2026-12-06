# Pretrained Model Weights (`v1`)

This directory stores the pretrained **`v1`** ONNX model bundle synced into the browser extension and used by the standalone CLI.

| File | Description | Size |
| --- | --- | :---: |
| `sensevoice_encoder.onnx` | Distilled 14-layer audio encoder (mixed `Q4 b64` + top-3 `tp_encoders` `Q8 b128` `MatMulNBits`, `cos=0.9951` vs FP32) | `28.85 MiB` |
| `sponsor_head.onnx` | `SponsorSkipperNet v1` 4.0 Hz localization head (`Q4 MatMulNBits`, `b32 sym`) | `5.69 MiB` |
| `sensevoice_cmvn.json` | Kaldi 80-mel Fbank + LFR(`7, 6`) + CMVN parameters | `30.5 KiB` |
| `sponsor_head_meta.json` | Model metadata (`v1`), calibrated temperature (`T=2.2`), default threshold (`0.85`), and benchmark metrics | `~10 KiB` |

## Syncing into the Extension

```bash
node scripts/sync-weights.mjs
cd extension && pnpm build
```

See [MODEL_CARD.md](../MODEL_CARD.md) for the ONNX tensor contract and evaluation benchmarks.
