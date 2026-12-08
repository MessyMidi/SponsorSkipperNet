# Pretrained Model Weights (`v1.2`)

This directory stores the pretrained **`v1.2`** ONNX model bundle synced into the browser extension and used by the standalone CLI.

| File | Description | Size |
| --- | --- | :---: |
| `sensevoice_encoder.onnx` | Distilled 14-layer `v1.2` Stage-2 bit-exact Mixed-QAT audio encoder (22.8k total distillation steps over 40k videos + mixed Q4/Q8 QAT: `Q4 b64` + top-3 `tp_encoders` `Q8 b128` `MatMulNBits`, `67.3%` non-blank CTC match, `cos=1.0000` real-audio parity) | `28.85 MiB` |
| `sponsor_head.onnx` | `SponsorSkipperNet v1.2` 4.0 Hz localization head (5L SwiGLU RoPE Conformer + 10-ch symmetric/local-contrast cues, Stage-1 + bit-exact Q4-QAT hybrid soup, `Q4 MatMulNBits`, `b32 sym`) | `5.76 MiB` |
| `sensevoice_cmvn.json` | Kaldi 80-mel Fbank + LFR(`7, 6`) + CMVN parameters | `30.5 KiB` |
| `sponsor_head_meta.json` | Model metadata (`v1.2`), calibrated temperature (`T=1.8`), default threshold (`0.85`), and triple-split benchmark metrics | `~22 KiB` |

## Syncing into the Extension

```bash
node scripts/sync-weights.mjs
cd extension && pnpm build
```

See [MODEL_CARD.md](../MODEL_CARD.md) for the ONNX tensor contract and evaluation benchmarks.
