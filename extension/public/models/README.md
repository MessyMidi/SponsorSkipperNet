# Extension Model Bundle (`extension/public/models/`)

This directory holds the local ONNX models bundled into `extension/dist/models/` during `pnpm build`:

- `sensevoice_encoder.onnx` (drop compressed `< 28 MB` ONNX encoder here, or run `node scripts/sync-weights.mjs` from the repository root)
- `sponsor_head.onnx` (drop compressed `< 12 MB` SponsorSkipperNet V2 ONNX head here, or run `node scripts/sync-weights.mjs`)
- `sensevoice_cmvn.json` (included)
- `sponsor_head_meta.json` (included)

The `.onnx` binaries are intentionally staged via `weights/` + `scripts/sync-weights.mjs` (or GitHub Release downloads) so the production extension archive stays under `< 60 MB`.
