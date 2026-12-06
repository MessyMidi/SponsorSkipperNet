import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const weightsDir = path.join(repoRoot, "weights");
const extModelsDir = path.join(repoRoot, "extension", "public", "models");

const REQUIRED_FILES = [
  "sensevoice_encoder.onnx",
  "sponsor_head.onnx",
  "sensevoice_cmvn.json",
  "sponsor_head_meta.json",
];

const OPTIONAL_ALLOW_MISSING = process.argv.includes("--allow-missing");
const MAX_WEIGHTS_BYTES = 52 * 1024 * 1024; // Leave >= 8 MB headroom for ORT WASM + JS inside 60 MB total

function formatMb(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function main() {
  fs.mkdirSync(extModelsDir, { recursive: true });

  let totalBytes = 0;
  const missing = [];

  for (const filename of REQUIRED_FILES) {
    const src = path.join(weightsDir, filename);
    const dst = path.join(extModelsDir, filename);

    if (!fs.existsSync(src)) {
      missing.push(filename);
      continue;
    }

    fs.copyFileSync(src, dst);
    const stat = fs.statSync(dst);
    totalBytes += stat.size;
    console.log(`[sync-weights] Copied ${filename} (${formatMb(stat.size)}) -> extension/public/models/`);
  }

  if (missing.length > 0) {
    const msg = `[sync-weights] Missing model file(s) in weights/: ${missing.join(", ")}`;
    if (OPTIONAL_ALLOW_MISSING) {
      console.warn(msg);
      return;
    }
    console.error(msg);
    console.error("Place compressed ONNX weights in weights/ or download them from GitHub Releases.");
    process.exit(1);
  }

  console.log(`[sync-weights] Total synced model bundle size: ${formatMb(totalBytes)}`);
  if (totalBytes > MAX_WEIGHTS_BYTES) {
    console.warn(
      `[sync-weights] WARNING: Model bundle (${formatMb(totalBytes)}) exceeds recommended 52 MB budget for a < 60 MB extension archive.`
    );
  }
}

main();
