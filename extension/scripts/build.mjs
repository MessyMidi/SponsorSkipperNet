import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const publicDir = path.join(rootDir, "public");
const distDir = path.join(rootDir, "dist");
const ortDistDir = path.join(rootDir, "node_modules/onnxruntime-web/dist");

const watch = process.argv.includes("--watch");
const devMode = watch || process.argv.includes("--dev");
const MAX_PROD_BUNDLE_BYTES = 85 * 1024 * 1024;

function copyFileIfChanged(src, dest) {
  const srcStat = fs.statSync(src);
  if (fs.existsSync(dest)) {
    const destStat = fs.statSync(dest);
    if (destStat.size === srcStat.size && destStat.mtimeMs >= srcStat.mtimeMs) {
      return;
    }
  }
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.copyFileSync(src, dest);
}

function copyDirRecursive(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (entry.name === "README.md" || entry.name === ".gitkeep") continue;
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);
    if (entry.isDirectory()) {
      copyDirRecursive(srcPath, destPath);
    } else {
      copyFileIfChanged(srcPath, destPath);
    }
  }
}

function removeStaleSourceMaps(dir) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      removeStaleSourceMaps(fullPath);
    } else if (entry.name.endsWith(".map")) {
      fs.rmSync(fullPath, { force: true });
    }
  }
}

function computeDirSize(dir) {
  if (!fs.existsSync(dir)) return 0;
  let total = 0;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      total += computeDirSize(fullPath);
    } else {
      total += fs.statSync(fullPath).size;
    }
  }
  return total;
}

function copyOrtRuntimeAssets() {
  const targetOrtDir = path.join(distDir, "ort");
  fs.mkdirSync(targetOrtDir, { recursive: true });
  // onnxruntime-web ("onnxruntime-web/webgpu") uses the asyncify WASM runtime
  const requiredFiles = [
    "ort-wasm-simd-threaded.asyncify.mjs",
    "ort-wasm-simd-threaded.asyncify.wasm",
  ];
  const allowedSet = new Set(requiredFiles);
  for (const existing of fs.readdirSync(targetOrtDir)) {
    if (!allowedSet.has(existing)) {
      fs.rmSync(path.join(targetOrtDir, existing), { force: true });
    }
  }
  for (const file of requiredFiles) {
    const src = path.join(ortDistDir, file);
    if (fs.existsSync(src)) {
      copyFileIfChanged(src, path.join(targetOrtDir, file));
    } else {
      throw new Error(`[build] missing required ORT asset: ${src}`);
    }
  }
}

function copyStaticAssets() {
  fs.mkdirSync(distDir, { recursive: true });
  copyDirRecursive(publicDir, distDir);
  copyOrtRuntimeAssets();
}

const manifestJson = JSON.parse(
  fs.readFileSync(path.join(publicDir, "manifest.json"), "utf8")
);
const extensionVersion =
  typeof manifestJson.version === "string" && manifestJson.version.trim()
    ? manifestJson.version.trim()
    : "0.0.0";
const sharedDefine = {
  __SSN_EXTENSION_VERSION__: JSON.stringify(extensionVersion),
};

/** @type {esbuild.BuildOptions[]} */
const buildTargets = [
  {
    entryPoints: [path.join(rootDir, "src/background/index.ts")],
    outfile: path.join(distDir, "background.js"),
    bundle: true,
    minify: !devMode,
    format: "esm",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
  {
    entryPoints: [path.join(rootDir, "src/offscreen/index.ts")],
    outfile: path.join(distDir, "offscreen.js"),
    bundle: true,
    minify: !devMode,
    format: "esm",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
  {
    entryPoints: [path.join(rootDir, "src/content/index.ts")],
    outfile: path.join(distDir, "content.js"),
    bundle: true,
    minify: !devMode,
    format: "iife",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
  {
    entryPoints: [path.join(rootDir, "src/injected/media-hook.ts")],
    outfile: path.join(distDir, "injected.js"),
    bundle: true,
    minify: !devMode,
    format: "iife",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
  {
    entryPoints: [path.join(rootDir, "src/popup/index.ts")],
    outfile: path.join(distDir, "popup.js"),
    bundle: true,
    minify: !devMode,
    format: "iife",
    target: "chrome116",
    sourcemap: devMode,
    define: sharedDefine,
  },
];

async function main() {
  fs.mkdirSync(distDir, { recursive: true });
  if (!devMode) {
    removeStaleSourceMaps(distDir);
  }
  copyStaticAssets();

  if (watch) {
    const contexts = await Promise.all(buildTargets.map((cfg) => esbuild.context(cfg)));
    await Promise.all(contexts.map((ctx) => ctx.watch()));
    fs.watch(publicDir, { recursive: true }, () => {
      try {
        copyStaticAssets();
        console.log("[watch] synced public assets");
      } catch (err) {
        console.error("[watch] failed to sync assets:", err);
      }
    });
    console.log("[watch] listening for changes...");
  } else {
    await Promise.all(buildTargets.map((cfg) => esbuild.build(cfg)));
    const totalBytes = computeDirSize(distDir);
    const totalMb = (totalBytes / (1024 * 1024)).toFixed(2);
    console.log(
      `Built SponsorSkipperNet extension (${devMode ? "dev" : "production, no sourcemaps"}) to ${distDir} (${totalMb} MB)`
    );
    if (!devMode && totalBytes > MAX_PROD_BUNDLE_BYTES) {
      console.warn(
        `[build] WARNING: dist/ size (${totalMb} MB) exceeds 60 MB production target.`
      );
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
