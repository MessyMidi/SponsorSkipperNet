import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";
import { buildManifestForTarget } from "./manifest-builder.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const rootDir = path.resolve(__dirname, "..");
export const publicDir = path.join(rootDir, "public");
const ortDistDir = path.join(rootDir, "node_modules/onnxruntime-web/dist");

const MAX_PROD_BUNDLE_BYTES = 68 * 1024 * 1024;
export const VALID_TARGETS = ["chrome", "firefox"];

export function getDistDirForTarget(target) {
  if (target === "chrome") return path.join(rootDir, "dist");
  if (target === "firefox") return path.join(rootDir, "dist-firefox");
  throw new Error(`Unsupported build target: ${target}`);
}

export function readBaseManifest() {
  return JSON.parse(fs.readFileSync(path.join(publicDir, "manifest.json"), "utf8"));
}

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

function copyDirRecursive(src, dest, skipNames = new Set()) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (
      entry.name === "README.md" ||
      entry.name === ".gitkeep" ||
      skipNames.has(entry.name)
    ) {
      continue;
    }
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

export function computeDirSize(dir) {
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

function copyOrtRuntimeAssets(distDir) {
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

function copyStaticAssets(target, distDir) {
  fs.mkdirSync(distDir, { recursive: true });
  const skipRootFiles = new Set(["manifest.json"]);
  if (target === "firefox") {
    skipRootFiles.add("offscreen.html");
    fs.rmSync(path.join(distDir, "offscreen.html"), { force: true });
    fs.rmSync(path.join(distDir, "offscreen.js"), { force: true });
  }
  copyDirRecursive(publicDir, distDir, skipRootFiles);

  const baseManifest = readBaseManifest();
  const targetManifest = buildManifestForTarget(baseManifest, target);
  fs.writeFileSync(
    path.join(distDir, "manifest.json"),
    `${JSON.stringify(targetManifest, null, 2)}\n`,
    "utf8"
  );

  copyOrtRuntimeAssets(distDir);
}

function createEsbuildConfigs(target, distDir, devMode) {
  const manifestJson = readBaseManifest();
  const extensionVersion =
    typeof manifestJson.version === "string" && manifestJson.version.trim()
      ? manifestJson.version.trim()
      : "0.0.0";
  const sharedDefine = {
    __SSN_EXTENSION_VERSION__: JSON.stringify(extensionVersion),
    __SSN_BROWSER_TARGET__: JSON.stringify(target),
  };
  const esbuildTarget = target === "firefox" ? "firefox128" : "chrome116";
  const backgroundEntry =
    target === "firefox"
      ? path.join(rootDir, "src/background/entry-firefox.ts")
      : path.join(rootDir, "src/background/entry-chrome.ts");

  /** @type {esbuild.BuildOptions[]} */
  const configs = [
    {
      entryPoints: [backgroundEntry],
      outfile: path.join(distDir, "background.js"),
      bundle: true,
      minify: !devMode,
      format: "esm",
      target: esbuildTarget,
      sourcemap: devMode,
      define: sharedDefine,
    },
    {
      entryPoints: [path.join(rootDir, "src/content/index.ts")],
      outfile: path.join(distDir, "content.js"),
      bundle: true,
      minify: !devMode,
      format: "iife",
      target: esbuildTarget,
      sourcemap: devMode,
      define: sharedDefine,
    },
    {
      entryPoints: [path.join(rootDir, "src/injected/media-hook.ts")],
      outfile: path.join(distDir, "injected.js"),
      bundle: true,
      minify: !devMode,
      format: "iife",
      target: esbuildTarget,
      sourcemap: devMode,
      define: sharedDefine,
    },
    {
      entryPoints: [path.join(rootDir, "src/popup/index.ts")],
      outfile: path.join(distDir, "popup.js"),
      bundle: true,
      minify: !devMode,
      format: "iife",
      target: esbuildTarget,
      sourcemap: devMode,
      define: sharedDefine,
    },
  ];

  if (target === "chrome") {
    configs.splice(1, 0, {
      entryPoints: [path.join(rootDir, "src/offscreen/index.ts")],
      outfile: path.join(distDir, "offscreen.js"),
      bundle: true,
      minify: !devMode,
      format: "esm",
      target: esbuildTarget,
      sourcemap: devMode,
      define: sharedDefine,
    }, {
      entryPoints: [path.join(rootDir, "src/offscreen/inference-worker.ts")],
      outfile: path.join(distDir, "inference-worker.js"),
      bundle: true,
      minify: !devMode,
      format: "esm",
      target: esbuildTarget,
      sourcemap: devMode,
      define: sharedDefine,
    });
  }

  return configs;
}

export async function buildTarget(target, { devMode = false, watch = false } = {}) {
  const distDir = getDistDirForTarget(target);
  fs.mkdirSync(distDir, { recursive: true });
  if (!devMode) {
    removeStaleSourceMaps(distDir);
  }
  copyStaticAssets(target, distDir);

  const configs = createEsbuildConfigs(target, distDir, devMode);

  if (watch) {
    const contexts = await Promise.all(configs.map((cfg) => esbuild.context(cfg)));
    await Promise.all(contexts.map((ctx) => ctx.watch()));
    fs.watch(publicDir, { recursive: true }, () => {
      try {
        copyStaticAssets(target, distDir);
        console.log(`[watch:${target}] synced public assets`);
      } catch (err) {
        console.error(`[watch:${target}] failed to sync assets:`, err);
      }
    });
    console.log(`[watch:${target}] listening for changes...`);
    return { target, distDir };
  }

  await Promise.all(configs.map((cfg) => esbuild.build(cfg)));
  const totalBytes = computeDirSize(distDir);
  const totalMb = (totalBytes / (1024 * 1024)).toFixed(2);
  console.log(
    `Built SponsorSkipperNet [${target}] (${devMode ? "dev" : "production, no sourcemaps"}) to ${distDir} (${totalMb} MB)`
  );
  if (!devMode && totalBytes > MAX_PROD_BUNDLE_BYTES) {
    console.warn(
      `[build:${target}] WARNING: output size (${totalMb} MB) exceeds 60 MB production target.`
    );
  }
  return { target, distDir, totalBytes };
}

function parseTargetArg(argv) {
  const flag = argv.find((a) => a.startsWith("--target="));
  if (!flag) return ["chrome"];
  const val = flag.slice("--target=".length).trim().toLowerCase();
  if (val === "all") return [...VALID_TARGETS];
  if (VALID_TARGETS.includes(val)) return [val];
  throw new Error(`Invalid --target value "${val}". Expected chrome, firefox, or all.`);
}

async function main() {
  const watch = process.argv.includes("--watch");
  const devMode = watch || process.argv.includes("--dev");
  const targets = parseTargetArg(process.argv);

  if (watch && targets.length > 1) {
    throw new Error("--watch supports a single target (--target=chrome or --target=firefox).");
  }

  for (const target of targets) {
    await buildTarget(target, { devMode, watch });
  }
}

const isEntryPoint =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isEntryPoint) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
