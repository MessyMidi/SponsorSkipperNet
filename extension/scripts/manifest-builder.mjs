export const FIREFOX_GECKO_ID = "sponsorskippernet@std-microblock.github.io";
export const FIREFOX_MIN_VERSION = "128.0";

/**
 * Transform the base Chromium MV3 manifest into a target-specific manifest.
 *
 * Chrome uses an MV3 service worker + Offscreen Document (`offscreen` permission).
 * Firefox MV3 uses a DOM-capable background Event Page (`background.scripts` +
 * `type: "module"`), does not implement `offscreen`, and requires explicit
 * `browser_specific_settings.gecko` metadata (including `id` for `storage.sync`).
 */
export function buildManifestForTarget(baseManifest, target = "chrome") {
  const manifest = structuredClone(baseManifest);

  if (target === "chrome") {
    return manifest;
  }

  if (target !== "firefox") {
    throw new Error(`Unsupported build target: ${target}`);
  }

  if (Array.isArray(manifest.permissions)) {
    manifest.permissions = manifest.permissions.filter((perm) => perm !== "offscreen");
  }

  // Firefox MV3 places optional host origins in `optional_permissions` (not `optional_host_permissions`).
  if (Array.isArray(manifest.optional_host_permissions)) {
    const existingOpt = Array.isArray(manifest.optional_permissions)
      ? manifest.optional_permissions
      : [];
    const mergedOpt = Array.from(new Set([...existingOpt, ...manifest.optional_host_permissions]));
    manifest.optional_permissions = mergedOpt;
    delete manifest.optional_host_permissions;
  }

  manifest.background = {
    scripts: ["background.js"],
    type: "module",
  };

  manifest.browser_specific_settings = {
    ...(manifest.browser_specific_settings ?? {}),
    gecko: {
      id: FIREFOX_GECKO_ID,
      strict_min_version: FIREFOX_MIN_VERSION,
      data_collection_permissions: {
        required: ["none"],
      },
    },
  };

  return manifest;
}
