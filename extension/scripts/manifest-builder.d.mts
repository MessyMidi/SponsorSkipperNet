export const FIREFOX_GECKO_ID: string;
export const FIREFOX_MIN_VERSION: string;

export interface ManifestLike {
  manifest_version: number;
  version?: string;
  permissions?: string[];
  host_permissions?: string[];
  optional_permissions?: string[];
  optional_host_permissions?: string[];
  background?: {
    service_worker?: string;
    scripts?: string[];
    type?: string;
  };
  content_scripts?: unknown[];
  browser_specific_settings?: {
    gecko?: {
      id: string;
      strict_min_version?: string;
      data_collection_permissions?: {
        required: string[];
      };
    };
  };
  [key: string]: unknown;
}

export function buildManifestForTarget(
  baseManifest: ManifestLike,
  target?: string
): ManifestLike;
