import { DEFAULT_SETTINGS } from "./categories";
import { sanitizeUiLanguage } from "./i18n";
import { sanitizeEnabledSites } from "./site-access";
import type {
  CachedMediaResult,
  CustomHeadInfo,
  ExtensionSettings,
  LocalUsageStats,
} from "./types";

export const SETTINGS_KEY = "sponsorSkipperNetSettings";
const CACHE_KEY = "sponsorSkipperNetCache";
const USAGE_STATS_KEY = "sponsorSkipperNetUsageStats";
const MAX_CACHE_ENTRIES = 500;

const MODEL_DB_NAME = "sponsorSkipperNetModels";
const MODEL_STORE_NAME = "blobs";
const CUSTOM_HEAD_KEY = "custom_sponsor_head";

export function createEmptyLocalStats(): LocalUsageStats {
  return {
    totalVideosScanned: 0,
    totalAudioSecScanned: 0,
    totalElapsedMs: 0,
    totalSegmentsFound: 0,
    totalTimeSavedSec: 0,
  };
}

export async function loadSettings(): Promise<ExtensionSettings> {
  const result = await chrome.storage.sync.get(SETTINGS_KEY);
  const stored = (result[SETTINGS_KEY] ?? {}) as Partial<ExtensionSettings>;
  return {
    ...DEFAULT_SETTINGS,
    ...stored,
    uiLanguage: sanitizeUiLanguage(stored.uiLanguage ?? DEFAULT_SETTINGS.uiLanguage),
    enabledSites: sanitizeEnabledSites(stored.enabledSites ?? DEFAULT_SETTINGS.enabledSites),
    categories: {
      ...DEFAULT_SETTINGS.categories,
      ...(stored.categories ?? {}),
    },
  };
}

export async function saveSettings(
  patch: Partial<ExtensionSettings>
): Promise<ExtensionSettings> {
  const current = await loadSettings();
  const merged: ExtensionSettings = {
    ...current,
    ...patch,
    uiLanguage: sanitizeUiLanguage(patch.uiLanguage ?? current.uiLanguage),
    enabledSites: sanitizeEnabledSites(patch.enabledSites ?? current.enabledSites),
    categories: {
      ...current.categories,
      ...(patch.categories ?? {}),
    },
  };
  await chrome.storage.sync.set({ [SETTINGS_KEY]: merged });
  return merged;
}

type CacheMap = Record<string, CachedMediaResult>;

export async function getCachedResult(
  mediaKey: string,
  ttlHours: number
): Promise<CachedMediaResult | null> {
  if (ttlHours <= 0) return null;
  const result = await chrome.storage.local.get(CACHE_KEY);
  const map = (result[CACHE_KEY] ?? {}) as CacheMap;
  const entry = map[mediaKey];
  if (!entry) return null;

  const ageMs = Date.now() - entry.createdAt;
  if (ageMs > ttlHours * 3600 * 1000) {
    delete map[mediaKey];
    await chrome.storage.local.set({ [CACHE_KEY]: map });
    return null;
  }

  return entry;
}

export async function setCachedResult(entry: CachedMediaResult): Promise<void> {
  const result = await chrome.storage.local.get(CACHE_KEY);
  const map = (result[CACHE_KEY] ?? {}) as CacheMap;
  map[entry.mediaKey] = entry;

  const keys = Object.keys(map);
  if (keys.length > MAX_CACHE_ENTRIES) {
    keys
      .sort((a, b) => map[a].createdAt - map[b].createdAt)
      .slice(0, keys.length - MAX_CACHE_ENTRIES)
      .forEach((k) => delete map[k]);
  }

  await chrome.storage.local.set({ [CACHE_KEY]: map });
}

export async function removeCachedResult(mediaKey: string): Promise<void> {
  const result = await chrome.storage.local.get(CACHE_KEY);
  const map = (result[CACHE_KEY] ?? {}) as CacheMap;
  if (mediaKey in map) {
    delete map[mediaKey];
    await chrome.storage.local.set({ [CACHE_KEY]: map });
  }
}

export async function clearSegmentCache(): Promise<void> {
  await chrome.storage.local.remove(CACHE_KEY);
}

export async function loadUsageStats(): Promise<LocalUsageStats> {
  const result = await chrome.storage.local.get(USAGE_STATS_KEY);
  const stored = (result[USAGE_STATS_KEY] ?? {}) as Partial<LocalUsageStats>;
  return {
    ...createEmptyLocalStats(),
    ...stored,
  };
}

export async function saveUsageStats(stats: LocalUsageStats): Promise<void> {
  await chrome.storage.local.set({ [USAGE_STATS_KEY]: stats });
}

export async function resetUsageStats(): Promise<LocalUsageStats> {
  const empty = createEmptyLocalStats();
  await chrome.storage.local.set({ [USAGE_STATS_KEY]: empty });
  return empty;
}

// --- IndexedDB Storage for Hot-Swappable Custom sponsor_head.onnx ---

interface StoredCustomHeadRecord {
  bytes: ArrayBuffer;
  info: CustomHeadInfo;
}

function openModelDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(MODEL_DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(MODEL_STORE_NAME)) {
        db.createObjectStore(MODEL_STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Failed to open IndexedDB"));
  });
}

export async function saveCustomSponsorHead(
  name: string,
  bytes: ArrayBuffer
): Promise<CustomHeadInfo> {
  const info: CustomHeadInfo = {
    isCustom: true,
    name,
    sizeBytes: bytes.byteLength,
    updatedAt: Date.now(),
  };
  const db = await openModelDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(MODEL_STORE_NAME, "readwrite");
      tx.objectStore(MODEL_STORE_NAME).put(
        { bytes, info } satisfies StoredCustomHeadRecord,
        CUSTOM_HEAD_KEY
      );
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB write failed"));
    });
  } finally {
    db.close();
  }
  return info;
}

export async function loadCustomSponsorHead(): Promise<StoredCustomHeadRecord | null> {
  const db = await openModelDb();
  try {
    return await new Promise<StoredCustomHeadRecord | null>((resolve, reject) => {
      const tx = db.transaction(MODEL_STORE_NAME, "readonly");
      const req = tx.objectStore(MODEL_STORE_NAME).get(CUSTOM_HEAD_KEY);
      req.onsuccess = () => resolve((req.result as StoredCustomHeadRecord | undefined) ?? null);
      req.onerror = () => reject(req.error ?? new Error("IndexedDB read failed"));
    });
  } finally {
    db.close();
  }
}

export async function clearCustomSponsorHead(): Promise<void> {
  const db = await openModelDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(MODEL_STORE_NAME, "readwrite");
      tx.objectStore(MODEL_STORE_NAME).delete(CUSTOM_HEAD_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB delete failed"));
    });
  } finally {
    db.close();
  }
}
