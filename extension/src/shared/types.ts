export type SegmentCategory =
  | "sponsor"
  | "selfpromo"
  | "interaction"
  | "intro"
  | "outro";

export type SkipAction = "auto" | "manual" | "overlay" | "disabled";

export interface CategoryMeta {
  id: SegmentCategory;
  name: string;
  shortName: string;
  description: string;
  color: string;
  previewColor: string;
  opacity: number;
  defaultAction: SkipAction;
}

export interface TimeRange {
  start: number;
  end: number;
}

export interface SponsorSegment {
  id: string;
  category: SegmentCategory;
  start: number;
  end: number;
  confidence: number;
  reason: string;
  source: "local-onnx";
}

export type AudioAcquisitionMode =
  | "prefetch"
  | "mse"
  | "direct"
  | "live"
  | "cache"
  | "idle";

export interface MediaIdentity {
  /** Deterministic generic media key derived from normalized page/media fingerprint. */
  mediaKey: string;
  pageUrl: string;
  sourceUrl?: string;
  hostname: string;
  title: string;
  duration: number;
}

export type InferenceBackendPreference = "auto" | "webgpu" | "wasm";
export type ActiveInferenceBackend = "webgpu" | "wasm" | "unknown";

export type NoticeVisibilityMode =
  | "full"
  | "mini-auto"
  | "mini-all"
  | "faded-auto"
  | "faded-all";

export interface LocalUsageStats {
  totalVideosScanned: number;
  totalAudioSecScanned: number;
  totalElapsedMs: number;
  totalSegmentsFound: number;
  totalTimeSavedSec: number;
}

export interface CustomHeadInfo {
  isCustom: boolean;
  name: string;
  sizeBytes: number;
  updatedAt: number;
}

export interface ExtensionSettings {
  enabled: boolean;
  /** Persisted non-default hostnames explicitly enabled by the user. */
  enabledSites: string[];
  inferenceBackend: InferenceBackendPreference;
  autoAnalyzeOnOpen: boolean;
  speculativePrefetch: boolean;
  pauseOnBattery: boolean;
  sponsorThreshold: number; // Default 0.85 (V2.2-Lite balanced-safe; 0.88-0.90 ultra-safe)
  otherThreshold: number; // Default 0.65 for selfpromo/interaction/intro/outro
  skipOnSeekToSegment: boolean;
  showSkipNotice: boolean;
  advanceSkipNotice: boolean;
  skipNoticeDurationBeforeSec: number;
  skipNoticeDurationSec: number;
  noticeVisibilityMode: NoticeVisibilityMode;
  cacheTtlHours: number;
  categories: Record<SegmentCategory, SkipAction>;
}

export type AnalysisPhase =
  | "idle"
  | "detecting_media"
  | "loading_model"
  | "fetching_audio"
  | "scanning_local"
  | "listening_live"
  | "ready"
  | "paused_on_battery"
  | "disabled"
  | "error";

export interface AnalysisStatus {
  mediaKey: string;
  hostname: string;
  title: string;
  duration?: number;
  phase: AnalysisPhase;
  acquisitionMode?: AudioAcquisitionMode;
  message: string;
  progress?: number; // 0..100
  activeBackend?: ActiveInferenceBackend;
  segments: SponsorSegment[];
  scannedRanges: TimeRange[];
  fromCache?: boolean;
  videoElapsedMs?: number;
  updatedAt: number;
  error?: string;
}

export interface CachedMediaResult {
  mediaKey: string;
  hostname: string;
  title: string;
  headVersion: string;
  segments: SponsorSegment[];
  scannedRanges: TimeRange[];
  duration?: number;
  videoElapsedMs?: number;
  createdAt: number;
}
