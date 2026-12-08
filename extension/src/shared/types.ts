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
export type ComputeThrottleMode = "full" | "quiet" | "eco" | "custom";
export type UiLanguagePreference = "auto" | "zh_CN" | "en";

export interface InferencePacingHint {
  /** Target realtime multiplier (e.g. 5 = 5x realtime). 0 means unlimited. */
  targetSpeed: number;
  /** Maximum active compute duty cycle in (0, 1]. 1 means unlimited. */
  maxDutyCycle: number;
  /** True when playhead buffer is low (< 120s) so cooldowns stay brief for responsiveness. */
  isCatchUp: boolean;
  /** Request low-power WebGPU adapter (e.g. integrated GPU on dual-GPU systems). */
  webgpuLowPower: boolean;
}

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
  /** UI language preference ("auto" follows browser UI locale). */
  uiLanguage: UiLanguagePreference;
  /** Persisted non-default hostnames explicitly enabled by the user. */
  enabledSites: string[];
  inferenceBackend: InferenceBackendPreference;
  computeThrottleMode: ComputeThrottleMode;
  /** Custom mode target realtime multiplier (0 = unlimited). */
  maxInferenceSpeed: number;
  /** Custom mode max active compute duty cycle percent (5..100). */
  maxDutyCyclePct: number;
  /** Prefer low-power WebGPU adapter (iGPU on dual-GPU devices). */
  webgpuLowPower: boolean;
  /** Optional lookahead cap in minutes (0 = scan full video). */
  scanLookaheadMinutes: number;
  /** Pause background scanning while video is paused once buffered ahead. */
  pauseScanWhenVideoPaused: boolean;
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
  | "buffered"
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
