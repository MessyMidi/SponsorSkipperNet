import type { CategoryMeta, ExtensionSettings, SegmentCategory, SkipAction } from "./types";

/**
 * Exact 5 categories trained in SponsorSkipperNet (matching training/src/model.py CATEGORIES order).
 */
export const CATEGORY_LIST: readonly CategoryMeta[] = [
  {
    id: "sponsor",
    name: "Sponsor / Paid Promotion",
    shortName: "Sponsor",
    description: "Paid endorsements, sponsored ad reads, product placements, and promo codes",
    color: "#00d400",
    previewColor: "#007800",
    opacity: 0.78,
    defaultAction: "auto",
  },
  {
    id: "selfpromo",
    name: "Self-Promotion",
    shortName: "Self-Promo",
    description: "Creator merchandise, paid courses, newsletters, or channel membership plugs",
    color: "#facc15",
    previewColor: "#a16207",
    opacity: 0.75,
    defaultAction: "manual",
  },
  {
    id: "interaction",
    name: "Interaction Reminder",
    shortName: "Interaction",
    description: "Calls to like, subscribe, comment, share, or enable notifications",
    color: "#cc00ff",
    previewColor: "#6c0087",
    opacity: 0.75,
    defaultAction: "manual",
  },
  {
    id: "intro",
    name: "Intro / Intermission",
    shortName: "Intro",
    description: "Long opening sequences, bumpers, or non-content warm-up chatter",
    color: "#00e5ff",
    previewColor: "#007c91",
    opacity: 0.75,
    defaultAction: "manual",
  },
  {
    id: "outro",
    name: "Outro / Endcards",
    shortName: "Outro",
    description: "Closing credits, thank-you rolls, next-episode teasers, and end screens",
    color: "#3b82f6",
    previewColor: "#1d4ed8",
    opacity: 0.75,
    defaultAction: "manual",
  },
] as const;

export const MODEL_CATEGORIES: readonly SegmentCategory[] = CATEGORY_LIST.map((c) => c.id);

export const CATEGORY_MAP: Record<SegmentCategory, CategoryMeta> = Object.fromEntries(
  CATEGORY_LIST.map((c) => [c.id, c])
) as Record<SegmentCategory, CategoryMeta>;

export function getDefaultCategoryActions(): Record<SegmentCategory, SkipAction> {
  return Object.fromEntries(
    CATEGORY_LIST.map((c) => [c.id, c.defaultAction])
  ) as Record<SegmentCategory, SkipAction>;
}

export const DEFAULT_SETTINGS: ExtensionSettings = {
  enabled: true,
  uiLanguage: "auto",
  enabledSites: [],
  inferenceBackend: "auto",
  computeThrottleMode: "full",
  maxInferenceSpeed: 5,
  maxDutyCyclePct: 20,
  webgpuLowPower: false,
  scanLookaheadMinutes: 0,
  pauseScanWhenVideoPaused: false,
  autoAnalyzeOnOpen: true,
  speculativePrefetch: true,
  pauseOnBattery: false,
  sponsorThreshold: 0.85,
  otherThreshold: 0.65,
  skipOnSeekToSegment: false,
  showSkipNotice: true,
  advanceSkipNotice: true,
  skipNoticeDurationBeforeSec: 3,
  skipNoticeDurationSec: 4,
  noticeVisibilityMode: "faded-auto",
  cacheTtlHours: 168,
  categories: getDefaultCategoryActions(),
};
