import type {
  ComputeThrottleMode,
  ExtensionSettings,
  InferenceBackendPreference,
  InferencePacingHint,
  TimeRange,
} from "../shared/types";
import { findContainingRange, mergeTimeRanges } from "./scan-window";

export const CATCH_UP_BUFFER_SEC = 120;
export const CATCH_UP_MAX_COOLDOWN_MS = 1200;
export const MAX_CHUNK_COOLDOWN_MS = 15_000;
export const MAX_HEAD_COOLDOWN_MS = 2_000;
export const VIDEO_PAUSE_MIN_BUFFER_SEC = 180;
export const LOOKAHEAD_HYSTERESIS_SEC = 90;
export const MIN_LOOKAHEAD_SEC = 180;

export interface ComputePreset {
  targetSpeed: number;
  maxDutyCycle: number;
  forceWasm: boolean;
}

export const COMPUTE_PRESETS: Record<Exclude<ComputeThrottleMode, "custom">, ComputePreset> = {
  full: {
    targetSpeed: 0,
    maxDutyCycle: 1,
    forceWasm: false,
  },
  quiet: {
    targetSpeed: 5,
    maxDutyCycle: 0.2,
    forceWasm: false,
  },
  eco: {
    targetSpeed: 3,
    maxDutyCycle: 0.25,
    forceWasm: true,
  },
};

function clamp(val: number, min: number, max: number): number {
  if (!Number.isFinite(val)) return min;
  return Math.max(min, Math.min(max, val));
}

export function resolveEffectiveBackendPreference(
  settings: Pick<ExtensionSettings, "inferenceBackend" | "computeThrottleMode">
): InferenceBackendPreference {
  if (settings.computeThrottleMode === "eco") {
    return "wasm";
  }
  return settings.inferenceBackend;
}

export function resolvePacingHint(
  settings: Pick<
    ExtensionSettings,
    "computeThrottleMode" | "maxInferenceSpeed" | "maxDutyCyclePct" | "webgpuLowPower"
  >,
  playbackRate: number,
  leadAheadSec: number
): InferencePacingHint {
  const mode = settings.computeThrottleMode ?? "full";
  const webgpuLowPower = settings.webgpuLowPower === true;
  const isCatchUp = !Number.isFinite(leadAheadSec) ? false : leadAheadSec < CATCH_UP_BUFFER_SEC;

  if (mode === "full") {
    return {
      targetSpeed: 0,
      maxDutyCycle: 1,
      isCatchUp: false,
      webgpuLowPower,
    };
  }

  let baseSpeed: number;
  let maxDutyCycle: number;

  if (mode === "custom") {
    const rawSpeed = Number(settings.maxInferenceSpeed);
    baseSpeed = Number.isFinite(rawSpeed) && rawSpeed > 0 ? clamp(rawSpeed, 1, 50) : 0;
    const rawDuty = Number(settings.maxDutyCyclePct);
    maxDutyCycle = Number.isFinite(rawDuty) ? clamp(rawDuty, 5, 100) / 100 : 1;
  } else {
    const preset = COMPUTE_PRESETS[mode] ?? COMPUTE_PRESETS.full;
    baseSpeed = preset.targetSpeed;
    maxDutyCycle = preset.maxDutyCycle;
  }

  const safeRate = clamp(playbackRate > 0 ? playbackRate : 1, 0.5, 4);
  const targetSpeed = baseSpeed > 0 ? Math.max(baseSpeed, safeRate * 2) : 0;

  return {
    targetSpeed,
    maxDutyCycle,
    isCatchUp,
    webgpuLowPower,
  };
}

/**
 * Compute how long to cool down (ms) after running a single 30s encoder sub-chunk
 * or a head inference pass (`chunkAudioSec = 0`).
 *
 * Uses both realtime speed cap (`targetSpeed`) and active duty-cycle cap (`maxDutyCycle`)
 * so both fast desktop dGPUs (short burst -> long gap) and slower devices (duty-cycle bound)
 * keep average power well below fan spin-up thresholds without changing model input chunks.
 */
export function computeChunkCooldownMs(
  chunkAudioSec: number,
  elapsedMs: number,
  pacing?: InferencePacingHint | null
): number {
  if (!pacing) return 0;
  const targetSpeed = Number.isFinite(pacing.targetSpeed) ? Math.max(0, pacing.targetSpeed) : 0;
  const maxDutyCycle = Number.isFinite(pacing.maxDutyCycle)
    ? clamp(pacing.maxDutyCycle, 0.05, 1)
    : 1;

  if (targetSpeed <= 0 && maxDutyCycle >= 1) {
    return 0;
  }

  const safeElapsed = Math.max(0, Number.isFinite(elapsedMs) ? elapsedMs : 0);
  const safeAudioSec = Math.max(0, Number.isFinite(chunkAudioSec) ? chunkAudioSec : 0);

  const paceSleepMs =
    targetSpeed > 0 && safeAudioSec > 0 ? (safeAudioSec / targetSpeed) * 1000 - safeElapsed : 0;
  const dutySleepMs = maxDutyCycle < 1 ? safeElapsed * (1 / maxDutyCycle - 1) : 0;

  let sleepMs = Math.max(0, paceSleepMs, dutySleepMs);
  if (pacing.isCatchUp) {
    sleepMs = Math.min(sleepMs, CATCH_UP_MAX_COOLDOWN_MS);
  }
  const hardCap = safeAudioSec > 0 ? MAX_CHUNK_COOLDOWN_MS : MAX_HEAD_COOLDOWN_MS;
  return Math.min(Math.round(sleepMs), hardCap);
}

export interface LeadAheadInfo {
  /** Contiguous scanned seconds ahead of playhead. */
  leadAheadSec: number;
  /** True when the contiguous island covers all the way to the end of the media. */
  coveredToEnd: boolean;
}

export function computeContiguousLeadAhead(
  scannedRanges: TimeRange[],
  playheadSec: number,
  duration: number
): LeadAheadInfo {
  const safePlayhead = Math.max(0, Number.isFinite(playheadSec) ? playheadSec : 0);
  const clampDur = Number.isFinite(duration) && duration > 0 ? duration : Infinity;
  const merged = mergeTimeRanges(scannedRanges, clampDur);
  const containing = findContainingRange(safePlayhead, merged, 1.0);
  if (!containing) {
    return { leadAheadSec: 0, coveredToEnd: false };
  }
  const leadAheadSec = Math.max(0, containing.end - safePlayhead);
  const coveredToEnd = Number.isFinite(clampDur) && containing.end >= clampDur - 3.0;
  return { leadAheadSec, coveredToEnd };
}

export interface ScanHoldInput {
  playheadSec: number;
  duration: number;
  playbackRate: number;
  isVideoPaused: boolean;
  scannedRanges: TimeRange[];
  nextBatchStartSec: number;
  nextBatchEndSec: number;
  lookaheadMinutes: number;
  pauseWhenVideoPaused: boolean;
  wasHoldingForLookahead: boolean;
}

export interface ScanHoldDecision {
  hold: boolean;
  reason: "none" | "lookahead" | "video_paused";
  leadAheadSec: number;
  targetLeadSec: number;
}

export function evaluateScanHoldState(input: ScanHoldInput): ScanHoldDecision {
  const playhead = Math.max(0, Number.isFinite(input.playheadSec) ? input.playheadSec : 0);
  const duration = Number.isFinite(input.duration) && input.duration > 0 ? input.duration : 0;
  const { leadAheadSec, coveredToEnd } = computeContiguousLeadAhead(
    input.scannedRanges,
    playhead,
    duration
  );

  // 1. Optional pause-while-video-paused (only after sufficient buffer ahead for stable head context)
  if (
    input.pauseWhenVideoPaused &&
    input.isVideoPaused &&
    (leadAheadSec >= VIDEO_PAUSE_MIN_BUFFER_SEC || coveredToEnd)
  ) {
    return {
      hold: true,
      reason: "video_paused",
      leadAheadSec,
      targetLeadSec: VIDEO_PAUSE_MIN_BUFFER_SEC,
    };
  }

  // 2. Optional lookahead window cap (0 = disabled -> scan full video)
  const lookaheadMin =
    Number.isFinite(input.lookaheadMinutes) && input.lookaheadMinutes > 0
      ? input.lookaheadMinutes
      : 0;
  if (lookaheadMin <= 0) {
    return {
      hold: false,
      reason: "none",
      leadAheadSec,
      targetLeadSec: 0,
    };
  }

  const rateScale = clamp(input.playbackRate > 0 ? input.playbackRate : 1, 1, 2);
  const targetLeadSec = Math.max(MIN_LOOKAHEAD_SEC, Math.round(lookaheadMin * 60 * rateScale));
  const resumeLeadSec = Math.max(CATCH_UP_BUFFER_SEC + 30, targetLeadSec - LOOKAHEAD_HYSTERESIS_SEC);

  const isWrapAroundBehindPlayhead = input.nextBatchEndSec <= playhead + 0.5;
  if (isWrapAroundBehindPlayhead && (leadAheadSec >= targetLeadSec || coveredToEnd)) {
    return {
      hold: true,
      reason: "lookahead",
      leadAheadSec,
      targetLeadSec,
    };
  }

  // If the batch immediately contains or sits right ahead of an unscanned playhead, never hold.
  if (input.nextBatchStartSec <= playhead + 15 && input.nextBatchEndSec > playhead) {
    return {
      hold: false,
      reason: "none",
      leadAheadSec,
      targetLeadSec,
    };
  }

  if (input.wasHoldingForLookahead) {
    if (leadAheadSec >= resumeLeadSec || coveredToEnd) {
      return {
        hold: true,
        reason: "lookahead",
        leadAheadSec,
        targetLeadSec,
      };
    }
    return {
      hold: false,
      reason: "none",
      leadAheadSec,
      targetLeadSec,
    };
  }

  if (input.nextBatchStartSec >= playhead + targetLeadSec) {
    return {
      hold: true,
      reason: "lookahead",
      leadAheadSec,
      targetLeadSec,
    };
  }

  return {
    hold: false,
    reason: "none",
    leadAheadSec,
    targetLeadSec,
  };
}
