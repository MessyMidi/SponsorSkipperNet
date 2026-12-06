import type { ExtensionSettings, SkipAction, SponsorSegment } from "../shared/types";

export interface SegmentVisit {
  inside: boolean;
  excludedByUndo: boolean;
  manualOnlyThisVisit: boolean;
  autoSkippedThisVisit: boolean;
}

export interface SkipEngineState {
  visits: Record<string, SegmentVisit>;
}

export function createInitialSkipState(): SkipEngineState {
  return { visits: {} };
}

export type SkipDirective =
  | { kind: "none" }
  | {
      kind: "auto_skip";
      segments: SponsorSegment[];
      targetTime: number;
      undoStartTime: number;
    }
  | {
      kind: "manual_prompt";
      segment: SponsorSegment;
    };

export interface EvaluateInput {
  time: number;
  duration: number;
  paused: boolean;
  waiting: boolean;
  isUserSeek: boolean;
  segments: SponsorSegment[];
  settings: ExtensionSettings;
  state: SkipEngineState;
}

export interface EvaluateResult {
  nextState: SkipEngineState;
  directive: SkipDirective;
}

export function getSegmentAction(
  seg: SponsorSegment,
  settings: ExtensionSettings
): SkipAction {
  if (!settings.enabled) return "disabled";
  return settings.categories[seg.category] ?? "disabled";
}

export function isInsideHalfOpen(time: number, seg: SponsorSegment): boolean {
  return time >= seg.start && time < seg.end;
}

/**
 * Clamp seek target so jumping to an outro/segment touching EOF never lands past duration.
 */
export function clampSeekTarget(end: number, duration: number): number {
  if (!Number.isFinite(duration) || duration <= 0) return end;
  if (end >= duration - 0.05) {
    return Math.max(0, duration - 0.1);
  }
  return Math.max(0, Math.min(end, duration));
}

/**
 * Merge overlapping or immediately adjacent (< 0.5s gap) auto-skip segments into one jump.
 */
export function mergeChainedAutoSkips(
  triggerSegment: SponsorSegment,
  allAutoSegments: SponsorSegment[]
): SponsorSegment[] {
  const included: SponsorSegment[] = [triggerSegment];
  const includedIds = new Set<string>([triggerSegment.id]);
  let currentEnd = triggerSegment.end;
  let changed = true;

  while (changed) {
    changed = false;
    for (const seg of allAutoSegments) {
      if (includedIds.has(seg.id)) continue;
      if (seg.start <= currentEnd + 0.5 && seg.end > currentEnd) {
        included.push(seg);
        includedIds.add(seg.id);
        currentEnd = seg.end;
        changed = true;
      }
    }
  }

  return included.sort((a, b) => a.start - b.start);
}

/**
 * Mark undone segments (and any directly overlapping segments) as excluded for the current visit
 * so seeking back to segment.start does not cause an infinite re-skip loop.
 */
export function markSegmentsUndone(
  state: SkipEngineState,
  undoneSegments: SponsorSegment[],
  allSegments: SponsorSegment[]
): SkipEngineState {
  const nextVisits: Record<string, SegmentVisit> = { ...state.visits };
  const idsToExclude = new Set<string>(undoneSegments.map((s) => s.id));

  for (const undone of undoneSegments) {
    for (const other of allSegments) {
      if (other.start < undone.end && other.end > undone.start) {
        idsToExclude.add(other.id);
      }
    }
  }

  for (const id of idsToExclude) {
    const prev = nextVisits[id] ?? {
      inside: false,
      excludedByUndo: false,
      manualOnlyThisVisit: false,
      autoSkippedThisVisit: false,
    };
    nextVisits[id] = {
      ...prev,
      inside: true,
      excludedByUndo: true,
      autoSkippedThisVisit: false,
    };
  }

  return { visits: nextVisits };
}

export function evaluateSkipStep(input: EvaluateInput): EvaluateResult {
  const { time, duration, paused, waiting, isUserSeek, segments, settings, state } = input;
  const nextVisits: Record<string, SegmentVisit> = {};

  // Update per-segment visit transitions using half-open [start, end)
  for (const seg of segments) {
    const prev = state.visits[seg.id] ?? {
      inside: false,
      excludedByUndo: false,
      manualOnlyThisVisit: false,
      autoSkippedThisVisit: false,
    };
    const nowInside = isInsideHalfOpen(time, seg);

    if (nowInside && !prev.inside) {
      nextVisits[seg.id] = {
        inside: true,
        excludedByUndo: false,
        manualOnlyThisVisit: isUserSeek && !settings.skipOnSeekToSegment,
        autoSkippedThisVisit: false,
      };
    } else if (!nowInside && prev.inside) {
      nextVisits[seg.id] = {
        inside: false,
        excludedByUndo: false,
        manualOnlyThisVisit: false,
        autoSkippedThisVisit: false,
      };
    } else {
      nextVisits[seg.id] = { ...prev, inside: nowInside };
    }
  }

  if (!settings.enabled || segments.length === 0) {
    return { nextState: { visits: nextVisits }, directive: { kind: "none" } };
  }

  if (duration > 1 && time >= duration - 0.15) {
    return { nextState: { visits: nextVisits }, directive: { kind: "none" } };
  }

  const activeSegments = segments.filter((s) => isInsideHalfOpen(time, s));
  if (activeSegments.length === 0) {
    return { nextState: { visits: nextVisits }, directive: { kind: "none" } };
  }

  // Full-video ad guardrail: never auto-skip >= 75% of the video straight to EOF
  const isFullVideoAdGuard = (spanSec: number): boolean =>
    Number.isFinite(duration) && duration >= 30 && spanSec / duration >= 0.75;

  if (!paused && !waiting) {
    const eligibleAuto = segments.filter((s) => {
      if (getSegmentAction(s, settings) !== "auto") return false;
      const v = nextVisits[s.id];
      return !v?.excludedByUndo && !v?.manualOnlyThisVisit && !v?.autoSkippedThisVisit;
    });

    const activeAuto = activeSegments.find((s) => eligibleAuto.some((e) => e.id === s.id));
    if (activeAuto) {
      const merged = mergeChainedAutoSkips(activeAuto, eligibleAuto);
      const minStart = Math.min(...merged.map((s) => s.start));
      const maxEnd = Math.max(...merged.map((s) => s.end));
      const targetTime = clampSeekTarget(maxEnd, duration);
      if (!isFullVideoAdGuard(maxEnd - minStart) && targetTime > time + 0.15) {
        for (const m of merged) {
          nextVisits[m.id] = {
            ...(nextVisits[m.id] ?? {
              inside: false,
              excludedByUndo: false,
              manualOnlyThisVisit: false,
              autoSkippedThisVisit: false,
            }),
            autoSkippedThisVisit: true,
          };
        }
        return {
          nextState: { visits: nextVisits },
          directive: {
            kind: "auto_skip",
            segments: merged,
            targetTime,
            undoStartTime: minStart,
          },
        };
      }
    }
  }

  const manualCandidate = activeSegments.find((s) => {
    const action = getSegmentAction(s, settings);
    if (action === "manual") return true;
    if (action === "auto") {
      if (isFullVideoAdGuard(s.end - s.start)) return true;
      const v = nextVisits[s.id];
      return Boolean(v?.manualOnlyThisVisit || v?.excludedByUndo);
    }
    return false;
  });

  if (manualCandidate) {
    return {
      nextState: { visits: nextVisits },
      directive: { kind: "manual_prompt", segment: manualCandidate },
    };
  }

  return { nextState: { visits: nextVisits }, directive: { kind: "none" } };
}

export interface UpcomingSkipCandidate {
  segments: SponsorSegment[];
  startTime: number;
  targetTime: number;
}

/**
 * Find the earliest upcoming auto-skip segment chain starting within the configured
 * advance-notice lead window `(time, time + leadSec * playbackRate]`.
 */
export function findUpcomingAutoSkipCandidate(input: {
  time: number;
  duration: number;
  playbackRate: number;
  paused: boolean;
  waiting: boolean;
  leadSec: number;
  segments: SponsorSegment[];
  settings: ExtensionSettings;
  state: SkipEngineState;
  isCancelled?: (segments: SponsorSegment[]) => boolean;
}): UpcomingSkipCandidate | null {
  const {
    time,
    duration,
    playbackRate,
    paused,
    waiting,
    leadSec,
    segments,
    settings,
    state,
    isCancelled,
  } = input;

  if (!settings.enabled || !settings.advanceSkipNotice || !settings.showSkipNotice) {
    return null;
  }
  if (paused || waiting || segments.length === 0 || leadSec <= 0) {
    return null;
  }

  const rate = Number.isFinite(playbackRate) && playbackRate > 0.01 ? playbackRate : 1;
  const windowMediaSec = leadSec * rate;
  const isFullVideoAdGuard = (spanSec: number): boolean =>
    Number.isFinite(duration) && duration >= 30 && spanSec / duration >= 0.75;

  const eligibleAuto = segments
    .filter((s) => {
      if (getSegmentAction(s, settings) !== "auto") return false;
      const v = state.visits[s.id];
      return !v?.excludedByUndo && !v?.manualOnlyThisVisit && !v?.autoSkippedThisVisit;
    })
    .sort((a, b) => a.start - b.start);

  for (const seg of eligibleAuto) {
    if (seg.start <= time) continue;
    if (seg.start - time > windowMediaSec) break;

    const merged = mergeChainedAutoSkips(seg, eligibleAuto);
    const minStart = Math.min(...merged.map((s) => s.start));
    const maxEnd = Math.max(...merged.map((s) => s.end));
    const targetTime = clampSeekTarget(maxEnd, duration);
    if (isFullVideoAdGuard(maxEnd - minStart) || targetTime <= minStart + 0.15) {
      continue;
    }
    if (isCancelled?.(merged)) {
      continue;
    }
    return {
      segments: merged,
      startTime: minStart,
      targetTime,
    };
  }

  return null;
}

/**
 * Adaptive boundary timer that sleeps 8..100ms depending on distance to the next segment edge
 * (including advance-notice lead edges when enabled), keeping playback boundary accuracy sharp
 * without busy-spinning or stalling in background tabs.
 */
export function computeNextBoundaryDelayMs(
  time: number,
  playbackRate: number,
  paused: boolean,
  waiting: boolean,
  segments: SponsorSegment[],
  advanceLeadSec = 0
): number {
  if (paused || waiting || segments.length === 0) return 120;
  const rate = playbackRate > 0 ? playbackRate : 1;
  const leadMediaSec = advanceLeadSec > 0 ? advanceLeadSec * rate : 0;
  let nextEdge = Infinity;
  for (const s of segments) {
    if (leadMediaSec > 0) {
      const previewStart = s.start - leadMediaSec;
      if (previewStart > time && previewStart < nextEdge) nextEdge = previewStart;
    }
    if (s.start > time && s.start < nextEdge) nextEdge = s.start;
    if (s.end > time && s.end < nextEdge) nextEdge = s.end;
  }
  if (!Number.isFinite(nextEdge)) return 120;
  const msUntilEdge = ((nextEdge - time) * 1000) / rate;
  return Math.max(8, Math.min(100, Math.floor(msUntilEdge)));
}
