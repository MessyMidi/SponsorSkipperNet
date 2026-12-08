import type { SponsorSegment, TimeRange } from "../shared/types";

const DEFAULT_GAP_TOLERANCE_SEC = 1.0;
const MIN_UNSCANNED_SLIVER_SEC = 3.0;

/**
 * Normalize, clamp to [0, duration], sort, and merge overlapping or adjacent ranges.
 */
export function mergeTimeRanges(
  ranges: TimeRange[],
  duration = Infinity,
  gapToleranceSec = DEFAULT_GAP_TOLERANCE_SEC
): TimeRange[] {
  const valid: TimeRange[] = [];
  for (const r of ranges) {
    if (!Number.isFinite(r.start) || !Number.isFinite(r.end)) continue;
    const start = Math.max(0, Math.min(r.start, duration));
    const end = Math.max(start, Math.min(r.end, duration));
    if (end - start <= 0.05) continue;
    valid.push({ start: Number(start.toFixed(2)), end: Number(end.toFixed(2)) });
  }

  if (valid.length <= 1) return valid;
  valid.sort((a, b) => a.start - b.start || a.end - b.end);

  const merged: TimeRange[] = [{ ...valid[0] }];
  for (let i = 1; i < valid.length; i++) {
    const prev = merged[merged.length - 1];
    const cur = valid[i];
    if (cur.start <= prev.end + gapToleranceSec) {
      prev.end = Math.max(prev.end, cur.end);
    } else {
      merged.push({ ...cur });
    }
  }
  return merged;
}

/**
 * Subtract already-covered intervals from a target interval, returning only unscanned parts.
 */
export function subtractCoveredRanges(
  target: TimeRange,
  covered: TimeRange[],
  minSliverSec = MIN_UNSCANNED_SLIVER_SEC
): TimeRange[] {
  if (target.end <= target.start) return [];
  const mergedCovered = mergeTimeRanges(covered);
  const result: TimeRange[] = [];
  let cursor = target.start;

  for (const cov of mergedCovered) {
    if (cov.end <= cursor) continue;
    if (cov.start >= target.end) break;

    if (cov.start > cursor) {
      const segEnd = Math.min(cov.start, target.end);
      if (segEnd - cursor >= minSliverSec) {
        result.push({
          start: Number(cursor.toFixed(2)),
          end: Number(segEnd.toFixed(2)),
        });
      }
    }
    cursor = Math.max(cursor, cov.end);
    if (cursor >= target.end) break;
  }

  if (target.end - cursor >= minSliverSec) {
    result.push({
      start: Number(cursor.toFixed(2)),
      end: Number(target.end.toFixed(2)),
    });
  }

  return result;
}

export function findContainingRange(
  time: number,
  ranges: TimeRange[],
  toleranceSec = 0.5
): TimeRange | null {
  for (const r of ranges) {
    if (time >= r.start - toleranceSec && time <= r.end + toleranceSec) {
      return r;
    }
  }
  return null;
}

export function getTotalScannedSeconds(ranges: TimeRange[]): number {
  return mergeTimeRanges(ranges).reduce((acc, r) => acc + Math.max(0, r.end - r.start), 0);
}

export interface PlanWindowInput {
  currentTime: number;
  duration: number;
  scannedRanges: TimeRange[];
  inFlightRanges: TimeRange[];
  windowSec: number;
  lookaheadSec?: number;
  seekBackwardSec?: number;
}

export function planNextScanWindows(input: PlanWindowInput): TimeRange[] {
  const { duration, scannedRanges, inFlightRanges, windowSec } = input;
  if (!Number.isFinite(duration) || duration <= 0) return [];

  const currentTime = Math.max(0, Math.min(input.currentTime, duration));
  const known = mergeTimeRanges([...scannedRanges, ...inFlightRanges], duration);

  if (windowSec <= 0 || duration <= windowSec + 15) {
    return subtractCoveredRanges({ start: 0, end: duration }, known);
  }

  const lookaheadSec = input.lookaheadSec ?? Math.min(600, windowSec / 2);
  const seekBackwardSec = input.seekBackwardSec ?? Math.min(600, windowSec / 2);

  const containing = findContainingRange(currentTime, known);

  if (!containing) {
    const desiredStart = currentTime <= 5 ? 0 : Math.max(0, currentTime - seekBackwardSec);
    const desiredEnd = Math.min(
      duration,
      Math.max(desiredStart + windowSec, currentTime + windowSec)
    );
    const missing = subtractCoveredRanges({ start: desiredStart, end: desiredEnd }, known);
    return missing.sort((a, b) => {
      const aContains = currentTime >= a.start && currentTime <= a.end ? 0 : 1;
      const bContains = currentTime >= b.start && currentTime <= b.end ? 0 : 1;
      if (aContains !== bContains) return aContains - bContains;
      return Math.abs(a.start - currentTime) - Math.abs(b.start - currentTime);
    });
  }

  const remainingAhead = containing.end - currentTime;
  if (containing.end < duration - MIN_UNSCANNED_SLIVER_SEC && remainingAhead <= lookaheadSec) {
    const nextStart = containing.end;
    const nextEnd = Math.min(duration, nextStart + windowSec);
    return subtractCoveredRanges({ start: nextStart, end: nextEnd }, known);
  }

  return [];
}

/**
 * Merge newly discovered window segments into existing segments without creating duplicates.
 */
export function mergeDiscoveredSegments(
  existing: SponsorSegment[],
  incoming: SponsorSegment[]
): SponsorSegment[] {
  const all = [...existing, ...incoming].sort((a, b) => a.start - b.start || a.end - b.end);
  if (all.length === 0) return [];
  const merged: SponsorSegment[] = [];
  const lastByCategory = new Map<SponsorSegment["category"], SponsorSegment>();

  for (const seg of all) {
    const prev = lastByCategory.get(seg.category);
    if (prev && seg.start <= prev.end + 2.5) {
      prev.end = Math.max(prev.end, seg.end);
      prev.confidence = Math.max(prev.confidence, seg.confidence);
      if (seg.reason && !prev.reason.includes(seg.reason)) {
        prev.reason = prev.reason ? `${prev.reason}; ${seg.reason}`.slice(0, 90) : seg.reason;
      }
      prev.id = `${prev.category}-${Math.round(prev.start * 10)}-${Math.round(prev.end * 10)}`;
    } else {
      const copy = { ...seg };
      merged.push(copy);
      lastByCategory.set(copy.category, copy);
    }
  }

  return merged;
}

export interface StabilizeStreamingOptions {
  existing: SponsorSegment[];
  incoming: SponsorSegment[];
  islandStart: number;
  islandEnd: number;
  totalDuration: number;
  isFinalPass: boolean;
  frontierGuardSec?: number;
  settledMarginSec?: number;
  antiJitterThresholdSec?: number;
  /** Minimum contiguous island span (seconds) required before emitting segments on an unfinished scan. */
  minUnfinishedIslandSec?: number;
}

function segmentOverlapSec(a: SponsorSegment, b: SponsorSegment): number {
  return Math.max(0, Math.min(a.end, b.end) - Math.max(a.start, b.start));
}

function segmentIou(a: SponsorSegment, b: SponsorSegment): number {
  const inter = segmentOverlapSec(a, b);
  if (inter <= 0) return 0;
  const union = Math.max(a.end, b.end) - Math.min(a.start, b.start);
  return union > 0 ? inter / union : 0;
}

/**
 * Stabilize predicted segments inside an expanding streaming scan island so segments never
 * flicker, jitter by 0.2s every batch, or emit half-cut ads right against an unfinished frontier.
 */
export function stabilizeStreamingSegments(options: StabilizeStreamingOptions): SponsorSegment[] {
  const {
    existing,
    incoming,
    islandStart,
    islandEnd,
    totalDuration,
    isFinalPass,
    frontierGuardSec = 10.0,
    settledMarginSec = 90.0,
    antiJitterThresholdSec = 4.0,
    minUnfinishedIslandSec = 120.0,
  } = options;

  const outside: SponsorSegment[] = [];
  const insideOld: SponsorSegment[] = [];
  for (const seg of existing) {
    const mid = (seg.start + seg.end) / 2;
    if (mid < islandStart - 0.5 || mid > islandEnd + 0.5) {
      outside.push(seg);
    } else {
      insideOld.push(seg);
    }
  }

  if (isFinalPass) {
    return mergeDiscoveredSegments(outside, incoming);
  }

  const hasUnfinishedRightFrontier = totalDuration > 0 && islandEnd < totalDuration - 5.0;
  const hasUnfinishedLeftFrontier = islandStart > 5.0;
  const islandSpan = Math.max(0, islandEnd - islandStart);

  // Guard against short-window OOD hallucinations (e.g. [0, 60s] prefix or isolated 60s seek batch
  // lacking enough surrounding main-video narration context).
  if (
    (hasUnfinishedRightFrontier || hasUnfinishedLeftFrontier) &&
    islandSpan < minUnfinishedIslandSec
  ) {
    return mergeDiscoveredSegments(outside, []);
  }

  const filteredIncoming = incoming.filter((seg) => {
    if (hasUnfinishedRightFrontier && seg.end >= islandEnd - frontierGuardSec) {
      return false;
    }
    if (hasUnfinishedLeftFrontier && seg.start <= islandStart + frontierGuardSec) {
      return false;
    }
    return true;
  });

  const usedIncoming = new Set<number>();
  const stabilizedInside: SponsorSegment[] = [];

  for (const oldSeg of insideOld) {
    const isSettledRight =
      !hasUnfinishedRightFrontier || oldSeg.end <= islandEnd - settledMarginSec;
    const isSettledLeft =
      !hasUnfinishedLeftFrontier || oldSeg.start >= islandStart + settledMarginSec;
    const isSettled = isSettledRight && isSettledLeft;

    let bestIdx = -1;
    let bestIou = 0;
    for (let i = 0; i < filteredIncoming.length; i++) {
      if (usedIncoming.has(i)) continue;
      const cand = filteredIncoming[i];
      if (cand.category !== oldSeg.category) continue;
      const iou = segmentIou(oldSeg, cand);
      const ov = segmentOverlapSec(oldSeg, cand);
      const minLen = Math.max(0.5, Math.min(oldSeg.end - oldSeg.start, cand.end - cand.start));
      if ((iou >= 0.4 || ov / minLen >= 0.5) && iou >= bestIou) {
        bestIou = iou;
        bestIdx = i;
      }
    }

    if (bestIdx >= 0) {
      usedIncoming.add(bestIdx);
      const cand = filteredIncoming[bestIdx];
      const deltaStart = Math.abs(cand.start - oldSeg.start);
      const deltaEnd = Math.abs(cand.end - oldSeg.end);
      if (
        isSettled &&
        deltaStart <= antiJitterThresholdSec &&
        deltaEnd <= antiJitterThresholdSec
      ) {
        stabilizedInside.push({
          ...oldSeg,
          confidence: Math.max(oldSeg.confidence, cand.confidence),
        });
      } else {
        stabilizedInside.push(cand);
      }
    } else if (isSettled && oldSeg.confidence >= 0.88) {
      stabilizedInside.push(oldSeg);
    }
  }

  for (let i = 0; i < filteredIncoming.length; i++) {
    if (!usedIncoming.has(i)) {
      stabilizedInside.push(filteredIncoming[i]);
    }
  }

  return mergeDiscoveredSegments(outside, stabilizedInside);
}
