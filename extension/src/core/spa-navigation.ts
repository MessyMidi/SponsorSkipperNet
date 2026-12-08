import { usesQueryRangeProtocol } from "./media-sniffer";
import { parseRequestRangeHeader } from "./prefetch-guesser";
import type { UrlNavTrigger } from "./url-change-debouncer";

export interface ReplaceStateCheckParams {
  navTrigger?: UrlNavTrigger;
  prevPathname: string;
  nextPathname: string;
  sameMediaElement: boolean;
  hasCurrentMediaKey: boolean;
  /** True if `<video>` already fired `emptied`/`loadstart` for an outgoing media swap. */
  mediaSwapDetected: boolean;
  prevVideoSrc: string;
  currentVideoSrc: string;
  prevDuration: number;
  currentDuration: number;
  preNavMseSeq: number;
  currentMseSeq: number;
  hasNewObservedTrack: boolean;
  wasEnded: boolean;
}

/**
 * Decide whether a `history.replaceState` URL change on the same pathname is purely benign
 * URL canonicalization (e.g. stripping query/tracking parameters on the active video) rather
 * than a media switch.
 *
 * Uses strictly platform-neutral HTML5/MSE signals and requires every media-unchanged check
 * to hold simultaneously (`&&`), so a reused `<video>` switching to a new `blob:` MediaSource,
 * firing `emptied`, changing duration, or opening a new audio stream is never swallowed.
 */
export function shouldTreatReplaceStateAsBenign(params: ReplaceStateCheckParams): boolean {
  if (
    params.navTrigger !== "replaceState" ||
    params.nextPathname !== params.prevPathname ||
    !params.sameMediaElement ||
    !params.hasCurrentMediaKey
  ) {
    return false;
  }

  if (params.mediaSwapDetected || params.wasEnded) {
    return false;
  }

  if (params.prevVideoSrc && params.currentVideoSrc && params.prevVideoSrc !== params.currentVideoSrc) {
    return false;
  }

  if (
    params.currentDuration > 5 &&
    params.prevDuration > 5 &&
    Math.abs(params.currentDuration - params.prevDuration) > 3.5
  ) {
    return false;
  }

  if (params.currentMseSeq !== params.preNavMseSeq) {
    return false;
  }

  if (params.hasNewObservedTrack) {
    return false;
  }

  return true;
}

export interface DepartingTrackSelectionParams {
  /** Track signatures present in sniffer at the navigation/swap snapshot. */
  preNavTracks: ReadonlySet<string>;
  /** Track signatures explicitly probed or decoded for the departing video. */
  usedByPrevVideo: ReadonlySet<string>;
  /** Lookup of when each track signature was first observed (ms epoch). */
  getTrackFirstObservedAt: (signature: string) => number | undefined;
  /** Timestamp (ms epoch) when the navigation or media swap started. */
  transitionAtMs: number;
  /**
   * True when the new video's `<video>` src or MSE SourceBuffer had already started swapping
   * before the URL change / poll snapshot was taken (without an earlier `emptied` baseline).
   */
  wasPreSwapped: boolean;
  /** Grace window (ms) before transitionAtMs to protect freshly preloaded incoming tracks. */
  preloadGraceMs?: number;
}

/**
 * Select which track signatures belong to the departing video and must be evicted/retired
 * from the sniffer. Always retires tracks used by the departing video, while protecting
 * freshly observed unused tracks when a player starts loading the next media before updating
 * `window.location`.
 */
export function selectDepartingTrackSignatures(
  params: DepartingTrackSelectionParams
): Set<string> {
  const departing = new Set<string>(params.usedByPrevVideo);
  const preloadGraceMs = params.preloadGraceMs ?? 2_000;

  if (!params.wasPreSwapped) {
    for (const sig of params.preNavTracks) {
      departing.add(sig);
    }
    return departing;
  }

  const cutoffMs = params.transitionAtMs - preloadGraceMs;
  for (const sig of params.preNavTracks) {
    if (departing.has(sig)) continue;
    const firstSeen = params.getTrackFirstObservedAt(sig);
    if (firstSeen === undefined || firstSeen < cutoffMs) {
      departing.add(sig);
    }
  }
  return departing;
}

export interface RetiredTrackEntry {
  retiredAtMs: number;
  ownerPageBase: string;
}

export interface StaleRetiredRequestCheck {
  entry: RetiredTrackEntry;
  currentPageBase: string;
  url: string;
  requestRange: string;
  requestStartedAt: number;
}

function isInitialByteZeroRequest(url: string, requestRange: string): boolean {
  if (requestRange) {
    const parsed = parseRequestRangeHeader(requestRange);
    if (parsed) {
      return parsed.start === 0;
    }
  }
  if (usesQueryRangeProtocol(url)) {
    try {
      const r = new URL(url).searchParams.get("range")?.trim() ?? "";
      return r.startsWith("0-");
    } catch {
      return false;
    }
  }
  return true;
}

/**
 * Determine whether an incoming `NETWORK_AUDIO_URL` for a previously retired track signature
 * is a stale/trailing request from a departed video and should be ignored.
 */
export function isRetiredTrackRequestStale(params: StaleRetiredRequestCheck): boolean {
  if (params.entry.ownerPageBase && params.currentPageBase === params.entry.ownerPageBase) {
    return false;
  }
  if (params.requestStartedAt < params.entry.retiredAtMs + 1_500) {
    return true;
  }
  if (!isInitialByteZeroRequest(params.url, params.requestRange)) {
    return true;
  }
  return false;
}

/**
 * Verify that a probed container track's duration is compatible with the active `<video>`
 * element's duration, preventing a stale audio stream from ever being decoded for a different
 * video.
 */
export function isContainerDurationMismatch(
  trackDurationSec: number,
  mediaDurationSec: number,
  reachesFileEnd: boolean
): boolean {
  if (
    !Number.isFinite(trackDurationSec) ||
    !Number.isFinite(mediaDurationSec) ||
    trackDurationSec <= 0 ||
    mediaDurationSec <= 15
  ) {
    return false;
  }
  const tolerance = Math.max(12, mediaDurationSec * 0.15);
  if (trackDurationSec > mediaDurationSec + tolerance) {
    return true;
  }
  if (reachesFileEnd && trackDurationSec < mediaDurationSec - tolerance) {
    return true;
  }
  return false;
}
