/**
 * Speculative Audio Prefetcher ("guess & prefetch ahead of playback")
 *
 * Implements two 100% platform-neutral speculative prefetch strategies:
 *   Strategy A — ISO BMFF `sidx` (Segment Index) Box Parser & HTTP Byte-Range Extrapolator:
 *     - Parses standard ISO/IEC 14496-12 `sidx` boxes (v0 & v1) inside fMP4 audio streams
 *       to map exact subsegment byte offsets and timestamps ahead of the playhead.
 *     - On progressive/rangeable HTTP audio URLs without `sidx`, extrapolates contiguous
 *       `Range: bytes=start-end` (or `?range=start-end`) slices ahead of observed offsets.
 *   Strategy B — Sequential Segment URL Template Guesser:
 *     - Detects numeric segment index patterns in observed audio chunk URLs
 *       (e.g. `seg-12.m4s`, `chunk_004.webm`, `audio/0015.aac`, `?sq=12`, `?seg=4`),
 *       preserving zero-padding width and extrapolating upcoming segment URLs cleanly.
 *   Both strategies are protected by `SpeculativeBackoffController`, which backs off
 *   and disables probing gracefully upon 404/403/429/5xx responses.
 */

import { readTopLevelBoxes } from "./wav";

export interface SidxReferenceEntry {
  index: number;
  referenceType: number; // 0 = media subsegment, 1 = nested sidx
  referencedSize: number;
  subsegmentDurationSec: number;
  startSec: number;
  endSec: number;
  byteStart: number;
  byteEnd: number; // inclusive HTTP Range end
}

export interface ParsedSidx {
  version: number;
  referenceId: number;
  timescale: number;
  earliestPresentationTimeSec: number;
  firstOffsetBytes: number;
  sidxBoxEndOffset: number;
  entries: SidxReferenceEntry[];
}

export interface ByteRangeSlice {
  byteStart: number;
  byteEnd: number; // inclusive
  rangeHeader: string;
  /** Estimated start timestamp of the fetched slice (includes left overlap if overlapEntries > 0). */
  estimatedStartSec?: number;
  /** Estimated end timestamp of the fetched slice (includes right overlap if overlapEntries > 0). */
  estimatedEndSec?: number;
  /** Inclusive start timestamp of the non-overlapping core region (seconds). */
  coreStartSec?: number;
  /** Exclusive end timestamp of the non-overlapping core region (seconds; null/undefined for final batch). */
  coreEndSec?: number;
  /** Byte offset of the core region start within the fetched slice. */
  coreByteOffsetInSlice?: number;
  /** Byte offset of the core region end within the fetched slice (also start of right overlap if any). */
  coreByteEndOffsetInSlice?: number;
  /** Whether a right overlap subsegment was appended after the core region. */
  hasRightOverlap?: boolean;
}

export interface SequentialUrlPattern {
  kind: "query" | "path";
  paramName?: string;
  currentIndex: number;
  padWidth: number;
  buildUrl: (nextIndex: number) => string;
  templateDescription: string;
}

export interface ParsedHttpContentRange {
  start: number;
  end: number;
  total: number | null;
}

/**
 * Parse an ISO/IEC 14496-12 `sidx` (Segment Index) box from an fMP4 header buffer.
 * Supports both version 0 (32-bit EPT/firstOffset) and version 1 (64-bit EPT/firstOffset).
 */
export function parseSidxBox(buffer: ArrayBuffer, bufferBaseByteOffset = 0): ParsedSidx | null {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  const boxes = readTopLevelBoxes(view, 0, bytes.byteLength);
  const sidx = boxes.find((b) => b.type === "sidx");
  if (!sidx) return null;

  const boxEnd = sidx.offset + sidx.size;
  let pos = sidx.offset + sidx.headerSize;
  if (pos + 12 > boxEnd) return null;

  const version = view.getUint8(pos);
  pos += 4; // version(1) + flags(3)

  const referenceId = view.getUint32(pos, false);
  pos += 4;
  const timescale = view.getUint32(pos, false) || 1;
  pos += 4;

  let earliestPresentationTime = 0;
  let firstOffset = 0;
  if (version === 0) {
    if (pos + 8 > boxEnd) return null;
    earliestPresentationTime = view.getUint32(pos, false);
    pos += 4;
    firstOffset = view.getUint32(pos, false);
    pos += 4;
  } else if (version === 1) {
    if (pos + 16 > boxEnd) return null;
    const eptHi = view.getUint32(pos, false);
    const eptLo = view.getUint32(pos + 4, false);
    earliestPresentationTime = eptHi * 2 ** 32 + eptLo;
    pos += 8;
    const offHi = view.getUint32(pos, false);
    const offLo = view.getUint32(pos + 4, false);
    firstOffset = offHi * 2 ** 32 + offLo;
    pos += 8;
  } else {
    return null;
  }

  if (pos + 4 > boxEnd) return null;
  pos += 2; // reserved (16 bits)
  const referenceCount = view.getUint16(pos, false);
  pos += 2;

  const sidxBoxEndOffset = bufferBaseByteOffset + boxEnd;
  let byteCursor = sidxBoxEndOffset + firstOffset;
  let timeCursor = earliestPresentationTime;
  const entries: SidxReferenceEntry[] = [];

  for (let i = 0; i < referenceCount; i++) {
    if (pos + 12 > boxEnd) break;
    const word0 = view.getUint32(pos, false);
    const referenceType = (word0 >>> 31) & 1;
    const referencedSize = word0 & 0x7fffffff;
    const subsegmentDuration = view.getUint32(pos + 4, false);
    pos += 12; // skip word2 (startsWithSAP + SAPType + SAPDeltaTime)

    const startSec = timeCursor / timescale;
    const durSec = subsegmentDuration / timescale;
    const endSec = startSec + durSec;
    const byteStart = byteCursor;
    const byteEnd = byteCursor + Math.max(1, referencedSize) - 1;

    entries.push({
      index: i,
      referenceType,
      referencedSize,
      subsegmentDurationSec: durSec,
      startSec,
      endSec,
      byteStart,
      byteEnd,
    });

    byteCursor += referencedSize;
    timeCursor += subsegmentDuration;
  }

  return {
    version,
    referenceId,
    timescale,
    earliestPresentationTimeSec: earliestPresentationTime / timescale,
    firstOffsetBytes: firstOffset,
    sidxBoxEndOffset,
    entries,
  };
}

/**
 * Parse a standard HTTP `Content-Range` header (e.g. `bytes 0-65535/1234567` or `bytes 0-65535/*`).
 */
export function parseContentRangeHeader(header: string): ParsedHttpContentRange | null {
  const m = /bytes\s+(\d+)-(\d+)\/(\d+|\*)/i.exec(header.trim());
  if (!m) return null;
  const start = Number.parseInt(m[1], 10);
  const end = Number.parseInt(m[2], 10);
  const total = m[3] === "*" ? null : Number.parseInt(m[3], 10);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return null;
  return { start, end, total: total !== null && Number.isFinite(total) ? total : null };
}

/**
 * Parse an HTTP `Range` request header (e.g. `bytes=65536-131071`).
 */
export function parseRequestRangeHeader(header: string): { start: number; end: number | null } | null {
  const m = /bytes=(\d+)-(\d*)/i.exec(header.trim());
  if (!m) return null;
  const start = Number.parseInt(m[1], 10);
  const end = m[2] ? Number.parseInt(m[2], 10) : null;
  if (!Number.isFinite(start)) return null;
  return { start, end: end !== null && Number.isFinite(end) ? end : null };
}

/**
 * Plan contiguous byte-range slices directly from a parsed `sidx` box, grouping subsegments
 * into ~`targetBatchSec` windows starting from `fromSec`.
 *
 * When `overlapEntries > 0`, includes up to `overlapEntries` contiguous neighboring
 * subsegments on both sides of each core batch so AAC priming and neural encoder context
 * match full-file decoding seamlessly.
 */
export function planSidxPrefetchBatches(
  sidx: ParsedSidx,
  fromSec = 0,
  targetBatchSec = 60,
  maxBatches = 8,
  overlapEntries = 0,
  maxBatchBytes = 8 * 1024 * 1024
): ByteRangeSlice[] {
  const mediaEntries = sidx.entries.filter((e) => e.referenceType === 0 && e.endSec > fromSec);
  if (mediaEntries.length === 0) return [];

  const pad = Math.max(0, Math.floor(overlapEntries));
  const byteCap = Number.isFinite(maxBatchBytes) && maxBatchBytes > 0 ? maxBatchBytes : Infinity;
  const batches: ByteRangeSlice[] = [];
  let i = 0;
  while (i < mediaEntries.length && batches.length < maxBatches) {
    const first = mediaEntries[i];
    let last = first;
    let j = i;
    while (j + 1 < mediaEntries.length) {
      const next = mediaEntries[j + 1];
      if (next.byteStart !== last.byteEnd + 1) break;
      if (next.startSec - first.startSec >= targetBatchSec) break;
      if (next.byteEnd - first.byteStart + 1 > byteCap) break;
      last = next;
      j++;
    }

    // Expand left/right by up to `pad` contiguous subsegments for boundary context
    let padStartIdx = i;
    for (let k = 0; k < pad && padStartIdx > 0; k++) {
      const prev = mediaEntries[padStartIdx - 1];
      const cur = mediaEntries[padStartIdx];
      if (prev.byteEnd + 1 !== cur.byteStart) break;
      padStartIdx--;
    }

    let padEndIdx = j;
    for (let k = 0; k < pad && padEndIdx + 1 < mediaEntries.length; k++) {
      const cur = mediaEntries[padEndIdx];
      const next = mediaEntries[padEndIdx + 1];
      if (cur.byteEnd + 1 !== next.byteStart) break;
      padEndIdx++;
    }

    const fetchFirst = mediaEntries[padStartIdx];
    const fetchLast = mediaEntries[padEndIdx];
    const hasNextCore = j + 1 < mediaEntries.length;
    const coreEndSec = hasNextCore ? mediaEntries[j + 1].startSec : last.endSec;

    batches.push({
      byteStart: fetchFirst.byteStart,
      byteEnd: fetchLast.byteEnd,
      rangeHeader: `bytes=${fetchFirst.byteStart}-${fetchLast.byteEnd}`,
      estimatedStartSec: fetchFirst.startSec,
      estimatedEndSec: fetchLast.endSec,
      coreStartSec: first.startSec,
      coreEndSec,
      coreByteOffsetInSlice: first.byteStart - fetchFirst.byteStart,
      coreByteEndOffsetInSlice: last.byteEnd + 1 - fetchFirst.byteStart,
      hasRightOverlap: padEndIdx > j,
    });
    i = j + 1;
  }
  return batches;
}

/**
 * Strategy A fallback: extrapolate subsequent HTTP `Range: bytes=start-end` slices ahead
 * of the latest observed byte offset on a rangeable audio stream.
 */
export function planByteRangeExtrapolation(options: {
  lastObservedByteEnd: number;
  totalBytes: number | null;
  chunkBytes?: number;
  maxSlices?: number;
}): ByteRangeSlice[] {
  const { lastObservedByteEnd, totalBytes, chunkBytes = 512 * 1024, maxSlices = 6 } = options;
  const step = Math.max(64 * 1024, Math.floor(chunkBytes));
  const slices: ByteRangeSlice[] = [];
  let cursor = Math.max(0, Math.floor(lastObservedByteEnd) + 1);

  for (let i = 0; i < maxSlices; i++) {
    if (totalBytes !== null && cursor >= totalBytes) break;
    const rawEnd = cursor + step - 1;
    const byteEnd = totalBytes !== null ? Math.min(totalBytes - 1, rawEnd) : rawEnd;
    if (byteEnd < cursor) break;
    slices.push({
      byteStart: cursor,
      byteEnd,
      rangeHeader: `bytes=${cursor}-${byteEnd}`,
    });
    cursor = byteEnd + 1;
  }
  return slices;
}

const SEQUENTIAL_QUERY_KEYS = [
  "sq",
  "seg",
  "segment",
  "chunk",
  "seq",
  "index",
  "idx",
  "part",
  "frag",
  "n",
];

/**
 * Strategy B: Detect a sequential numeric segment index inside an observed media chunk URL.
 * Supports:
 *   - Query parameters: `?sq=12`, `?seg=004`, `?chunk=7`, `?index=3`
 *   - Path segments: `seg-12.m4s`, `chunk_004.webm`, `audio/00015.aac`, `frag(3).mp4`
 */
export function detectSequentialUrlPattern(rawUrl: string): SequentialUrlPattern | null {
  let urlObj: URL;
  try {
    urlObj = new URL(rawUrl);
  } catch {
    return null;
  }

  // 1. Check well-known sequential query parameters
  for (const key of SEQUENTIAL_QUERY_KEYS) {
    const val = urlObj.searchParams.get(key);
    if (val !== null && /^\d{1,7}$/.test(val)) {
      const currentIndex = Number.parseInt(val, 10);
      const padWidth = val.length > 1 && val.startsWith("0") ? val.length : 0;
      return {
        kind: "query",
        paramName: key,
        currentIndex,
        padWidth,
        templateDescription: `?${key}=<N>`,
        buildUrl: (nextIndex: number) => {
          const next = new URL(urlObj.href);
          const formatted =
            padWidth > 0 ? String(nextIndex).padStart(padWidth, "0") : String(nextIndex);
          next.searchParams.set(key, formatted);
          return next.href;
        },
      };
    }
  }

  // 2. Check numeric segment patterns in the URL pathname
  const pathname = urlObj.pathname;
  const pathPatterns: RegExp[] = [
    // e.g. /seg-12.m4s, /chunk_004.webm, /media-0001.mp4, /part3.aac
    /^(.*?(?:seg|segment|chunk|frag|fragment|part|media|audio|init|stream)[-_./]?)(\d{1,7})(\.[a-z0-9]{2,5})$/i,
    // e.g. /frag(12) or /audio(004).m4s
    /^(.*?\()(\d{1,7})(\)(?:\.[a-z0-9]{2,5})?)$/i,
    // e.g. /audio/00012.m4s or /128k/5.aac
    /^(.*\/)(\d{1,7})(\.(?:m4s|m4a|aac|mp3|ogg|opus|webm|mp4|ts))$/i,
  ];

  for (const regex of pathPatterns) {
    const m = regex.exec(pathname);
    if (m) {
      const prefix = m[1];
      const digits = m[2];
      const suffix = m[3];
      const currentIndex = Number.parseInt(digits, 10);
      const padWidth = digits.length > 1 && digits.startsWith("0") ? digits.length : 0;
      return {
        kind: "path",
        currentIndex,
        padWidth,
        templateDescription: `${prefix}<N>${suffix}`,
        buildUrl: (nextIndex: number) => {
          const next = new URL(urlObj.href);
          const formatted =
            padWidth > 0 ? String(nextIndex).padStart(padWidth, "0") : String(nextIndex);
          next.pathname = `${prefix}${formatted}${suffix}`;
          return next.href;
        },
      };
    }
  }

  return null;
}

/**
 * Generate the next `count` speculative segment URLs after an observed sequential chunk URL.
 */
export function guessNextSegmentUrls(rawUrl: string, count = 4, step = 1): string[] {
  const pattern = detectSequentialUrlPattern(rawUrl);
  if (!pattern || count <= 0) return [];
  const out: string[] = [];
  for (let i = 1; i <= count; i++) {
    out.push(pattern.buildUrl(pattern.currentIndex + i * step));
  }
  return out;
}

export interface BackoffOptions {
  maxConsecutiveFailures?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
}

/**
 * Adaptive backoff & circuit-breaker for speculative probing so 404/403/429 responses
 * immediately stop redundant requests without spamming servers.
 */
export class SpeculativeBackoffController {
  private consecutiveFailures = 0;
  private permanentlyDisabled = false;
  private nextAllowedAtMs = 0;
  private readonly maxConsecutiveFailures: number;
  private readonly baseDelayMs: number;
  private readonly maxDelayMs: number;

  constructor(options: BackoffOptions = {}) {
    this.maxConsecutiveFailures = options.maxConsecutiveFailures ?? 3;
    this.baseDelayMs = options.baseDelayMs ?? 1500;
    this.maxDelayMs = options.maxDelayMs ?? 30000;
  }

  public canProbe(nowMs = Date.now()): boolean {
    if (this.permanentlyDisabled) return false;
    return nowMs >= this.nextAllowedAtMs;
  }

  public isDisabled(): boolean {
    return this.permanentlyDisabled;
  }

  public getFailureCount(): number {
    return this.consecutiveFailures;
  }

  public recordSuccess(): void {
    this.consecutiveFailures = 0;
    this.nextAllowedAtMs = 0;
  }

  public recordFailure(httpStatus?: number, nowMs = Date.now()): void {
    // 401/403/410 indicate hard auth/signed-URL rejection -> immediately open circuit
    if (httpStatus === 401 || httpStatus === 403 || httpStatus === 410) {
      this.consecutiveFailures = this.maxConsecutiveFailures;
      this.permanentlyDisabled = true;
      return;
    }

    this.consecutiveFailures += 1;
    if (this.consecutiveFailures >= this.maxConsecutiveFailures) {
      this.permanentlyDisabled = true;
      return;
    }

    const delay = Math.min(
      this.maxDelayMs,
      this.baseDelayMs * 2 ** (this.consecutiveFailures - 1)
    );
    this.nextAllowedAtMs = nowMs + delay;
  }

  public reset(): void {
    this.consecutiveFailures = 0;
    this.permanentlyDisabled = false;
    this.nextAllowedAtMs = 0;
  }
}
