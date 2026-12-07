/**
 * Standard EBML / Matroska / WebM container parser, Cues indexer, and Cluster slicer.
 *
 * Platform-neutral implementation of RFC 8794 (EBML) & WebM/Matroska container elements:
 *   - Distinguishes audio-only vs video-only vs muxed WebM streams via Tracks/TrackType
 *   - Extracts clean decode-ready WebM init segments (`EBML` + unknown-size `Segment` + `Info` + `Tracks`)
 *   - Parses `SeekHead` & `Cues` to build exact timestamp -> byte-range maps for playback-priority prefetch
 *   - Extracts streaming `Cluster` elements across arbitrary MSE `appendBuffer` chunk boundaries
 *   - Slices and rebases `Cluster` timestamps to 0 for clean `OfflineAudioContext.decodeAudioData()` decoding
 */

import type { ByteRangeSlice } from "./prefetch-guesser";
import type { Fmp4Batch } from "./wav";

// Standard EBML / Matroska / WebM Element IDs (including VINT marker bits)
export const EBML_ID_EBML = 0x1a45dfa3;
export const EBML_ID_SEGMENT = 0x18538067;
export const EBML_ID_SEEK_HEAD = 0x114d9b74;
export const EBML_ID_SEEK = 0x4dbb;
export const EBML_ID_SEEK_ID = 0x53ab;
export const EBML_ID_SEEK_POSITION = 0x53ac;
export const EBML_ID_INFO = 0x1549a966;
export const EBML_ID_TIMESTAMP_SCALE = 0x2ad7b1;
export const EBML_ID_DURATION = 0x4489;
export const EBML_ID_TRACKS = 0x1654ae6b;
export const EBML_ID_TRACK_ENTRY = 0xae;
export const EBML_ID_TRACK_TYPE = 0x83;
export const EBML_ID_CUES = 0x1c53bb6b;
export const EBML_ID_CUE_POINT = 0xbb;
export const EBML_ID_CUE_TIME = 0xb3;
export const EBML_ID_CUE_TRACK_POSITIONS = 0xb7;
export const EBML_ID_CUE_CLUSTER_POSITION = 0xf1;
export const EBML_ID_CLUSTER = 0x1f43b675;
export const EBML_ID_CLUSTER_TIMESTAMP = 0xe7;

const DEFAULT_TIMESTAMP_SCALE_NS = 1_000_000; // 1 ms per tick

// Unknown-size Segment header: ID 0x18538067 + 8-byte all-ones VINT size
const UNKNOWN_SIZE_SEGMENT_HEADER = new Uint8Array([
  0x18, 0x53, 0x80, 0x67,
  0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
]);

export interface EbmlElementHeader {
  id: number;
  offset: number;
  headerSize: number;
  dataOffset: number;
  /** Byte length of payload, or -1 if EBML unknown size. */
  dataSize: number;
  /** End offset in buffer (`offset + headerSize + dataSize`), or -1 if unknown size. */
  endOffset: number;
  isUnknownSize: boolean;
}

export interface WebmInspection {
  isWebm: boolean;
  hasInfo: boolean;
  hasTracks: boolean;
  hasAudio: boolean;
  hasVideo: boolean;
  timestampScaleNs: number;
  durationSec: number;
  /** File byte offset where Segment payload begins (needed to resolve SeekHead & Cue positions). */
  segmentDataOffset: number;
  /** Clean EBML + unknown-size Segment + Info + Tracks init segment (no stale SeekHead/Cues). */
  initSegment: Uint8Array | null;
  /** Byte offset in file where Cues element begins (from SeekHead or direct scan), if known. */
  cuesFileOffset: number | null;
  /** Complete Cues element slice inside the inspected buffer, if already present. */
  cuesInBuffer: { offset: number; size: number } | null;
  /** Declared end offset of Cues in file if Cues started in buffer but was truncated. */
  cuesDeclaredEnd: number | null;
}

export interface WebmCueEntry {
  index: number;
  startSec: number;
  endSec: number;
  byteStart: number;
  byteEnd: number; // inclusive
}

export interface ParsedWebmCues {
  segmentDataOffset: number;
  timestampScaleNs: number;
  entries: WebmCueEntry[];
}

export interface ExtractedWebmCluster {
  startSec: number;
  timestampTicks: number;
  bytes: Uint8Array;
}

/**
 * Read an EBML Element ID (1..4 bytes, keeping the leading marker bit).
 */
export function readEbmlId(
  bytes: Uint8Array,
  offset: number,
  limit = bytes.byteLength
): { id: number; length: number } | null {
  if (offset < 0 || offset >= limit) return null;
  const first = bytes[offset];
  if (first === 0) return null;

  let length = 1;
  let mask = 0x80;
  while (length <= 4 && (first & mask) === 0) {
    mask >>= 1;
    length++;
  }
  if (length > 4 || offset + length > limit) return null;

  let id = 0;
  for (let i = 0; i < length; i++) {
    id = id * 256 + bytes[offset + i];
  }
  return { id, length };
}

/**
 * Read an EBML VINT data size (1..8 bytes, stripping the leading marker bit).
 * Detects unknown-size VINTs (all value bits equal to 1).
 */
export function readEbmlSize(
  bytes: Uint8Array,
  offset: number,
  limit = bytes.byteLength
): { size: number; length: number; isUnknown: boolean } | null {
  if (offset < 0 || offset >= limit) return null;
  const first = bytes[offset];
  if (first === 0) return null;

  let length = 1;
  let mask = 0x80;
  while (length <= 8 && (first & mask) === 0) {
    mask >>= 1;
    length++;
  }
  if (length > 8 || offset + length > limit) return null;

  const firstVal = first & (mask - 1);
  let val = firstVal;
  let allOnes = firstVal === mask - 1;

  for (let i = 1; i < length; i++) {
    const b = bytes[offset + i];
    val = val * 256 + b;
    if (b !== 0xff) allOnes = false;
  }

  return {
    size: allOnes ? -1 : val,
    length,
    isUnknown: allOnes,
  };
}

/**
 * Read a single EBML element header (ID + size) starting at `offset`.
 */
export function readEbmlElementHeader(
  bytes: Uint8Array,
  offset: number,
  limit = bytes.byteLength
): EbmlElementHeader | null {
  const idRes = readEbmlId(bytes, offset, limit);
  if (!idRes) return null;
  const sizeRes = readEbmlSize(bytes, offset + idRes.length, limit);
  if (!sizeRes) return null;

  const headerSize = idRes.length + sizeRes.length;
  const dataOffset = offset + headerSize;
  const endOffset = sizeRes.isUnknown ? -1 : dataOffset + sizeRes.size;

  return {
    id: idRes.id,
    offset,
    headerSize,
    dataOffset,
    dataSize: sizeRes.size,
    endOffset,
    isUnknownSize: sizeRes.isUnknown,
  };
}

function readEbmlUint(bytes: Uint8Array, offset: number, size: number): number {
  if (size <= 0 || size > 8 || offset + size > bytes.byteLength) return 0;
  let val = 0;
  for (let i = 0; i < size; i++) {
    val = val * 256 + bytes[offset + i];
  }
  return val;
}

function readEbmlFloat(bytes: Uint8Array, offset: number, size: number): number {
  if (offset + size > bytes.byteLength) return 0;
  const view = new DataView(bytes.buffer, bytes.byteOffset + offset, size);
  if (size === 4) return view.getFloat32(0, false);
  if (size === 8) return view.getFloat64(0, false);
  return 0;
}

function writeEbmlUintBigEndian(bytes: Uint8Array, offset: number, size: number, value: number): void {
  let v = Math.max(0, Math.floor(value));
  for (let i = size - 1; i >= 0; i--) {
    bytes[offset + i] = v % 256;
    v = Math.floor(v / 256);
  }
}

export function looksLikeWebmHeader(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 4) return false;
  return (
    bytes[0] === 0x1a &&
    bytes[1] === 0x45 &&
    bytes[2] === 0xdf &&
    bytes[3] === 0xa3
  );
}

export function looksLikeWebmCluster(bytes: Uint8Array, offset = 0): boolean {
  if (offset + 4 > bytes.byteLength) return false;
  return (
    bytes[offset] === 0x1f &&
    bytes[offset + 1] === 0x43 &&
    bytes[offset + 2] === 0xb6 &&
    bytes[offset + 3] === 0x75
  );
}

export function looksLikeWebm(bytes: Uint8Array): boolean {
  return looksLikeWebmHeader(bytes) || looksLikeWebmCluster(bytes);
}

/**
 * Iterate direct child elements inside `[start, end)` stopping safely on truncation.
 */
function readChildElements(
  bytes: Uint8Array,
  start: number,
  end: number
): EbmlElementHeader[] {
  const out: EbmlElementHeader[] = [];
  let pos = start;
  while (pos < end) {
    const hdr = readEbmlElementHeader(bytes, pos, end);
    if (!hdr) break;
    if (hdr.isUnknownSize) {
      out.push(hdr);
      break;
    }
    if (hdr.endOffset > end) break;
    out.push(hdr);
    pos = hdr.endOffset;
  }
  return out;
}

/**
 * Build a clean WebM init segment (`EBML` + unknown-size `Segment` + `Info` + `Tracks`)
 * without `SeekHead` or `Cues`, suitable for prepending to arbitrary slices of `Cluster`s.
 */
function buildCleanWebmInit(
  ebmlBytes: Uint8Array,
  infoBytes: Uint8Array,
  tracksBytes: Uint8Array
): Uint8Array {
  const out = new Uint8Array(
    ebmlBytes.byteLength +
      UNKNOWN_SIZE_SEGMENT_HEADER.byteLength +
      infoBytes.byteLength +
      tracksBytes.byteLength
  );
  let pos = 0;
  out.set(ebmlBytes, pos);
  pos += ebmlBytes.byteLength;
  out.set(UNKNOWN_SIZE_SEGMENT_HEADER, pos);
  pos += UNKNOWN_SIZE_SEGMENT_HEADER.byteLength;
  out.set(infoBytes, pos);
  pos += infoBytes.byteLength;
  out.set(tracksBytes, pos);
  return out;
}

/**
 * Inspect a WebM/EBML probe buffer (typically the first 64 KB) to:
 *  - Distinguish audio-only vs video-only vs muxed streams (`TrackType`: 1=video, 2=audio)
 *  - Extract `TimestampScale`, `Duration`, and clean `EBML + Segment(Info + Tracks)` init bytes
 *  - Locate `Cues` (either already inside the probe buffer or via `SeekHead` offset)
 */
export function inspectWebmTracks(buffer: ArrayBuffer): WebmInspection {
  const bytes = new Uint8Array(buffer);
  const empty: WebmInspection = {
    isWebm: false,
    hasInfo: false,
    hasTracks: false,
    hasAudio: false,
    hasVideo: false,
    timestampScaleNs: DEFAULT_TIMESTAMP_SCALE_NS,
    durationSec: 0,
    segmentDataOffset: 0,
    initSegment: null,
    cuesFileOffset: null,
    cuesInBuffer: null,
    cuesDeclaredEnd: null,
  };

  if (!looksLikeWebmHeader(bytes)) return empty;

  const ebmlHdr = readEbmlElementHeader(bytes, 0, bytes.byteLength);
  if (!ebmlHdr || ebmlHdr.id !== EBML_ID_EBML || ebmlHdr.isUnknownSize || ebmlHdr.endOffset > bytes.byteLength) {
    return empty;
  }

  const segHdr = readEbmlElementHeader(bytes, ebmlHdr.endOffset, bytes.byteLength);
  if (!segHdr || segHdr.id !== EBML_ID_SEGMENT) {
    return { ...empty, isWebm: true };
  }

  const segmentDataOffset = segHdr.dataOffset;
  const segmentScanLimit =
    !segHdr.isUnknownSize && segHdr.endOffset <= bytes.byteLength
      ? segHdr.endOffset
      : bytes.byteLength;

  let timestampScaleNs = DEFAULT_TIMESTAMP_SCALE_NS;
  let durationTicks = 0;
  let hasInfo = false;
  let hasTracks = false;
  let hasAudio = false;
  let hasVideo = false;
  let infoSlice: Uint8Array | null = null;
  let tracksSlice: Uint8Array | null = null;
  let cuesFileOffset: number | null = null;
  let cuesInBuffer: { offset: number; size: number } | null = null;
  let cuesDeclaredEnd: number | null = null;

  let pos = segmentDataOffset;
  while (pos < segmentScanLimit) {
    const elem = readEbmlElementHeader(bytes, pos, segmentScanLimit);
    if (!elem) break;

    if (elem.id === EBML_ID_CUES) {
      cuesFileOffset = elem.offset;
      if (!elem.isUnknownSize) {
        cuesDeclaredEnd = elem.endOffset;
        if (elem.endOffset <= bytes.byteLength) {
          cuesInBuffer = { offset: elem.offset, size: elem.endOffset - elem.offset };
        }
      }
      if (elem.isUnknownSize || elem.endOffset > segmentScanLimit) break;
      pos = elem.endOffset;
      continue;
    }

    // Stop header scan once media clusters start (unless we haven't seen Cues and are scanning small files)
    if (elem.id === EBML_ID_CLUSTER) {
      if (elem.isUnknownSize || elem.endOffset > segmentScanLimit) break;
      pos = elem.endOffset;
      continue;
    }

    if (elem.isUnknownSize || elem.endOffset > segmentScanLimit) {
      break;
    }

    if (elem.id === EBML_ID_SEEK_HEAD) {
      const seeks = readChildElements(bytes, elem.dataOffset, elem.endOffset);
      for (const seek of seeks) {
        if (seek.id !== EBML_ID_SEEK || seek.isUnknownSize) continue;
        let seekId = 0;
        let seekPos: number | null = null;
        for (const field of readChildElements(bytes, seek.dataOffset, seek.endOffset)) {
          if (field.id === EBML_ID_SEEK_ID && !field.isUnknownSize) {
            seekId = readEbmlUint(bytes, field.dataOffset, field.dataSize);
          } else if (field.id === EBML_ID_SEEK_POSITION && !field.isUnknownSize) {
            seekPos = readEbmlUint(bytes, field.dataOffset, field.dataSize);
          }
        }
        if (seekId === EBML_ID_CUES && seekPos !== null) {
          cuesFileOffset = segmentDataOffset + seekPos;
        }
      }
    } else if (elem.id === EBML_ID_INFO) {
      hasInfo = true;
      infoSlice = bytes.slice(elem.offset, elem.endOffset);
      for (const field of readChildElements(bytes, elem.dataOffset, elem.endOffset)) {
        if (field.id === EBML_ID_TIMESTAMP_SCALE && !field.isUnknownSize) {
          const ts = readEbmlUint(bytes, field.dataOffset, field.dataSize);
          if (ts > 0) timestampScaleNs = ts;
        } else if (field.id === EBML_ID_DURATION && !field.isUnknownSize) {
          durationTicks = readEbmlFloat(bytes, field.dataOffset, field.dataSize);
        }
      }
    } else if (elem.id === EBML_ID_TRACKS) {
      hasTracks = true;
      tracksSlice = bytes.slice(elem.offset, elem.endOffset);
      for (const entry of readChildElements(bytes, elem.dataOffset, elem.endOffset)) {
        if (entry.id !== EBML_ID_TRACK_ENTRY || entry.isUnknownSize) continue;
        for (const field of readChildElements(bytes, entry.dataOffset, entry.endOffset)) {
          if (field.id === EBML_ID_TRACK_TYPE && !field.isUnknownSize) {
            const trackType = readEbmlUint(bytes, field.dataOffset, field.dataSize);
            if (trackType === 1) hasVideo = true;
            else if (trackType === 2) hasAudio = true;
          }
        }
      }
    }

    pos = elem.endOffset;
  }

  const ebmlSlice = bytes.slice(ebmlHdr.offset, ebmlHdr.endOffset);
  const initSegment =
    infoSlice && tracksSlice ? buildCleanWebmInit(ebmlSlice, infoSlice, tracksSlice) : null;
  const durationSec =
    durationTicks > 0 ? (durationTicks * timestampScaleNs) / 1e9 : 0;

  return {
    isWebm: true,
    hasInfo,
    hasTracks,
    hasAudio,
    hasVideo,
    timestampScaleNs,
    durationSec,
    segmentDataOffset,
    initSegment,
    cuesFileOffset,
    cuesInBuffer,
    cuesDeclaredEnd,
  };
}

/**
 * Parse a WebM `Cues` element from `buffer` (which may start directly at the `Cues` element
 * or contain a `Cues` element at `cuesOffsetInBuffer`) into timestamped byte-range entries.
 */
export function parseWebmCues(options: {
  buffer: ArrayBuffer;
  cuesOffsetInBuffer?: number;
  segmentDataOffset: number;
  timestampScaleNs: number;
  totalFileBytes?: number;
  cuesFileOffset?: number | null;
  durationSec?: number;
}): ParsedWebmCues | null {
  const bytes = new Uint8Array(options.buffer);
  const startOff = options.cuesOffsetInBuffer ?? 0;
  const cuesHdr = readEbmlElementHeader(bytes, startOff, bytes.byteLength);
  if (!cuesHdr || cuesHdr.id !== EBML_ID_CUES) return null;

  const limit =
    !cuesHdr.isUnknownSize && cuesHdr.endOffset <= bytes.byteLength
      ? cuesHdr.endOffset
      : bytes.byteLength;

  const scaleSec = Math.max(1, options.timestampScaleNs) / 1e9;
  const rawPoints: Array<{ timeSec: number; byteStart: number }> = [];

  for (const cp of readChildElements(bytes, cuesHdr.dataOffset, limit)) {
    if (cp.id !== EBML_ID_CUE_POINT || cp.isUnknownSize) continue;
    let cueTime: number | null = null;
    let clusterRelPos: number | null = null;

    for (const field of readChildElements(bytes, cp.dataOffset, cp.endOffset)) {
      if (field.id === EBML_ID_CUE_TIME && !field.isUnknownSize) {
        cueTime = readEbmlUint(bytes, field.dataOffset, field.dataSize);
      } else if (field.id === EBML_ID_CUE_TRACK_POSITIONS && !field.isUnknownSize) {
        for (const tpField of readChildElements(bytes, field.dataOffset, field.endOffset)) {
          if (tpField.id === EBML_ID_CUE_CLUSTER_POSITION && !tpField.isUnknownSize) {
            clusterRelPos = readEbmlUint(bytes, tpField.dataOffset, tpField.dataSize);
          }
        }
      }
    }

    if (cueTime !== null && clusterRelPos !== null) {
      rawPoints.push({
        timeSec: cueTime * scaleSec,
        byteStart: options.segmentDataOffset + clusterRelPos,
      });
    }
  }

  if (rawPoints.length === 0) return null;
  rawPoints.sort((a, b) => a.byteStart - b.byteStart);

  // Deduplicate identical byteStart entries
  const deduped: Array<{ timeSec: number; byteStart: number }> = [];
  for (const p of rawPoints) {
    if (deduped.length === 0 || deduped[deduped.length - 1].byteStart !== p.byteStart) {
      deduped.push(p);
    }
  }

  const entries: WebmCueEntry[] = [];
  for (let i = 0; i < deduped.length; i++) {
    const cur = deduped[i];
    const next = i + 1 < deduped.length ? deduped[i + 1] : null;
    let byteEnd: number;
    let endSec: number;

    if (next) {
      byteEnd = Math.max(cur.byteStart, next.byteStart - 1);
      endSec = Math.max(cur.timeSec + 0.1, next.timeSec);
    } else {
      // Determine last cluster end byte:
      // If Cues sits at the end of the file (after clusters), clusters end right before Cues.
      // Otherwise use totalFileBytes if known; fallback to average cluster size estimate.
      if (
        typeof options.cuesFileOffset === "number" &&
        options.cuesFileOffset > cur.byteStart
      ) {
        byteEnd = options.cuesFileOffset - 1;
      } else if (
        typeof options.totalFileBytes === "number" &&
        options.totalFileBytes > cur.byteStart
      ) {
        byteEnd = options.totalFileBytes - 1;
      } else if (entries.length > 0) {
        const prevSize = entries[entries.length - 1].byteEnd - entries[entries.length - 1].byteStart + 1;
        byteEnd = cur.byteStart + Math.max(65536, prevSize * 2) - 1;
      } else {
        byteEnd = cur.byteStart + 256 * 1024 - 1;
      }

      if (typeof options.durationSec === "number" && options.durationSec > cur.timeSec + 0.1) {
        endSec = options.durationSec;
      } else if (entries.length > 0) {
        const prevDur = entries[entries.length - 1].endSec - entries[entries.length - 1].startSec;
        endSec = cur.timeSec + Math.max(1, prevDur);
      } else {
        endSec = cur.timeSec + 10;
      }
    }

    entries.push({
      index: i,
      startSec: cur.timeSec,
      endSec,
      byteStart: cur.byteStart,
      byteEnd,
    });
  }

  return {
    segmentDataOffset: options.segmentDataOffset,
    timestampScaleNs: options.timestampScaleNs,
    entries,
  };
}

/**
 * Plan contiguous ~`targetBatchSec` byte-range prefetch batches from parsed WebM `Cues`,
 * with optional ±`overlapEntries` neighbor clusters for seamless Opus/encoder boundary context.
 */
export function planWebmCuesPrefetchBatches(
  cues: ParsedWebmCues,
  fromSec = 0,
  targetBatchSec = 60,
  maxBatches = 240,
  overlapEntries = 1,
  maxBatchBytes = 8 * 1024 * 1024
): ByteRangeSlice[] {
  const entries = cues.entries.filter((e) => e.endSec > fromSec);
  if (entries.length === 0) return [];

  const pad = Math.max(0, Math.floor(overlapEntries));
  const byteCap = Number.isFinite(maxBatchBytes) && maxBatchBytes > 0 ? maxBatchBytes : Infinity;
  const batches: ByteRangeSlice[] = [];
  let i = 0;

  while (i < entries.length && batches.length < maxBatches) {
    const first = entries[i];
    let last = first;
    let j = i;

    while (j + 1 < entries.length) {
      const next = entries[j + 1];
      if (next.byteStart !== last.byteEnd + 1) break;
      if (next.startSec - first.startSec >= targetBatchSec) break;
      if (next.byteEnd - first.byteStart + 1 > byteCap) break;
      last = next;
      j++;
    }

    let padStartIdx = i;
    for (let k = 0; k < pad && padStartIdx > 0; k++) {
      const prev = entries[padStartIdx - 1];
      const cur = entries[padStartIdx];
      if (prev.byteEnd + 1 !== cur.byteStart) break;
      padStartIdx--;
    }

    let padEndIdx = j;
    for (let k = 0; k < pad && padEndIdx + 1 < entries.length; k++) {
      const cur = entries[padEndIdx];
      const next = entries[padEndIdx + 1];
      if (cur.byteEnd + 1 !== next.byteStart) break;
      padEndIdx++;
    }

    const fetchFirst = entries[padStartIdx];
    const fetchLast = entries[padEndIdx];
    const hasNextCore = j + 1 < entries.length;
    const coreEndSec = hasNextCore ? entries[j + 1].startSec : last.endSec;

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
 * Read the Cluster Timestamp (in ticks) of a single Cluster byte slice.
 */
export function readClusterTimestampInfo(
  clusterBytes: Uint8Array,
  offset = 0,
  limit = clusterBytes.byteLength
): { ticks: number; valueOffset: number; valueSize: number } | null {
  const hdr = readEbmlElementHeader(clusterBytes, offset, limit);
  if (!hdr || hdr.id !== EBML_ID_CLUSTER) return null;
  const end = !hdr.isUnknownSize && hdr.endOffset <= limit ? hdr.endOffset : limit;

  let pos = hdr.dataOffset;
  // Cluster Timestamp is almost always the very first child element, scan up to 8 children
  for (let steps = 0; steps < 8 && pos < end; steps++) {
    const child = readEbmlElementHeader(clusterBytes, pos, end);
    if (!child || child.isUnknownSize || child.endOffset > end) break;
    if (child.id === EBML_ID_CLUSTER_TIMESTAMP) {
      return {
        ticks: readEbmlUint(clusterBytes, child.dataOffset, child.dataSize),
        valueOffset: child.dataOffset,
        valueSize: child.dataSize,
      };
    }
    pos = child.endOffset;
  }
  return null;
}

/**
 * Find the next Cluster or top-level WebM element boundary inside `bytes` starting at `from`.
 */
function findNextTopBoundary(bytes: Uint8Array, from: number, limit: number): number {
  for (let i = from; i + 4 <= limit; i++) {
    const b0 = bytes[i];
    if (
      (b0 === 0x1f && bytes[i + 1] === 0x43 && bytes[i + 2] === 0xb6 && bytes[i + 3] === 0x75) || // Cluster
      (b0 === 0x1c && bytes[i + 1] === 0x53 && bytes[i + 2] === 0xbb && bytes[i + 3] === 0x6b) || // Cues
      (b0 === 0x1a && bytes[i + 1] === 0x45 && bytes[i + 2] === 0xdf && bytes[i + 3] === 0xa3) // EBML
    ) {
      return i;
    }
  }
  return -1;
}

/**
 * Extract complete `Cluster` elements from a byte stream (handling leading init/metadata boxes
 * and returning any incomplete trailing cluster bytes for streaming MSE reassembly).
 */
export function extractWebmClusters(
  bytes: Uint8Array,
  timestampScaleNs = DEFAULT_TIMESTAMP_SCALE_NS,
  isStreamComplete = false
): { clusters: ExtractedWebmCluster[]; consumedEnd: number } {
  const scaleSec = Math.max(1, timestampScaleNs) / 1e9;
  const clusters: ExtractedWebmCluster[] = [];
  let pos = 0;
  const limit = bytes.byteLength;

  // Skip leading EBML / Segment headers if present
  if (looksLikeWebmHeader(bytes)) {
    const ebmlHdr = readEbmlElementHeader(bytes, 0, limit);
    if (!ebmlHdr || ebmlHdr.isUnknownSize || ebmlHdr.endOffset > limit) {
      return { clusters: [], consumedEnd: 0 };
    }
    pos = ebmlHdr.endOffset;
    const segHdr = readEbmlElementHeader(bytes, pos, limit);
    if (!segHdr || segHdr.id !== EBML_ID_SEGMENT) {
      return { clusters: [], consumedEnd: pos };
    }
    pos = segHdr.dataOffset;
  } else {
    // Also handle a standalone Segment header at start
    const firstHdr = readEbmlElementHeader(bytes, 0, limit);
    if (firstHdr?.id === EBML_ID_SEGMENT) {
      pos = firstHdr.dataOffset;
    }
  }

  let consumedEnd = pos;
  while (pos < limit) {
    const elem = readEbmlElementHeader(bytes, pos, limit);
    if (!elem) break;

    if (elem.id === EBML_ID_CLUSTER) {
      if (elem.isUnknownSize) {
        const nextBoundary = findNextTopBoundary(bytes, elem.dataOffset, limit);
        if (nextBoundary === -1) {
          if (!isStreamComplete) {
            break;
          }
          const slice = bytes.slice(elem.offset, limit);
          const tsInfo = readClusterTimestampInfo(slice);
          const ticks = tsInfo?.ticks ?? 0;
          clusters.push({
            startSec: ticks * scaleSec,
            timestampTicks: ticks,
            bytes: slice,
          });
          consumedEnd = limit;
          break;
        }
        const slice = bytes.slice(elem.offset, nextBoundary);
        const tsInfo = readClusterTimestampInfo(slice);
        const ticks = tsInfo?.ticks ?? 0;
        clusters.push({
          startSec: ticks * scaleSec,
          timestampTicks: ticks,
          bytes: slice,
        });
        pos = nextBoundary;
        consumedEnd = nextBoundary;
        continue;
      }

      if (elem.endOffset > limit) {
        // Incomplete cluster still streaming in across chunks
        break;
      }

      const slice = bytes.slice(elem.offset, elem.endOffset);
      const tsInfo = readClusterTimestampInfo(slice);
      const ticks = tsInfo?.ticks ?? 0;
      clusters.push({
        startSec: ticks * scaleSec,
        timestampTicks: ticks,
        bytes: slice,
      });
      pos = elem.endOffset;
      consumedEnd = elem.endOffset;
      continue;
    }

    if (elem.isUnknownSize || elem.endOffset > limit) {
      break;
    }
    pos = elem.endOffset;
    consumedEnd = elem.endOffset;
  }

  return { clusters, consumedEnd };
}

/**
 * Assemble a clean WebM init segment + one or more `Cluster` slices into a standalone
 * decode-ready WebM ArrayBuffer, rebasing Cluster timestamps to start at 0 in-place so
 * `OfflineAudioContext.decodeAudioData()` decodes arbitrary mid-video slices cleanly with
 * zero leading silence or timestamp drift.
 */
export function assembleWebmClusters(
  initSegment: Uint8Array,
  clusters: Array<{ bytes: Uint8Array; startSec: number }>,
  timestampScaleNs = DEFAULT_TIMESTAMP_SCALE_NS
): { buffer: ArrayBuffer; decodeStartSec: number } | null {
  if (initSegment.byteLength === 0 || clusters.length === 0) return null;

  let totalLen = initSegment.byteLength;
  for (const c of clusters) {
    totalLen += c.bytes.byteLength;
  }

  const out = new Uint8Array(totalLen);
  out.set(initSegment, 0);

  let baseTicks: number | null = null;
  let decodeStartSec = clusters[0].startSec;
  const scaleSec = Math.max(1, timestampScaleNs) / 1e9;

  let offset = initSegment.byteLength;
  for (const c of clusters) {
    out.set(c.bytes, offset);
    const tsInfo = readClusterTimestampInfo(out, offset, offset + c.bytes.byteLength);
    if (tsInfo && tsInfo.valueSize > 0) {
      if (baseTicks === null) {
        baseTicks = tsInfo.ticks;
        decodeStartSec = baseTicks * scaleSec;
      }
      if (baseTicks > 0) {
        const rebased = Math.max(0, tsInfo.ticks - baseTicks);
        writeEbmlUintBigEndian(out, tsInfo.valueOffset, tsInfo.valueSize, rebased);
      }
    }
    offset += c.bytes.byteLength;
  }

  return { buffer: out.buffer, decodeStartSec };
}

/**
 * Slice a complete WebM audio ArrayBuffer into ~`batchDurationSec` decode-ready batches
 * (with ±`overlapClusters` overlap context and rebased timestamps), analogous to
 * `sliceFmp4ForDecoding()` for ISO BMFF fMP4.
 */
export function sliceWebmForDecoding(
  buffer: ArrayBuffer,
  batchDurationSec = 60,
  overlapClusters = 1
): Fmp4Batch[] {
  const bytes = new Uint8Array(buffer);
  const info = inspectWebmTracks(buffer);
  if (!info.isWebm || !info.initSegment) {
    return [
      {
        buffer,
        startSec: 0,
        estimatedDurationSec: 0,
        decodeStartSec: 0,
        keepStartSec: 0,
        keepEndSec: Infinity,
      },
    ];
  }

  const { clusters } = extractWebmClusters(bytes, info.timestampScaleNs, true);
  if (clusters.length === 0) {
    return [
      {
        buffer,
        startSec: 0,
        estimatedDurationSec: info.durationSec,
        decodeStartSec: 0,
        keepStartSec: 0,
        keepEndSec: Infinity,
      },
    ];
  }

  const pad = Math.max(0, Math.floor(overlapClusters));
  const batches: Fmp4Batch[] = [];
  let batchStartIdx = 0;

  while (batchStartIdx < clusters.length) {
    const batchStartSec = clusters[batchStartIdx].startSec;
    let batchEndIdx = batchStartIdx;

    while (batchEndIdx + 1 < clusters.length) {
      const nextStartSec = clusters[batchEndIdx + 1].startSec;
      if (nextStartSec - batchStartSec >= batchDurationSec) {
        break;
      }
      batchEndIdx++;
    }

    const padStartIdx = Math.max(0, batchStartIdx - pad);
    const padEndIdx = Math.min(clusters.length - 1, batchEndIdx + pad);

    const selected = clusters.slice(padStartIdx, padEndIdx + 1);
    const assembled = assembleWebmClusters(info.initSegment, selected, info.timestampScaleNs);
    if (assembled) {
      const hasNext = batchEndIdx + 1 < clusters.length;
      const nextBatchStartSec = hasNext
        ? clusters[batchEndIdx + 1].startSec
        : Math.max(batchStartSec, info.durationSec);

      batches.push({
        buffer: assembled.buffer,
        startSec: batchStartSec,
        estimatedDurationSec: Math.max(0, nextBatchStartSec - batchStartSec),
        decodeStartSec: assembled.decodeStartSec,
        keepStartSec: batchStartSec,
        keepEndSec: hasNext ? nextBatchStartSec : Infinity,
      });
    }

    batchStartIdx = batchEndIdx + 1;
  }

  return batches;
}
