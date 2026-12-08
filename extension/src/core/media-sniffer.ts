/**
 * Generic media sniffer & MSE audio buffer assembler.
 *
 * Aggregates passively observed audio network URLs and MSE SourceBuffer chunks,
 * performs streaming ISO BMFF box reassembly, correlates network streams with
 * MSE audio chunk byte sizes to prioritize audio tracks over video-only tracks,
 * groups multi-CDN mirrors per track, and computes stable platform-neutral
 * media fingerprints.
 */

import { parseContentRangeHeader, parseRequestRangeHeader } from "./prefetch-guesser";
import {
  findMediaTimescale,
  readMoofBaseDecodeTime,
  readTopLevelBoxes,
} from "./wav";
import {
  assembleWebmClusters,
  extractWebmClusters,
  inspectWebmTracks,
  looksLikeWebm,
  looksLikeWebmCluster,
  looksLikeWebmHeader,
} from "./webm";

export interface ObservedAudioStream {
  url: string;
  contentType: string;
  requestRange: string;
  contentRange: string;
  contentLength: number;
  acceptRanges: string;
  status: number;
  observedAt: number;
  requestStartedAt?: number;
}

export type StreamTrackVerdict = "unknown" | "audio" | "muxed" | "video_only";

export interface RankedAudioCandidate {
  signature: string;
  /** Primary mirror URL (preferring the healthiest, freshest observed CDN mirror, stripped of transient range params). */
  url: string;
  /** All observed mirror URLs for this track in priority order. */
  mirrorUrls: string[];
  /** Known total resource size in bytes (0 if unknown). */
  totalBytes: number;
  /** Whether the origin uses `?range=start-end` URL query parameters instead of HTTP `Range` headers. */
  usesQueryRange: boolean;
  /** Heuristic priority score (higher = more likely to be the audio stream). */
  score: number;
  /** Verified track kind after container header inspection. */
  verdict: StreamTrackVerdict;
  /** Number of distinct request chunk lengths matching captured MSE audio chunks. */
  mseSizeMatches: number;
  /** Latest observed stream entry. */
  latestStream: ObservedAudioStream;
}

export interface CapturedMseFragment {
  startSec: number;
  bytes: Uint8Array;
}

export type MseContainerFormat = "fmp4" | "webm" | "unknown";

export interface MseAudioTrackBuffer {
  sourceBufferId: number;
  mimeType: string;
  containerFormat: MseContainerFormat;
  initSegment: Uint8Array | null;
  timescale: number;
  timestampScaleNs: number;
  fragments: CapturedMseFragment[];
  rawChunks: Uint8Array[];
  /** Leftover partial container box/cluster bytes carried across streaming appendBuffer calls. */
  pendingBytes?: Uint8Array;
  totalBytes: number;
  updatedAt: number;
}

const MAX_TRACK_BYTES = 40 * 1024 * 1024; // 40 MB rolling memory bound per MSE audio track
const MAX_PENDING_BOX_BYTES = 4 * 1024 * 1024;

const KNOWN_ISOBMFF_BOXES = new Set([
  "ftyp",
  "styp",
  "moov",
  "sidx",
  "moof",
  "mdat",
  "free",
  "skip",
  "emsg",
  "prft",
  "pdin",
  "uuid",
  "meta",
  "mfra",
  "ssix",
]);

const TRACKING_QUERY_PARAMS = new Set([
  "utm_source",
  "utm_medium",
  "utm_campaign",
  "utm_term",
  "utm_content",
  "fbclid",
  "gclid",
  "si",
  "pp",
  "feature",
  "t",
  "time_continue",
  "ref",
  "ref_src",
  "lc",
  "ab_channel",
  "start_radio",
  "rv",
  "source_ve_path",
  "embeds_referring_euri",
  "themerefresh",
  "bpctr",
  "has_verified",
  "rco",
  "app",
]);

const TRANSIENT_MEDIA_RANGE_PARAMS = ["range", "rn", "rbuf", "ump", "sabr"];

const GENERIC_FILENAMES = new Set([
  "videoplayback",
  "media.mp4",
  "media.m4s",
  "audio.mp4",
  "audio.m4s",
  "video.mp4",
  "video.m4s",
  "index.mp4",
  "index.m4s",
  "stream.mp4",
  "stream.m4s",
  "init.mp4",
  "init.m4s",
]);

const EXPLICIT_AUDIO_URL_REGEX =
  /(mime=audio|itag=(139|140|141|249|250|251|256|258|327|328|380|599|600|774)(?:&|$)|\/audio\/|[_\-.]audio[_\-.])/i;

function isTrackingParam(key: string): boolean {
  const lower = key.toLowerCase();
  if (TRACKING_QUERY_PARAMS.has(lower)) return true;
  if (lower.startsWith("utm_")) return true;
  return false;
}

function decodeQueryComponent(raw: string): string {
  const replaced = raw.replace(/\+/g, " ");
  try {
    return decodeURIComponent(replaced);
  } catch {
    return replaced;
  }
}

function encodeQueryComponent(raw: string): string {
  return encodeURIComponent(raw).replace(/%20/g, "+");
}

/**
 * Parse, filter tracking params, and stably sort a URL search string using pure JS.
 * Avoids iterating `URLSearchParams.prototype.entries()`, which throws a cross-compartment
 * `Permission denied` error under Firefox's Xray wrappers in MV3 content scripts.
 */
function canonicalizeFilteredQuery(rawSearch: string): string {
  const body = rawSearch.startsWith("?") ? rawSearch.slice(1) : rawSearch;
  if (!body) return "";
  const pairs: Array<[string, string]> = [];
  for (const part of body.split("&")) {
    if (!part) continue;
    const eqIdx = part.indexOf("=");
    const rawKey = eqIdx === -1 ? part : part.slice(0, eqIdx);
    const rawVal = eqIdx === -1 ? "" : part.slice(eqIdx + 1);
    const key = decodeQueryComponent(rawKey);
    if (!isTrackingParam(key)) {
      pairs.push([key, decodeQueryComponent(rawVal)]);
    }
  }
  pairs.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return pairs.map(([k, v]) => `${encodeQueryComponent(k)}=${encodeQueryComponent(v)}`).join("&");
}

/**
 * Normalize a page URL into a deterministic generic media cache key
 * (strips transient playback timestamps and analytics tracking params).
 */
export function buildGenericMediaKey(
  pageUrl: string,
  sourceUrl?: string,
  durationSec?: number
): string {
  try {
    const u = new URL(pageUrl);
    const qs = canonicalizeFilteredQuery(u.search);
    const canonicalPath = qs ? `${u.pathname}?${qs}` : u.pathname;
    const base = `${u.hostname.toLowerCase()}${canonicalPath}`;

    // If page has a direct non-blob media src on a generic page (e.g. direct MP4/podcast page),
    // include a short FNV-1a hash of the source path so distinct videos on the same URL don't collide.
    if (sourceUrl && !sourceUrl.startsWith("blob:") && !sourceUrl.startsWith("data:")) {
      const srcHash = fnv1aHex(stripDynamicAuthParams(sourceUrl));
      return `${base}#src=${srcHash}`;
    }
    if (typeof durationSec === "number" && Number.isFinite(durationSec) && durationSec > 5) {
      return `${base}#d=${Math.round(durationSec)}`;
    }
    return base;
  } catch {
    return fnv1aHex(`${pageUrl}|${sourceUrl ?? ""}`);
  }
}

/**
 * Normalize a page URL without duration suffix (used to detect whether a duration
 * refinement belongs to the same page/media rather than an SPA navigation).
 */
export function buildCanonicalPageBase(pageUrl: string): string {
  return buildGenericMediaKey(pageUrl, undefined, 0);
}

export function stripDynamicAuthParams(rawUrl: string): string {
  try {
    const u = new URL(rawUrl);
    return `${u.origin}${u.pathname}`;
  } catch {
    return rawUrl;
  }
}

/**
 * Returns true if the URL uses `?range=start-end` query parameters for byte-range delivery
 * (common on CORS-safelisted DASH CDNs such as googlevideo.com).
 */
export function usesQueryRangeProtocol(rawUrl: string): boolean {
  try {
    const u = new URL(rawUrl);
    const r = u.searchParams.get("range");
    return Boolean(r && /^\d+-\d*$/.test(r.trim()));
  } catch {
    return false;
  }
}

/**
 * Strip transient playback/chunk query parameters (`range`, `rn`, `rbuf`, `ump`, `sabr`)
 * while preserving signed token and resource identity parameters.
 */
export function stripTransientMediaQueryParams(rawUrl: string): string {
  try {
    const u = new URL(rawUrl);
    let mutated = false;
    for (const key of TRANSIENT_MEDIA_RANGE_PARAMS) {
      if (u.searchParams.has(key)) {
        u.searchParams.delete(key);
        mutated = true;
      }
    }
    return mutated ? u.href : rawUrl;
  } catch {
    return rawUrl;
  }
}

/**
 * Prepare a media request URL and optional HTTP `Range` header.
 *
 * Always strips any stale `?range=`/`rn`/`rbuf` from observed player URLs. When the origin
 * uses query-range delivery (`preferQueryRange === true`), encodes `bytes=start-end` directly
 * as `?range=start-end` so the fetch stays a CORS-safelisted simple GET (zero OPTIONS preflight).
 */
export function applyRangeToMediaUrl(
  rawUrl: string,
  rangeHeader?: string,
  preferQueryRange = false
): { url: string; rangeHeader?: string } {
  const cleanUrl = stripTransientMediaQueryParams(rawUrl);
  if (!rangeHeader) {
    return { url: cleanUrl, rangeHeader: undefined };
  }
  const shouldUseQueryRange = preferQueryRange || usesQueryRangeProtocol(rawUrl);
  if (shouldUseQueryRange) {
    const parsed = parseRequestRangeHeader(rangeHeader);
    if (parsed) {
      try {
        const u = new URL(cleanUrl);
        const rangeVal =
          parsed.end !== null ? `${parsed.start}-${parsed.end}` : `${parsed.start}-`;
        u.searchParams.set("range", rangeVal);
        return { url: u.href, rangeHeader: undefined };
      } catch {
        // Fall through to standard HTTP Range header
      }
    }
  }
  return { url: cleanUrl, rangeHeader };
}

export function fnv1aHex(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

/**
 * Derive a track signature that groups identical media tracks mirrored across multiple CDN hosts
 * while keeping distinct audio/video tracks and distinct sequential segments separate.
 */
export function deriveTrackSignature(rawUrl: string): string {
  try {
    const u = new URL(rawUrl);
    const segments = u.pathname.split("/").filter(Boolean);
    const basename = segments.length > 0 ? segments[segments.length - 1].toLowerCase() : "";
    const isSequentialChunkName =
      /(?:seg|segment|chunk|frag|fragment|part)[-_.]?\d+\.[a-z0-9]{2,5}$/i.test(basename) ||
      /^\d{1,7}\.[a-z0-9]{2,5}$/i.test(basename);

    // Distinctive media asset filename (e.g. `dash-audio-128k.m4s`, `track-audio-128k.mp4`)
    // is mirrored identically across CDN hosts — group mirrors together!
    if (
      basename.length >= 10 &&
      /\.[a-z0-9]{2,5}$/i.test(basename) &&
      !GENERIC_FILENAMES.has(basename) &&
      !isSequentialChunkName
    ) {
      return `file:${basename}`;
    }

    const itag = u.searchParams.get("itag");
    const mime = u.searchParams.get("mime");
    if (itag || mime) {
      // Include stable asset identity params (id / lmt / clen) so distinct videos on shared
      // `/videoplayback` paths NEVER collide during SPA navigation while mirrors of the same
      // video across CDN edge hosts still group together cleanly.
      const idParam = u.searchParams.get("id") ?? "";
      const lmtParam = u.searchParams.get("lmt") ?? "";
      const clenParam = u.searchParams.get("clen") ?? "";
      const assetParts = [
        idParam ? `id=${idParam}` : "",
        lmtParam ? `lmt=${lmtParam}` : "",
        clenParam ? `clen=${clenParam}` : "",
      ].filter(Boolean);
      const assetSuffix = assetParts.length > 0 ? `|${assetParts.join("|")}` : "";
      return `path:${u.pathname}|itag=${itag ?? ""}|mime=${mime ?? ""}${assetSuffix}`;
    }

    return `url:${u.origin}${u.pathname}`;
  } catch {
    return `raw:${rawUrl}`;
  }
}

function computeObservedChunkLength(stream: ObservedAudioStream): number {
  if (stream.contentRange) {
    const parsed = parseContentRangeHeader(stream.contentRange);
    if (parsed && parsed.end >= parsed.start) {
      return parsed.end - parsed.start + 1;
    }
  }
  if (stream.requestRange) {
    const parsed = parseRequestRangeHeader(stream.requestRange);
    if (parsed && parsed.end !== null && parsed.end >= parsed.start) {
      return parsed.end - parsed.start + 1;
    }
  }
  return stream.contentLength > 0 ? stream.contentLength : 0;
}

function extractTotalBytes(stream: ObservedAudioStream): number {
  if (stream.contentRange) {
    const parsed = parseContentRangeHeader(stream.contentRange);
    if (parsed?.total && parsed.total > 0) {
      return parsed.total;
    }
  }
  try {
    const u = new URL(stream.url);
    const clenRaw = u.searchParams.get("clen");
    if (clenRaw && /^\d+$/.test(clenRaw)) {
      const clen = Number.parseInt(clenRaw, 10);
      if (Number.isFinite(clen) && clen > 0) {
        return clen;
      }
    }
  } catch {
    // Ignore malformed URLs
  }
  if (
    stream.status === 200 &&
    stream.contentLength > 0 &&
    !stream.requestRange &&
    !usesQueryRangeProtocol(stream.url)
  ) {
    return stream.contentLength;
  }
  return 0;
}

function peekBoxType(bytes: Uint8Array, offset = 0): string {
  if (offset + 8 > bytes.byteLength) return "";
  return String.fromCharCode(
    bytes[offset + 4],
    bytes[offset + 5],
    bytes[offset + 6],
    bytes[offset + 7]
  );
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function appendMseFragmentRolling(
  track: MseAudioTrackBuffer,
  startSec: number,
  bytes: Uint8Array
): boolean {
  if (bytes.byteLength > MAX_TRACK_BYTES) return false;

  const existingIdx = track.fragments.findIndex((f) => Math.abs(f.startSec - startSec) < 0.05);
  if (existingIdx >= 0) {
    const existing = track.fragments[existingIdx];
    if (bytesEqual(existing.bytes, bytes)) {
      return false;
    }
    track.totalBytes = Math.max(0, track.totalBytes - existing.bytes.byteLength);
    track.fragments.splice(existingIdx, 1);
  }

  // Truly rolling memory bound: evict oldest fragments when full so long or high-bitrate
  // (e.g. lossless FLAC) streams never stop accepting incoming MSE fragments mid-video.
  while (track.fragments.length > 0 && track.totalBytes + bytes.byteLength > MAX_TRACK_BYTES) {
    const evicted = track.fragments.shift()!;
    track.totalBytes = Math.max(0, track.totalBytes - evicted.bytes.byteLength);
  }

  track.fragments.push({ startSec, bytes });
  track.totalBytes += bytes.byteLength;
  return true;
}

function ingestMseWebmChunk(
  track: MseAudioTrackBuffer,
  chunkBytes: Uint8Array
): { addedFragments: number; hasInit: boolean } {
  track.containerFormat = "webm";

  let work = chunkBytes;
  if (track.pendingBytes && track.pendingBytes.byteLength > 0) {
    const combined = new Uint8Array(track.pendingBytes.byteLength + chunkBytes.byteLength);
    combined.set(track.pendingBytes, 0);
    combined.set(chunkBytes, track.pendingBytes.byteLength);
    // If a seek started a brand-new WebM header or Cluster cleanly at chunk start while pendingBytes
    // was stale/unparseable, resync onto chunkBytes so seeking never corrupts subsequent clusters.
    if (
      track.initSegment !== null &&
      !looksLikeWebmHeader(combined) &&
      !looksLikeWebmCluster(combined) &&
      (looksLikeWebmHeader(chunkBytes) || looksLikeWebmCluster(chunkBytes))
    ) {
      track.pendingBytes = new Uint8Array(0);
      work = chunkBytes;
    } else {
      work = combined;
    }
  }

  // Extract or refresh clean WebM init segment (EBML + unknown-size Segment + Info + Tracks)
  if (looksLikeWebmHeader(work)) {
    const buf = work.buffer.slice(work.byteOffset, work.byteOffset + work.byteLength) as ArrayBuffer;
    const info = inspectWebmTracks(buf);
    if (info.initSegment) {
      if (track.initSegment !== null && !bytesEqual(track.initSegment, info.initSegment)) {
        track.fragments = [];
        track.totalBytes = 0;
        track.pendingBytes = new Uint8Array(0);
      }
      track.initSegment = info.initSegment;
      track.timestampScaleNs = info.timestampScaleNs;
    } else {
      // Init header spans across multiple appendBuffer chunks — keep buffering until Info+Tracks complete
      if (work.byteLength <= MAX_PENDING_BOX_BYTES) {
        track.pendingBytes = work.slice();
      } else {
        track.pendingBytes = new Uint8Array(0);
      }
      return { addedFragments: 0, hasInit: track.initSegment !== null };
    }
  }

  const { clusters, consumedEnd } = extractWebmClusters(work, track.timestampScaleNs, false);
  let added = 0;
  for (const c of clusters) {
    if (appendMseFragmentRolling(track, c.startSec, c.bytes)) {
      added++;
    }
  }

  const remainingLen = work.byteLength - consumedEnd;
  if (remainingLen > 0 && remainingLen <= MAX_PENDING_BOX_BYTES) {
    track.pendingBytes = work.slice(consumedEnd);
  } else {
    track.pendingBytes = new Uint8Array(0);
  }

  if (added > 0) {
    track.fragments.sort((a, b) => a.startSec - b.startSec);
  }

  return { addedFragments: added, hasInit: track.initSegment !== null };
}

/**
 * Inspect an appended MSE audio buffer and classify it as ISO BMFF (`ftyp`+`moov` / `moof`+`mdat`)
 * or WebM/EBML (`EBML`+`Info`+`Tracks` / `Cluster`).
 * Supports streaming reassembly when `appendBuffer` splits boxes or clusters across arbitrary chunks.
 */
export function ingestMseAudioChunk(
  track: MseAudioTrackBuffer,
  chunkBytes: Uint8Array
): { addedFragments: number; hasInit: boolean } {
  track.updatedAt = Date.now();
  const mimeLower = track.mimeType.toLowerCase();

  const isWebm =
    track.containerFormat === "webm" ||
    mimeLower.includes("webm") ||
    mimeLower.includes("opus") ||
    mimeLower.includes("matroska") ||
    (track.containerFormat === "unknown" && looksLikeWebm(chunkBytes));

  if (isWebm) {
    return ingestMseWebmChunk(track, chunkBytes);
  }

  const isFmp4 =
    track.containerFormat === "fmp4" ||
    mimeLower.includes("mp4") ||
    mimeLower.includes("m4a") ||
    looksLikeIsoBmff(chunkBytes) ||
    Boolean(track.pendingBytes && track.pendingBytes.byteLength > 0);

  if (!isFmp4) {
    if (track.totalBytes + chunkBytes.byteLength <= MAX_TRACK_BYTES) {
      track.rawChunks.push(chunkBytes);
      track.totalBytes += chunkBytes.byteLength;
    }
    return { addedFragments: 0, hasInit: track.rawChunks.length > 0 };
  }

  track.containerFormat = "fmp4";

  let work = chunkBytes;
  if (track.pendingBytes && track.pendingBytes.byteLength > 0) {
    // If a seek started a brand-new box cleanly at chunk start while pendingBytes was stale,
    // verify whether combining pendingBytes + chunkBytes parses cleanly; otherwise resync on chunkBytes.
    const combined = new Uint8Array(track.pendingBytes.byteLength + chunkBytes.byteLength);
    combined.set(track.pendingBytes, 0);
    combined.set(chunkBytes, track.pendingBytes.byteLength);
    const combType = peekBoxType(combined, 0);
    if (KNOWN_ISOBMFF_BOXES.has(combType)) {
      work = combined;
    } else if (KNOWN_ISOBMFF_BOXES.has(peekBoxType(chunkBytes, 0))) {
      track.pendingBytes = new Uint8Array(0);
      work = chunkBytes;
    } else {
      work = combined;
    }
  }

  const view = new DataView(work.buffer, work.byteOffset, work.byteLength);
  const boxes = readTopLevelBoxes(view, 0, work.byteLength);

  if (boxes.length === 0) {
    // Could be a large box still streaming in across multiple chunks
    if (KNOWN_ISOBMFF_BOXES.has(peekBoxType(work, 0)) && work.byteLength <= MAX_PENDING_BOX_BYTES) {
      track.pendingBytes = work.slice();
    } else {
      track.pendingBytes = new Uint8Array(0);
    }
    return { addedFragments: 0, hasInit: track.initSegment !== null };
  }

  const ftyp = boxes.find((b) => b.type === "ftyp");
  const moov = boxes.find((b) => b.type === "moov");
  if (moov) {
    const initParts: Uint8Array[] = [];
    if (ftyp) {
      initParts.push(work.subarray(ftyp.offset, ftyp.offset + ftyp.size));
    }
    initParts.push(work.subarray(moov.offset, moov.offset + moov.size));
    const totalInit = initParts.reduce((a, p) => a + p.byteLength, 0);
    const mergedInit = new Uint8Array(totalInit);
    let pos = 0;
    for (const p of initParts) {
      mergedInit.set(p, pos);
      pos += p.byteLength;
    }
    const prevInit = track.initSegment;
    let initChanged = false;
    if (prevInit !== null) {
      if (prevInit.byteLength !== mergedInit.byteLength) {
        initChanged = true;
      } else {
        for (let k = 0; k < mergedInit.byteLength; k++) {
          if (prevInit[k] !== mergedInit[k]) {
            initChanged = true;
            break;
          }
        }
      }
    }
    if (initChanged) {
      // A different moov on the same SourceBuffer signals a new stream or quality/codec switch;
      // drop old fragments so timestamp deduplication never discards new stream audio.
      track.fragments = [];
      track.totalBytes = 0;
      track.pendingBytes = new Uint8Array(0);
    }
    track.initSegment = mergedInit;
    track.timescale = findMediaTimescale(view, moov);
  }

  let added = 0;
  let consumedEnd = boxes[boxes.length - 1].offset + boxes[boxes.length - 1].size;

  for (let i = 0; i < boxes.length - 1; i++) {
    if (boxes[i].type === "moof" && boxes[i + 1].type === "mdat") {
      const tfdt = readMoofBaseDecodeTime(view, boxes[i]);
      const startSec = tfdt !== null ? tfdt / Math.max(1, track.timescale) : 0;
      const fragSlice = work.slice(
        boxes[i].offset,
        boxes[i + 1].offset + boxes[i + 1].size
      );

      // Deduplicate fragments by timestamp (within 50ms) with rolling memory eviction
      if (appendMseFragmentRolling(track, startSec, fragSlice)) {
        added++;
      }
    }
  }

  // If the last complete box was an unpaired `moof` (its `mdat` is still arriving),
  // keep from that `moof` onward in `pendingBytes` so the next chunk completes the pair!
  const lastBox = boxes[boxes.length - 1];
  if (lastBox.type === "moof") {
    consumedEnd = lastBox.offset;
  }

  const remainingLen = work.byteLength - consumedEnd;
  if (remainingLen > 0 && remainingLen <= MAX_PENDING_BOX_BYTES) {
    track.pendingBytes = work.slice(consumedEnd);
  } else {
    track.pendingBytes = new Uint8Array(0);
  }

  if (added > 0) {
    track.fragments.sort((a, b) => a.startSec - b.startSec);
  }

  return { addedFragments: added, hasInit: track.initSegment !== null };
}

export function looksLikeIsoBmff(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 8) return false;
  const tag = String.fromCharCode(bytes[4], bytes[5], bytes[6], bytes[7]);
  return tag === "ftyp" || tag === "moov" || tag === "moof" || tag === "sidx" || tag === "styp";
}

/**
 * Assemble a contiguous fMP4 byte buffer from an MSE track's init segment + selected fragments.
 */
export function assembleMseFmp4Window(
  track: MseAudioTrackBuffer,
  fragments: CapturedMseFragment[]
): ArrayBuffer | null {
  if (!track.initSegment || fragments.length === 0) return null;
  let total = track.initSegment.byteLength;
  for (const f of fragments) {
    total += f.bytes.byteLength;
  }
  const out = new Uint8Array(total);
  out.set(track.initSegment, 0);
  let offset = track.initSegment.byteLength;
  for (const f of fragments) {
    out.set(f.bytes, offset);
    offset += f.bytes.byteLength;
  }
  return out.buffer;
}

/**
 * Assemble a decode-ready container buffer (fMP4 or WebM with timestamps rebased to 0)
 * from an MSE track's init segment + selected contiguous fragments.
 */
export function assembleMseAudioWindow(
  track: MseAudioTrackBuffer,
  fragments: CapturedMseFragment[]
): { buffer: ArrayBuffer; decodeStartSec: number; format: MseContainerFormat } | null {
  if (!track.initSegment || fragments.length === 0) return null;
  if (track.containerFormat === "webm") {
    const assembled = assembleWebmClusters(track.initSegment, fragments, track.timestampScaleNs);
    if (!assembled) return null;
    return {
      buffer: assembled.buffer,
      decodeStartSec: assembled.decodeStartSec,
      format: "webm",
    };
  }
  const buf = assembleMseFmp4Window(track, fragments);
  if (!buf) return null;
  return {
    buffer: buf,
    decodeStartSec: fragments[0].startSec,
    format: track.containerFormat,
  };
}

interface TrackGroupState {
  signature: string;
  verdict: StreamTrackVerdict;
  totalBytes: number;
  usesQueryRange: boolean;
  hasExplicitAudioMime: boolean;
  hasExplicitAudioUrlHint: boolean;
  firstObservedAt: number;
  observedChunkLengths: Set<number>;
  /** Mirror map keyed by origin+pathname -> latest clean URL + metadata. */
  mirrors: Map<
    string,
    {
      url: string;
      observedAt: number;
      hasContentRange: boolean;
      failedAt: number;
    }
  >;
  latestStream: ObservedAudioStream;
}

/**
 * Maintains observed network media streams and MSE audio tracks for the current page,
 * ranking audio candidates over video-only streams using standard HTTP + MSE signals.
 */
export class GenericMediaSniffer {
  private readonly observedStreams: ObservedAudioStream[] = [];
  private readonly trackGroups = new Map<string, TrackGroupState>();
  private readonly mseTracks = new Map<number, MseAudioTrackBuffer>();
  private readonly mseObservedChunkSizes = new Set<number>();
  private readonly maxStreams = 160;

  public reset(): void {
    this.observedStreams.length = 0;
    this.trackGroups.clear();
    this.mseTracks.clear();
    this.mseObservedChunkSizes.clear();
  }

  public recordNetworkAudio(stream: ObservedAudioStream): {
    signature: string;
    isNewGroup: boolean;
    isNewMirror: boolean;
  } {
    this.observedStreams.push(stream);
    if (this.observedStreams.length > this.maxStreams) {
      this.observedStreams.shift();
    }

    const signature = deriveTrackSignature(stream.url);
    const mirrorKey = stripDynamicAuthParams(stream.url);
    const queryRange = usesQueryRangeProtocol(stream.url);
    const cleanUrl = queryRange ? stripTransientMediaQueryParams(stream.url) : stream.url;
    const totalBytes = extractTotalBytes(stream);
    const chunkLen = computeObservedChunkLength(stream);
    const isAudioMime = stream.contentType.toLowerCase().startsWith("audio/");
    const isAudioHint = EXPLICIT_AUDIO_URL_REGEX.test(stream.url);

    let group = this.trackGroups.get(signature);
    let isNewGroup = false;
    if (!group) {
      isNewGroup = true;
      group = {
        signature,
        verdict: "unknown",
        totalBytes,
        usesQueryRange: queryRange,
        hasExplicitAudioMime: isAudioMime,
        hasExplicitAudioUrlHint: isAudioHint,
        firstObservedAt: stream.requestStartedAt ?? stream.observedAt,
        observedChunkLengths: new Set<number>(),
        mirrors: new Map(),
        latestStream: stream,
      };
      this.trackGroups.set(signature, group);
    } else {
      group.latestStream = stream;
      if (totalBytes > 0 && (group.totalBytes === 0 || totalBytes > group.totalBytes)) {
        group.totalBytes = totalBytes;
      }
      if (queryRange) group.usesQueryRange = true;
      if (isAudioMime) group.hasExplicitAudioMime = true;
      if (isAudioHint) group.hasExplicitAudioUrlHint = true;
    }

    if (chunkLen >= 64) {
      group.observedChunkLengths.add(chunkLen);
    }

    const prevMirror = group.mirrors.get(mirrorKey);
    const mirrorUrlChanged = Boolean(prevMirror && prevMirror.url !== cleanUrl);
    const isHealthyObservation = stream.status >= 200 && stream.status < 400;
    const recoveredFromFailure = Boolean(
      prevMirror && prevMirror.failedAt > 0 && isHealthyObservation
    );
    const isNewMirror = !prevMirror || mirrorUrlChanged || recoveredFromFailure;
    group.mirrors.set(mirrorKey, {
      url: cleanUrl,
      observedAt: stream.observedAt,
      hasContentRange: Boolean(stream.contentRange) || Boolean(prevMirror?.hasContentRange),
      failedAt: isHealthyObservation ? 0 : (prevMirror?.failedAt ?? 0),
    });

    return { signature, isNewGroup, isNewMirror };
  }

  public markTrackVerdict(signature: string, verdict: StreamTrackVerdict): void {
    const group = this.trackGroups.get(signature);
    if (group) {
      group.verdict = verdict;
    }
  }

  public markMirrorFailed(signature: string, url: string, nowMs = Date.now()): void {
    const group = this.trackGroups.get(signature);
    if (!group) return;
    const mirrorKey = stripDynamicAuthParams(url);
    const m = group.mirrors.get(mirrorKey);
    if (m) {
      m.failedAt = nowMs;
    }
  }

  public getMirrorUrlsForTrack(signature: string): string[] {
    const group = this.trackGroups.get(signature);
    if (!group) return [];
    return this.sortMirrorUrls(group);
  }

  private sortMirrorUrls(group: TrackGroupState): string[] {
    return Array.from(group.mirrors.values())
      .sort((a, b) => {
        // Prefer mirrors that have not failed over failed mirrors
        if ((a.failedAt === 0) !== (b.failedAt === 0)) {
          return a.failedAt === 0 ? -1 : 1;
        }
        // Prefer mirrors that expose Content-Range cleanly
        if (a.hasContentRange !== b.hasContentRange) {
          return a.hasContentRange ? -1 : 1;
        }
        // Otherwise pick the most recently observed mirror (freshest signed URL)
        return b.observedAt - a.observedAt;
      })
      .map((m) => m.url);
  }

  /**
   * Return candidate network stream groups ranked by likelihood of being the primary audio stream.
   * Video-only groups (already verified via container header inspection) are automatically excluded.
   */
  public getRankedAudioCandidates(): RankedAudioCandidate[] {
    const groups = Array.from(this.trackGroups.values()).filter(
      (g) => g.verdict !== "video_only"
    );
    if (groups.length === 0) return [];

    const knownTotals = groups
      .map((g) => g.totalBytes)
      .filter((n) => Number.isFinite(n) && n > 0);
    const minTotal = knownTotals.length > 0 ? Math.min(...knownTotals) : 0;
    const maxTotal = knownTotals.length > 0 ? Math.max(...knownTotals) : 0;

    const ranked: RankedAudioCandidate[] = [];
    for (const group of groups) {
      const mirrorUrls = this.sortMirrorUrls(group);
      if (mirrorUrls.length === 0) continue;

      let mseSizeMatches = 0;
      for (const len of group.observedChunkLengths) {
        if (this.mseObservedChunkSizes.has(len)) {
          mseSizeMatches++;
        }
      }

      let score = 0;
      if (group.verdict === "audio") score += 10000;
      else if (group.verdict === "muxed") score += 450;

      if (group.hasExplicitAudioMime) score += 450;
      if (group.hasExplicitAudioUrlHint) score += 350;

      if (mseSizeMatches >= 2) score += 850;
      else if (mseSizeMatches === 1) score += 600;

      // Audio tracks are dramatically smaller than video tracks for the same duration
      if (group.totalBytes > 0 && maxTotal > minTotal * 1.5) {
        if (group.totalBytes <= minTotal * 1.25) {
          score += 280;
        } else if (group.totalBytes >= minTotal * 2.5) {
          score -= 180;
        }
      }

      ranked.push({
        signature: group.signature,
        url: mirrorUrls[0],
        mirrorUrls,
        totalBytes: group.totalBytes,
        usesQueryRange: group.usesQueryRange,
        score,
        verdict: group.verdict,
        mseSizeMatches,
        latestStream: group.latestStream,
      });
    }

    ranked.sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      if (a.totalBytes > 0 && b.totalBytes > 0 && a.totalBytes !== b.totalBytes) {
        return a.totalBytes - b.totalBytes;
      }
      return b.latestStream.observedAt - a.latestStream.observedAt;
    });

    return ranked;
  }

  public ensureMseTrack(sourceBufferId: number, mimeType: string): MseAudioTrackBuffer {
    let track = this.mseTracks.get(sourceBufferId);
    if (!track) {
      const lower = mimeType.toLowerCase();
      const containerFormat: MseContainerFormat =
        lower.includes("webm") || lower.includes("opus") || lower.includes("matroska")
          ? "webm"
          : lower.includes("mp4") || lower.includes("m4a")
            ? "fmp4"
            : "unknown";
      track = {
        sourceBufferId,
        mimeType,
        containerFormat,
        initSegment: null,
        timescale: 48000,
        timestampScaleNs: 1_000_000,
        fragments: [],
        rawChunks: [],
        pendingBytes: new Uint8Array(0),
        totalBytes: 0,
        updatedAt: Date.now(),
      };
      this.mseTracks.set(sourceBufferId, track);
    }
    return track;
  }

  public recordMseChunk(
    sourceBufferId: number,
    mimeType: string,
    bytes: Uint8Array
  ): { track: MseAudioTrackBuffer; addedFragments: number; hasInit: boolean } {
    if (bytes.byteLength >= 64) {
      this.mseObservedChunkSizes.add(bytes.byteLength);
      if (this.mseObservedChunkSizes.size > 256) {
        const oldest = this.mseObservedChunkSizes.values().next().value;
        if (oldest !== undefined) this.mseObservedChunkSizes.delete(oldest);
      }
    }
    const track = this.ensureMseTrack(sourceBufferId, mimeType);
    const res = ingestMseAudioChunk(track, bytes);
    return { track, ...res };
  }

  public getObservedStreams(): readonly ObservedAudioStream[] {
    return this.observedStreams;
  }

  public getObservedTrackSignatures(): string[] {
    return Array.from(this.trackGroups.keys());
  }

  public getTrackFirstObservedAt(signature: string): number | undefined {
    return this.trackGroups.get(signature)?.firstObservedAt;
  }

  public removeTrackSignatures(signatures: ReadonlySet<string>): void {
    if (signatures.size === 0) return;
    for (const sig of signatures) {
      this.trackGroups.delete(sig);
    }
  }

  public getObservedMseTrackIds(): number[] {
    return Array.from(this.mseTracks.keys());
  }

  public removeMseTracks(ids: ReadonlySet<number>): void {
    if (ids.size === 0) return;
    let removedAny = false;
    for (const id of ids) {
      if (this.mseTracks.delete(id)) {
        removedAny = true;
      }
    }
    if (removedAny) {
      this.mseObservedChunkSizes.clear();
    }
  }

  public clearMseTrackFragments(sourceBufferId: number): void {
    const track = this.mseTracks.get(sourceBufferId);
    if (!track) return;
    track.fragments = [];
    track.rawChunks = [];
    track.pendingBytes = new Uint8Array(0);
    track.totalBytes = 0;
  }

  public clearMseTracks(): void {
    this.mseTracks.clear();
    this.mseObservedChunkSizes.clear();
  }

  public getPrimaryMseTrack(): MseAudioTrackBuffer | null {
    const hasUsableHeader = (t: MseAudioTrackBuffer): boolean =>
      Boolean(t.initSegment || t.rawChunks.length > 0);
    let best: MseAudioTrackBuffer | null = null;
    for (const track of this.mseTracks.values()) {
      if (!best) {
        best = track;
        continue;
      }
      const bestReady = hasUsableHeader(best);
      const curReady = hasUsableHeader(track);
      if (curReady !== bestReady) {
        if (curReady) best = track;
        continue;
      }
      // Prefer the newest initialized audio SourceBuffer (monotonic sourceBufferId) so a freshly
      // loaded SPA video immediately supersedes any lingering fragments from a previous video
      // and never falls back to stale tracks while its first fragment is arriving.
      if (track.sourceBufferId !== best.sourceBufferId) {
        if (track.sourceBufferId > best.sourceBufferId) best = track;
        continue;
      }
      if (track.updatedAt > best.updatedAt) {
        best = track;
      }
    }
    return best;
  }

  /** Remove all MSE tracks except the specified sourceBufferId (e.g. when pruning stale SPA buffers). */
  public retainOnlyMseTrack(sourceBufferId: number): void {
    for (const id of Array.from(this.mseTracks.keys())) {
      if (id !== sourceBufferId) {
        this.mseTracks.delete(id);
      }
    }
  }

  /**
   * Release already-encoded MSE fragments to keep memory bounded while preserving
   * any unencoded fragments plus the 1 immediate left-overlap neighbor for upcoming runs.
   */
  public pruneEncodedMseFragments(
    sourceBufferId: number,
    encodedStartBuckets: ReadonlySet<number>
  ): number {
    const track = this.mseTracks.get(sourceBufferId);
    if (!track || track.fragments.length <= 1) return 0;

    const frags = track.fragments;
    const kept: CapturedMseFragment[] = [];
    let removed = 0;

    for (let i = 0; i < frags.length; i++) {
      const bucket = Math.round(frags[i].startSec * 10);
      const isEncoded = encodedStartBuckets.has(bucket);
      const isLast = i === frags.length - 1;
      const nextIsUnencoded =
        i + 1 < frags.length && !encodedStartBuckets.has(Math.round(frags[i + 1].startSec * 10));

      if (!isEncoded || isLast || nextIsUnencoded) {
        kept.push(frags[i]);
      } else {
        removed++;
      }
    }

    if (removed > 0) {
      track.fragments = kept;
      let bytes = 0;
      for (const f of kept) bytes += f.bytes.byteLength;
      for (const c of track.rawChunks) bytes += c.byteLength;
      track.totalBytes = bytes;
    }
    return removed;
  }
}
