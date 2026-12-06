export const ASR_SAMPLE_RATE = 16000;
export const ASR_MAX_CHUNK_SECONDS = 110;

export interface VadChunkRange {
  startSample: number;
  endSample: number;
  startSec: number;
  endSec: number;
  isSilent: boolean;
}

export interface VadChunkOptions {
  targetSec?: number;
  minSec?: number;
  maxSec?: number;
  silenceRmsThreshold?: number;
}

/**
 * Downmix multi-channel PCM buffers into mono Float32Array for 16kHz feature extraction.
 */
export function downmixToMono(channels: Float32Array[]): Float32Array {
  if (channels.length === 0) return new Float32Array(0);
  if (channels.length === 1) return channels[0];
  const length = channels[0].length;
  const mono = new Float32Array(length);
  const scale = 1 / channels.length;
  for (let i = 0; i < length; i++) {
    let sum = 0;
    for (let c = 0; c < channels.length; c++) {
      sum += channels[c][i];
    }
    mono[i] = sum * scale;
  }
  return mono;
}

/**
 * Encode mono Float32 PCM (-1..1) as a standard 16-bit PCM RIFF/WAVE file.
 */
export function encodeMonoWav16(
  monoPcm: Float32Array,
  sampleRate = ASR_SAMPLE_RATE
): Uint8Array {
  const numSamples = monoPcm.length;
  const dataBytes = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");

  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);

  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, monoPcm[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    view.setInt16(offset, int16, true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}

function writeAscii(view: DataView, offset: number, str: string): void {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

/**
 * Split mono PCM into natural ~18-25s chunks by picking the lowest-energy (silence) valley
 * within each search window, keeping every chunk strictly <= maxSec (<= 110s).
 */
export function findVadChunkBoundaries(
  monoPcm: Float32Array,
  sampleRate = ASR_SAMPLE_RATE,
  options: VadChunkOptions = {}
): VadChunkRange[] {
  const totalSamples = monoPcm.length;
  if (totalSamples === 0) return [];

  const targetSec = options.targetSec ?? 20;
  const minSec = Math.max(4, options.minSec ?? 12);
  const maxSec = Math.min(ASR_MAX_CHUNK_SECONDS, Math.max(targetSec, options.maxSec ?? 28));
  const silenceThreshold = options.silenceRmsThreshold ?? 0.004;

  const frameLen = Math.max(1, Math.floor(sampleRate * 0.05));
  const frameCount = Math.ceil(totalSamples / frameLen);
  const rms = new Float32Array(frameCount);

  for (let f = 0; f < frameCount; f++) {
    const start = f * frameLen;
    const end = Math.min(totalSamples, start + frameLen);
    let sumSq = 0;
    for (let i = start; i < end; i++) {
      const s = monoPcm[i];
      sumSq += s * s;
    }
    rms[f] = Math.sqrt(sumSq / Math.max(1, end - start));
  }

  const chunks: VadChunkRange[] = [];
  let cursorSample = 0;

  while (cursorSample < totalSamples) {
    const remainingSec = (totalSamples - cursorSample) / sampleRate;
    let endSample: number;

    if (remainingSec <= maxSec) {
      endSample = totalSamples;
    } else {
      const searchStartSample = cursorSample + Math.floor(minSec * sampleRate);
      const searchEndSample = Math.min(
        totalSamples,
        cursorSample + Math.floor(maxSec * sampleRate)
      );
      const targetSample = cursorSample + Math.floor(targetSec * sampleRate);

      const fStart = Math.floor(searchStartSample / frameLen);
      const fEnd = Math.min(frameCount - 1, Math.floor(searchEndSample / frameLen));
      const fTarget = Math.floor(targetSample / frameLen);

      let bestFrame = fTarget;
      let bestScore = Infinity;

      for (let f = fStart; f <= fEnd; f++) {
        const distPenalty = Math.abs(f - fTarget) / Math.max(1, fEnd - fStart);
        const score = rms[f] + distPenalty * 0.006;
        if (score < bestScore) {
          bestScore = score;
          bestFrame = f;
        }
      }

      endSample = Math.min(totalSamples, (bestFrame + 1) * frameLen);
      if (endSample <= cursorSample) {
        endSample = Math.min(totalSamples, cursorSample + Math.floor(maxSec * sampleRate));
      }
    }

    const startFrame = Math.floor(cursorSample / frameLen);
    const endFrame = Math.min(frameCount, Math.ceil(endSample / frameLen));
    let maxRms = 0;
    for (let f = startFrame; f < endFrame; f++) {
      if (rms[f] > maxRms) maxRms = rms[f];
    }

    chunks.push({
      startSample: cursorSample,
      endSample,
      startSec: cursorSample / sampleRate,
      endSec: endSample / sampleRate,
      isSilent: maxRms < silenceThreshold,
    });

    cursorSample = endSample;
  }

  return chunks;
}

export interface Fmp4Batch {
  buffer: ArrayBuffer;
  /** Logical start timestamp of the non-overlapping core batch (seconds). */
  startSec: number;
  /** Logical duration of the core batch (seconds). */
  estimatedDurationSec: number;
  /** Actual decoded start timestamp (earlier than startSec when overlapFragments > 0). */
  decodeStartSec: number;
  /** Inclusive core region start timestamp (seconds). */
  keepStartSec: number;
  /** Exclusive core region end timestamp (seconds; Infinity for final batch). */
  keepEndSec: number;
}

export interface Mp4Box {
  type: string;
  offset: number;
  size: number;
  headerSize: number;
}

export function readTopLevelBoxes(view: DataView, start: number, end: number): Mp4Box[] {
  const boxes: Mp4Box[] = [];
  let offset = start;
  while (offset + 8 <= end) {
    let size = view.getUint32(offset, false);
    const type = String.fromCharCode(
      view.getUint8(offset + 4),
      view.getUint8(offset + 5),
      view.getUint8(offset + 6),
      view.getUint8(offset + 7)
    );
    let headerSize = 8;
    if (size === 1) {
      if (offset + 16 > end) break;
      const hi = view.getUint32(offset + 8, false);
      const lo = view.getUint32(offset + 12, false);
      size = hi * 2 ** 32 + lo;
      headerSize = 16;
    } else if (size === 0) {
      size = end - offset;
    }
    if (size < headerSize || offset + size > end) break;
    boxes.push({ type, offset, size, headerSize });
    offset += size;
  }
  return boxes;
}

export function findMediaTimescale(view: DataView, moov: Mp4Box): number {
  const moovEnd = moov.offset + moov.size;
  for (const trak of readTopLevelBoxes(view, moov.offset + moov.headerSize, moovEnd)) {
    if (trak.type !== "trak") continue;
    for (const child of readTopLevelBoxes(
      view,
      trak.offset + trak.headerSize,
      trak.offset + trak.size
    )) {
      if (child.type !== "mdia") continue;
      for (const mdiaChild of readTopLevelBoxes(
        view,
        child.offset + child.headerSize,
        child.offset + child.size
      )) {
        if (mdiaChild.type === "mdhd") {
          const base = mdiaChild.offset + mdiaChild.headerSize;
          const version = view.getUint8(base);
          if (version === 1 && base + 24 <= moovEnd) {
            return view.getUint32(base + 20, false) || 48000;
          }
          if (version === 0 && base + 16 <= moovEnd) {
            return view.getUint32(base + 12, false) || 48000;
          }
        }
      }
    }
  }
  return 48000;
}

export function readMoofBaseDecodeTime(view: DataView, moof: Mp4Box): number | null {
  const moofEnd = moof.offset + moof.size;
  for (const traf of readTopLevelBoxes(view, moof.offset + moof.headerSize, moofEnd)) {
    if (traf.type !== "traf") continue;
    for (const child of readTopLevelBoxes(
      view,
      traf.offset + traf.headerSize,
      traf.offset + traf.size
    )) {
      if (child.type === "tfdt") {
        const base = child.offset + child.headerSize;
        const version = view.getUint8(base);
        if (version === 1 && base + 12 <= moofEnd) {
          const hi = view.getUint32(base + 4, false);
          const lo = view.getUint32(base + 8, false);
          return hi * 2 ** 32 + lo;
        }
        if (version === 0 && base + 8 <= moofEnd) {
          return view.getUint32(base + 4, false);
        }
      }
    }
  }
  return null;
}

export interface IsoBmffInspection {
  hasFtyp: boolean;
  hasMoov: boolean;
  hasAudio: boolean;
  hasVideo: boolean;
  hasSidx: boolean;
  timescale: number;
  /** Clean ftyp + moov init segment bytes (excludes sidx so OfflineAudioContext decodes cleanly). */
  initSegment: Uint8Array | null;
  /** Declared end offset of the first sidx box (even when truncated past buffer end). */
  sidxDeclaredEnd: number | null;
}

/**
 * Inspect standard ISO/IEC 14496-12 (ISO BMFF) top-level boxes in a probe buffer to:
 *  - Distinguish audio tracks (`hdlr` handler_type === "soun") from video-only tracks ("vide")
 *  - Extract a clean `ftyp` + `moov` init segment without trailing `sidx` boxes
 *  - Detect truncated `sidx` boxes whose declared size extends beyond the initial probe range
 */
export function inspectIsoBmffTracks(buffer: ArrayBuffer): IsoBmffInspection {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  const topBoxes = readTopLevelBoxes(view, 0, bytes.byteLength);

  const ftyp = topBoxes.find((b) => b.type === "ftyp");
  const moov = topBoxes.find((b) => b.type === "moov");
  const sidx = topBoxes.find((b) => b.type === "sidx");

  let hasAudio = false;
  let hasVideo = false;
  let audioTimescale = 0;
  let fallbackTimescale = 48000;

  if (moov) {
    const moovEnd = moov.offset + moov.size;
    for (const trak of readTopLevelBoxes(view, moov.offset + moov.headerSize, moovEnd)) {
      if (trak.type !== "trak") continue;
      let trakHandler = "";
      let trakTimescale = 0;

      for (const child of readTopLevelBoxes(
        view,
        trak.offset + trak.headerSize,
        trak.offset + trak.size
      )) {
        if (child.type !== "mdia") continue;
        const mdiaEnd = child.offset + child.size;
        for (const mdiaChild of readTopLevelBoxes(view, child.offset + child.headerSize, mdiaEnd)) {
          if (mdiaChild.type === "hdlr") {
            // FullBox: version(1) + flags(3) + pre_defined(4) + handler_type(4)
            const hPos = mdiaChild.offset + mdiaChild.headerSize + 8;
            if (hPos + 4 <= mdiaEnd) {
              trakHandler = String.fromCharCode(
                view.getUint8(hPos),
                view.getUint8(hPos + 1),
                view.getUint8(hPos + 2),
                view.getUint8(hPos + 3)
              );
            }
          } else if (mdiaChild.type === "mdhd") {
            const base = mdiaChild.offset + mdiaChild.headerSize;
            const version = view.getUint8(base);
            if (version === 1 && base + 24 <= mdiaEnd) {
              trakTimescale = view.getUint32(base + 20, false) || 0;
            } else if (version === 0 && base + 16 <= mdiaEnd) {
              trakTimescale = view.getUint32(base + 12, false) || 0;
            }
          }
        }
      }

      if (trakHandler === "soun") {
        hasAudio = true;
        if (trakTimescale > 0 && audioTimescale === 0) {
          audioTimescale = trakTimescale;
        }
      } else if (trakHandler === "vide") {
        hasVideo = true;
      }
      if (trakTimescale > 0 && fallbackTimescale === 48000) {
        fallbackTimescale = trakTimescale;
      }
    }
  }

  let initSegment: Uint8Array | null = null;
  if (moov) {
    const ftypLen = ftyp ? ftyp.size : 0;
    const merged = new Uint8Array(ftypLen + moov.size);
    if (ftyp) {
      merged.set(bytes.subarray(ftyp.offset, ftyp.offset + ftyp.size), 0);
    }
    merged.set(bytes.subarray(moov.offset, moov.offset + moov.size), ftypLen);
    initSegment = merged;
  }

  // Check for either complete sidx or a truncated sidx header right after the last parsed box
  let sidxDeclaredEnd: number | null = sidx ? sidx.offset + sidx.size : null;
  if (sidxDeclaredEnd === null) {
    const nextOffset =
      topBoxes.length > 0
        ? topBoxes[topBoxes.length - 1].offset + topBoxes[topBoxes.length - 1].size
        : 0;
    if (nextOffset + 8 <= bytes.byteLength) {
      let boxSize = view.getUint32(nextOffset, false);
      const boxType = String.fromCharCode(
        view.getUint8(nextOffset + 4),
        view.getUint8(nextOffset + 5),
        view.getUint8(nextOffset + 6),
        view.getUint8(nextOffset + 7)
      );
      if (boxType === "sidx") {
        if (boxSize === 1 && nextOffset + 16 <= bytes.byteLength) {
          const hi = view.getUint32(nextOffset + 8, false);
          const lo = view.getUint32(nextOffset + 12, false);
          boxSize = hi * 2 ** 32 + lo;
        }
        if (boxSize >= 16 && boxSize <= 2 * 1024 * 1024) {
          sidxDeclaredEnd = nextOffset + boxSize;
        }
      }
    }
  }

  return {
    hasFtyp: Boolean(ftyp),
    hasMoov: Boolean(moov),
    hasAudio,
    hasVideo,
    hasSidx: Boolean(sidx),
    timescale: audioTimescale || fallbackTimescale,
    initSegment,
    sidxDeclaredEnd,
  };
}

/**
 * Read the decode timestamp (seconds) from the first `moof` box starting at `startByteOffset`.
 */
export function readFirstMoofTimestampSec(
  bytes: Uint8Array,
  timescale: number,
  startByteOffset = 0
): number | null {
  if (startByteOffset < 0 || startByteOffset + 8 > bytes.byteLength) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const boxes = readTopLevelBoxes(view, startByteOffset, bytes.byteLength);
  const moof = boxes.find((b) => b.type === "moof");
  if (!moof) return null;
  const tfdt = readMoofBaseDecodeTime(view, moof);
  if (tfdt === null) return null;
  return tfdt / Math.max(1, timescale);
}

/**
 * Slice a standard ISO BMFF fragmented MP4 (DASH fMP4 / .m4s / .mp4) audio stream into
 * decode-ready batches (each prepended with ftyp+moov) so OfflineAudioContext.decodeAudioData()
 * never OOMs on long videos, while preserving exact `tfdt` timestamps and overlap context.
 */
export function sliceFmp4ForDecoding(
  buffer: ArrayBuffer,
  batchDurationSec = 60,
  overlapFragments = 0
): Fmp4Batch[] {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  const topBoxes = readTopLevelBoxes(view, 0, bytes.byteLength);

  const ftyp = topBoxes.find((b) => b.type === "ftyp");
  const moov = topBoxes.find((b) => b.type === "moov");
  if (!ftyp || !moov) {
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

  const timescale = findMediaTimescale(view, moov);
  const fragments: { startOffset: number; endOffset: number; startSec: number }[] = [];

  for (let i = 0; i < topBoxes.length - 1; i++) {
    if (topBoxes[i].type === "moof" && topBoxes[i + 1].type === "mdat") {
      const tfdt = readMoofBaseDecodeTime(view, topBoxes[i]);
      const startSec = tfdt !== null ? tfdt / timescale : 0;
      fragments.push({
        startOffset: topBoxes[i].offset,
        endOffset: topBoxes[i + 1].offset + topBoxes[i + 1].size,
        startSec,
      });
    }
  }

  if (fragments.length === 0) {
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

  const initLen = ftyp.size + moov.size;
  const initBytes = new Uint8Array(initLen);
  initBytes.set(bytes.subarray(ftyp.offset, ftyp.offset + ftyp.size), 0);
  initBytes.set(bytes.subarray(moov.offset, moov.offset + moov.size), ftyp.size);

  const padFrags = Math.max(0, Math.floor(overlapFragments));
  const batches: Fmp4Batch[] = [];
  let batchStartIdx = 0;

  while (batchStartIdx < fragments.length) {
    const batchStartSec = fragments[batchStartIdx].startSec;
    let batchEndIdx = batchStartIdx;

    while (batchEndIdx + 1 < fragments.length) {
      const nextStartSec = fragments[batchEndIdx + 1].startSec;
      if (nextStartSec - batchStartSec >= batchDurationSec) {
        break;
      }
      batchEndIdx++;
    }

    const padStartIdx = Math.max(0, batchStartIdx - padFrags);
    const padEndIdx = Math.min(fragments.length - 1, batchEndIdx + padFrags);

    let payloadBytes = 0;
    for (let i = padStartIdx; i <= padEndIdx; i++) {
      payloadBytes += fragments[i].endOffset - fragments[i].startOffset;
    }

    const out = new Uint8Array(initLen + payloadBytes);
    out.set(initBytes, 0);
    let pos = initLen;
    for (let i = padStartIdx; i <= padEndIdx; i++) {
      const slice = bytes.subarray(fragments[i].startOffset, fragments[i].endOffset);
      out.set(slice, pos);
      pos += slice.byteLength;
    }

    const hasNext = batchEndIdx + 1 < fragments.length;
    const nextBatchStartSec = hasNext ? fragments[batchEndIdx + 1].startSec : batchStartSec;

    batches.push({
      buffer: out.buffer,
      startSec: batchStartSec,
      estimatedDurationSec: Math.max(0, nextBatchStartSec - batchStartSec),
      decodeStartSec: fragments[padStartIdx].startSec,
      keepStartSec: batchStartSec,
      keepEndSec: hasNext ? nextBatchStartSec : Infinity,
    });

    batchStartIdx = batchEndIdx + 1;
  }

  return batches;
}

export function uint8ArrayToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    parts.push(String.fromCharCode(...sub));
  }
  return btoa(parts.join(""));
}

export function base64ToUint8Array(base64: string): Uint8Array {
  const binary = atob(base64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

export function float32ArrayToBase64(arr: Float32Array): string {
  return uint8ArrayToBase64(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
}

export function base64ToFloat32Array(base64: string): Float32Array {
  const bytes = base64ToUint8Array(base64);
  const usable = bytes.byteLength - (bytes.byteLength % 4);
  const buf = new ArrayBuffer(usable);
  new Uint8Array(buf).set(bytes.subarray(0, usable));
  return new Float32Array(buf);
}
