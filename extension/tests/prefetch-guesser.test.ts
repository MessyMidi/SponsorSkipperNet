import { describe, expect, it } from "vitest";
import {
  detectSequentialUrlPattern,
  guessNextSegmentUrls,
  parseContentRangeHeader,
  parseRequestRangeHeader,
  parseSidxBox,
  planByteRangeExtrapolation,
  planSidxPrefetchBatches,
  SpeculativeBackoffController,
} from "../src/core/prefetch-guesser";

function buildBox(type: string, payload: Uint8Array): Uint8Array {
  const out = new Uint8Array(8 + payload.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, out.length, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(payload, 8);
  return out;
}

function buildSyntheticSidxBuffer(options: {
  version: 0 | 1;
  timescale: number;
  earliestPresentationTime: number;
  firstOffset: number;
  entries: Array<{ size: number; duration: number; refType?: number }>;
}): ArrayBuffer {
  const { version, timescale, earliestPresentationTime, firstOffset, entries } = options;
  const headerPayloadLen = version === 0 ? 24 : 32;
  const payload = new Uint8Array(headerPayloadLen + entries.length * 12);
  const view = new DataView(payload.buffer);
  let pos = 0;
  view.setUint8(pos, version);
  pos += 4; // version + flags
  view.setUint32(pos, 1, false); // reference_ID
  pos += 4;
  view.setUint32(pos, timescale, false);
  pos += 4;

  if (version === 0) {
    view.setUint32(pos, earliestPresentationTime, false);
    pos += 4;
    view.setUint32(pos, firstOffset, false);
    pos += 4;
  } else {
    view.setUint32(pos, Math.floor(earliestPresentationTime / 2 ** 32), false);
    view.setUint32(pos + 4, earliestPresentationTime >>> 0, false);
    pos += 8;
    view.setUint32(pos, Math.floor(firstOffset / 2 ** 32), false);
    view.setUint32(pos + 4, firstOffset >>> 0, false);
    pos += 8;
  }

  pos += 2; // reserved
  view.setUint16(pos, entries.length, false);
  pos += 2;

  for (const e of entries) {
    const word0 = (((e.refType ?? 0) & 1) << 31) | (e.size & 0x7fffffff);
    view.setUint32(pos, word0 >>> 0, false);
    view.setUint32(pos + 4, e.duration, false);
    view.setUint32(pos + 8, 0x80000000, false);
    pos += 12;
  }

  const ftyp = buildBox("ftyp", new Uint8Array(8));
  const sidx = buildBox("sidx", payload);
  const combined = new Uint8Array(ftyp.length + sidx.length);
  combined.set(ftyp, 0);
  combined.set(sidx, ftyp.length);
  return combined.buffer;
}

describe("prefetch-guesser (Strategy A sidx/range + Strategy B sequential URLs + backoff)", () => {
  it("parses ISO BMFF sidx v0 and v1 boxes and plans contiguous prefetch batches", () => {
    const bufV0 = buildSyntheticSidxBuffer({
      version: 0,
      timescale: 1000,
      earliestPresentationTime: 0,
      firstOffset: 64,
      entries: [
        { size: 40_000, duration: 10_000 },
        { size: 42_000, duration: 10_000 },
        { size: 38_000, duration: 10_000 },
        { size: 45_000, duration: 10_000 },
      ],
    });

    const parsedV0 = parseSidxBox(bufV0, 0);
    expect(parsedV0).not.toBeNull();
    expect(parsedV0!.version).toBe(0);
    expect(parsedV0!.timescale).toBe(1000);
    expect(parsedV0!.entries).toHaveLength(4);

    const firstStart = parsedV0!.sidxBoxEndOffset + 64;
    expect(parsedV0!.entries[0].byteStart).toBe(firstStart);
    expect(parsedV0!.entries[0].byteEnd).toBe(firstStart + 40_000 - 1);
    expect(parsedV0!.entries[3].startSec).toBe(30);
    expect(parsedV0!.entries[3].endSec).toBe(40);

    const batches = planSidxPrefetchBatches(parsedV0!, 0, 20, 4);
    expect(batches).toHaveLength(2);
    expect(batches[0].estimatedStartSec).toBe(0);
    expect(batches[0].estimatedEndSec).toBe(20);
    expect(batches[0].rangeHeader).toBe(
      `bytes=${firstStart}-${firstStart + 82_000 - 1}`
    );
    expect(batches[1].estimatedStartSec).toBe(20);
    expect(batches[1].estimatedEndSec).toBe(40);

    // With overlapEntries = 1, batches include contiguous neighbor subsegments on both sides
    const overlapBatches = planSidxPrefetchBatches(parsedV0!, 0, 20, 4, 1);
    expect(overlapBatches).toHaveLength(2);
    expect(overlapBatches[0].coreStartSec).toBe(0);
    expect(overlapBatches[0].coreEndSec).toBe(20);
    expect(overlapBatches[0].estimatedStartSec).toBe(0);
    expect(overlapBatches[0].estimatedEndSec).toBe(30);
    expect(overlapBatches[0].coreByteOffsetInSlice).toBe(0);
    expect(overlapBatches[0].coreByteEndOffsetInSlice).toBe(82_000);
    expect(overlapBatches[0].hasRightOverlap).toBe(true);
    expect(overlapBatches[1].coreStartSec).toBe(20);
    expect(overlapBatches[1].coreEndSec).toBe(40);
    expect(overlapBatches[1].estimatedStartSec).toBe(10);
    expect(overlapBatches[1].coreByteOffsetInSlice).toBe(42_000);
    expect(overlapBatches[1].hasRightOverlap).toBe(false);

    // Byte-size cap splits high-bitrate batches (e.g. Hi-Res FLAC) before exceeding maxBatchBytes
    const cappedBatches = planSidxPrefetchBatches(parsedV0!, 0, 60, 8, 0, 90_000);
    expect(cappedBatches).toHaveLength(2);
    expect(cappedBatches[0].coreStartSec).toBe(0);
    expect(cappedBatches[0].coreEndSec).toBe(20);
    expect(cappedBatches[1].coreStartSec).toBe(20);
    expect(cappedBatches[1].coreEndSec).toBe(40);

    // Version 1 (64-bit EPT/firstOffset)
    const bufV1 = buildSyntheticSidxBuffer({
      version: 1,
      timescale: 48000,
      earliestPresentationTime: 48000 * 5,
      firstOffset: 0,
      entries: [{ size: 12_000, duration: 48000 * 4 }],
    });
    const parsedV1 = parseSidxBox(bufV1, 512);
    expect(parsedV1).not.toBeNull();
    expect(parsedV1!.version).toBe(1);
    expect(parsedV1!.earliestPresentationTimeSec).toBe(5);
    expect(parsedV1!.entries[0].startSec).toBe(5);
    expect(parsedV1!.entries[0].endSec).toBe(9);
  });

  it("parses Content-Range / Range headers and extrapolates byte-range slices clamped to totalBytes", () => {
    expect(parseContentRangeHeader("bytes 0-65535/200000")).toEqual({
      start: 0,
      end: 65535,
      total: 200000,
    });
    expect(parseContentRangeHeader("bytes 100-200/*")).toEqual({
      start: 100,
      end: 200,
      total: null,
    });
    expect(parseRequestRangeHeader("bytes=65536-131071")).toEqual({
      start: 65536,
      end: 131071,
    });

    const slices = planByteRangeExtrapolation({
      lastObservedByteEnd: 65535,
      totalBytes: 200000,
      chunkBytes: 65536,
      maxSlices: 5,
    });
    expect(slices).toHaveLength(3);
    expect(slices[0].rangeHeader).toBe("bytes=65536-131071");
    expect(slices[1].rangeHeader).toBe("bytes=131072-196607");
    expect(slices[2].rangeHeader).toBe("bytes=196608-199999");
  });

  it("detects sequential path and query segment URL patterns and preserves zero padding", () => {
    const dashPattern = detectSequentialUrlPattern(
      "https://media.example.com/hls/audio/seg-12.m4s?token=abc"
    );
    expect(dashPattern?.kind).toBe("path");
    expect(dashPattern?.currentIndex).toBe(12);
    expect(guessNextSegmentUrls("https://media.example.com/hls/audio/seg-12.m4s?token=abc", 2)).toEqual([
      "https://media.example.com/hls/audio/seg-13.m4s?token=abc",
      "https://media.example.com/hls/audio/seg-14.m4s?token=abc",
    ]);

    // Zero-padded filename
    expect(
      guessNextSegmentUrls("https://cdn.example.net/stream/chunk_004.webm", 3)
    ).toEqual([
      "https://cdn.example.net/stream/chunk_005.webm",
      "https://cdn.example.net/stream/chunk_006.webm",
      "https://cdn.example.net/stream/chunk_007.webm",
    ]);

    // Pure numeric audio segment path
    expect(
      guessNextSegmentUrls("https://cdn.example.net/audio/0009.aac", 2)
    ).toEqual([
      "https://cdn.example.net/audio/0010.aac",
      "https://cdn.example.net/audio/0011.aac",
    ]);

    // Query parameter pattern
    expect(
      guessNextSegmentUrls("https://video.example.org/stream?itag=140&sq=18", 2)
    ).toEqual([
      "https://video.example.org/stream?itag=140&sq=19",
      "https://video.example.org/stream?itag=140&sq=20",
    ]);

    // Non-sequential URL returns empty list
    expect(guessNextSegmentUrls("https://cdn.example.net/static/podcast.mp3", 3)).toEqual([]);
  });

  it("applies exponential backoff on 404, trips circuit breaker after max failures, and stops immediately on 403", () => {
    const ctrl = new SpeculativeBackoffController({
      maxConsecutiveFailures: 3,
      baseDelayMs: 1000,
      maxDelayMs: 10000,
    });

    expect(ctrl.canProbe(0)).toBe(true);
    ctrl.recordFailure(404, 1000);
    expect(ctrl.isDisabled()).toBe(false);
    expect(ctrl.canProbe(1500)).toBe(false);
    expect(ctrl.canProbe(2000)).toBe(true);

    ctrl.recordFailure(404, 2000);
    expect(ctrl.canProbe(3500)).toBe(false);
    expect(ctrl.canProbe(4000)).toBe(true);

    // Success resets failure counter
    ctrl.recordSuccess();
    expect(ctrl.getFailureCount()).toBe(0);
    expect(ctrl.canProbe(4001)).toBe(true);

    // 3 consecutive 404s permanently disable probing for this stream
    ctrl.recordFailure(404, 5000);
    ctrl.recordFailure(404, 7000);
    ctrl.recordFailure(404, 10000);
    expect(ctrl.isDisabled()).toBe(true);
    expect(ctrl.canProbe(999999)).toBe(false);

    // Immediate disable on 403/401
    ctrl.reset();
    expect(ctrl.canProbe(10000)).toBe(true);
    ctrl.recordFailure(403, 10000);
    expect(ctrl.isDisabled()).toBe(true);
    expect(ctrl.canProbe(999999)).toBe(false);
  });
});
