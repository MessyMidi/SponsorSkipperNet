import { describe, expect, it } from "vitest";
import {
  assembleWebmClusters,
  EBML_ID_CLUSTER,
  EBML_ID_CLUSTER_TIMESTAMP,
  EBML_ID_CUE_CLUSTER_POSITION,
  EBML_ID_CUE_POINT,
  EBML_ID_CUE_TIME,
  EBML_ID_CUE_TRACK_POSITIONS,
  EBML_ID_CUES,
  EBML_ID_DURATION,
  EBML_ID_EBML,
  EBML_ID_INFO,
  EBML_ID_SEEK,
  EBML_ID_SEEK_HEAD,
  EBML_ID_SEEK_ID,
  EBML_ID_SEEK_POSITION,
  EBML_ID_SEGMENT,
  EBML_ID_TIMESTAMP_SCALE,
  EBML_ID_TRACK_ENTRY,
  EBML_ID_TRACK_TYPE,
  EBML_ID_TRACKS,
  extractWebmClusters,
  inspectWebmTracks,
  parseWebmCues,
  planWebmCuesPrefetchBatches,
  readClusterTimestampInfo,
  sliceWebmForDecoding,
} from "../src/core/webm";

function encodeId(id: number): Uint8Array {
  if (id <= 0xff) return new Uint8Array([id]);
  if (id <= 0xffff) return new Uint8Array([(id >> 8) & 0xff, id & 0xff]);
  if (id <= 0xffffff) return new Uint8Array([(id >> 16) & 0xff, (id >> 8) & 0xff, id & 0xff]);
  return new Uint8Array([
    (id >>> 24) & 0xff,
    (id >>> 16) & 0xff,
    (id >>> 8) & 0xff,
    id & 0xff,
  ]);
}

function encodeVintSize(size: number): Uint8Array {
  if (size < 0x7f) return new Uint8Array([0x80 | size]);
  if (size < 0x3fff) return new Uint8Array([0x40 | (size >> 8), size & 0xff]);
  if (size < 0x1fffff) {
    return new Uint8Array([0x20 | (size >> 16), (size >> 8) & 0xff, size & 0xff]);
  }
  return new Uint8Array([
    0x10 | ((size >>> 24) & 0x0f),
    (size >>> 16) & 0xff,
    (size >>> 8) & 0xff,
    size & 0xff,
  ]);
}

function encodeUint(val: number, minBytes = 1): Uint8Array {
  const bytes: number[] = [];
  let v = Math.floor(val);
  while (v > 0 || bytes.length < minBytes) {
    bytes.unshift(v & 0xff);
    v = Math.floor(v / 256);
  }
  return new Uint8Array(bytes);
}

function encodeFloat64(val: number): Uint8Array {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, val, false);
  return new Uint8Array(buf);
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((acc, p) => acc + p.byteLength, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  return out;
}

function makeElem(id: number, payload: Uint8Array): Uint8Array {
  return concatBytes([encodeId(id), encodeVintSize(payload.byteLength), payload]);
}

function makeCluster(timestampMs: number, payloadBytes = 24): Uint8Array {
  // Always encode timestamp in 4 bytes so rebasing can be checked cleanly
  const tsElem = makeElem(EBML_ID_CLUSTER_TIMESTAMP, encodeUint(timestampMs, 4));
  const dummyBlock = makeElem(0xa3, new Uint8Array(payloadBytes));
  return makeElem(EBML_ID_CLUSTER, concatBytes([tsElem, dummyBlock]));
}

function buildSyntheticWebm(options: {
  trackTypes: number[];
  clusterTimesMs: number[];
  cuesAtEnd?: boolean;
  durationMs?: number;
}): {
  full: Uint8Array;
  segmentDataOffset: number;
  cuesFileOffset: number;
  clusterOffsets: number[];
} {
  const ebml = makeElem(EBML_ID_EBML, new Uint8Array([0x42, 0x82, 0x84, 0x77, 0x65, 0x62, 0x6d]));
  const infoPayload = concatBytes([
    makeElem(EBML_ID_TIMESTAMP_SCALE, encodeUint(1_000_000, 3)),
    ...(options.durationMs ? [makeElem(EBML_ID_DURATION, encodeFloat64(options.durationMs))] : []),
  ]);
  const info = makeElem(EBML_ID_INFO, infoPayload);

  const trackEntries = options.trackTypes.map((t) =>
    makeElem(EBML_ID_TRACK_ENTRY, makeElem(EBML_ID_TRACK_TYPE, encodeUint(t, 1)))
  );
  const tracks = makeElem(EBML_ID_TRACKS, concatBytes(trackEntries));
  const clusters = options.clusterTimesMs.map((t) => makeCluster(t));

  // Build SeekHead pointing to Cues using fixed 4-byte SeekPosition so size is deterministic
  const buildSeekHead = (cuesRelPos: number): Uint8Array =>
    makeElem(
      EBML_ID_SEEK_HEAD,
      makeElem(
        EBML_ID_SEEK,
        concatBytes([
          makeElem(EBML_ID_SEEK_ID, encodeId(EBML_ID_CUES)),
          makeElem(EBML_ID_SEEK_POSITION, encodeUint(cuesRelPos, 4)),
        ])
      )
    );

  const dummySeekHead = buildSeekHead(0);
  const clustersStartRel = dummySeekHead.byteLength + info.byteLength + tracks.byteLength;

  const clusterRelOffsets: number[] = [];
  let cursor = clustersStartRel;
  for (const c of clusters) {
    clusterRelOffsets.push(cursor);
    cursor += c.byteLength;
  }

  const buildCues = (offsets: number[]): Uint8Array => {
    const pts = options.clusterTimesMs.map((t, idx) =>
      makeElem(
        EBML_ID_CUE_POINT,
        concatBytes([
          makeElem(EBML_ID_CUE_TIME, encodeUint(t, 4)),
          makeElem(
            EBML_ID_CUE_TRACK_POSITIONS,
            makeElem(EBML_ID_CUE_CLUSTER_POSITION, encodeUint(offsets[idx], 4))
          ),
        ])
      )
    );
    return makeElem(EBML_ID_CUES, concatBytes(pts));
  };

  let segBody: Uint8Array;
  let cuesRelPos: number;
  let finalClusterRelOffsets: number[];

  if (options.cuesAtEnd) {
    cuesRelPos = cursor;
    finalClusterRelOffsets = clusterRelOffsets;
    const seekHead = buildSeekHead(cuesRelPos);
    const cues = buildCues(finalClusterRelOffsets);
    segBody = concatBytes([seekHead, info, tracks, ...clusters, cues]);
  } else {
    // Cues placed in header right after Tracks (common on YouTube adaptive WebM)
    cuesRelPos = clustersStartRel;
    const probeCues = buildCues(clusterRelOffsets);
    finalClusterRelOffsets = clusterRelOffsets.map((o) => o + probeCues.byteLength);
    const cues = buildCues(finalClusterRelOffsets);
    const seekHead = buildSeekHead(cuesRelPos);
    segBody = concatBytes([seekHead, info, tracks, cues, ...clusters]);
  }

  const segHeader = concatBytes([encodeId(EBML_ID_SEGMENT), encodeVintSize(segBody.byteLength)]);
  const segmentDataOffset = ebml.byteLength + segHeader.byteLength;
  const full = concatBytes([ebml, segHeader, segBody]);

  return {
    full,
    segmentDataOffset,
    cuesFileOffset: segmentDataOffset + cuesRelPos,
    clusterOffsets: finalClusterRelOffsets.map((o) => segmentDataOffset + o),
  };
}

describe("webm/ebml parser, Cues indexer, and Cluster slicer", () => {
  it("distinguishes audio-only vs video-only WebM tracks and extracts clean init + SeekHead Cues offset", () => {
    const audioWebm = buildSyntheticWebm({
      trackTypes: [2], // audio
      clusterTimesMs: [0, 10_000, 20_000, 30_000],
      cuesAtEnd: true,
      durationMs: 40_000,
    });

    // Probe only the header before clusters (simulating 64KB initial range fetch)
    const headerOnly = audioWebm.full.slice(0, audioWebm.clusterOffsets[0]);
    const audioInfo = inspectWebmTracks(headerOnly.buffer as ArrayBuffer);
    expect(audioInfo.isWebm).toBe(true);
    expect(audioInfo.hasAudio).toBe(true);
    expect(audioInfo.hasVideo).toBe(false);
    expect(audioInfo.durationSec).toBeCloseTo(40, 2);
    expect(audioInfo.segmentDataOffset).toBe(audioWebm.segmentDataOffset);
    expect(audioInfo.cuesFileOffset).toBe(audioWebm.cuesFileOffset);
    expect(audioInfo.cuesInBuffer).toBeNull();
    expect(audioInfo.initSegment).not.toBeNull();

    // Clean init segment must contain EBML + Info + Tracks without SeekHead/Cues
    const cleanInfo = inspectWebmTracks(audioInfo.initSegment!.buffer as ArrayBuffer);
    expect(cleanInfo.hasAudio).toBe(true);
    expect(cleanInfo.cuesFileOffset).toBeNull();

    // Video-only WebM detection (TrackType = 1)
    const videoWebm = buildSyntheticWebm({
      trackTypes: [1],
      clusterTimesMs: [0, 5_000],
      cuesAtEnd: false,
    });
    const videoInfo = inspectWebmTracks(videoWebm.full.buffer as ArrayBuffer);
    expect(videoInfo.hasAudio).toBe(false);
    expect(videoInfo.hasVideo).toBe(true);
  });

  it("parses WebM Cues (both in-header and end-of-file) and plans overlapping prefetch batches", () => {
    const webm = buildSyntheticWebm({
      trackTypes: [2],
      clusterTimesMs: [0, 10_000, 20_000, 30_000],
      cuesAtEnd: true,
      durationMs: 40_000,
    });

    const headerInfo = inspectWebmTracks(webm.full.slice(0, webm.clusterOffsets[0]).buffer as ArrayBuffer);
    const cuesSlice = webm.full.slice(headerInfo.cuesFileOffset!);
    const parsedCues = parseWebmCues({
      buffer: cuesSlice.buffer as ArrayBuffer,
      cuesOffsetInBuffer: 0,
      segmentDataOffset: headerInfo.segmentDataOffset,
      timestampScaleNs: headerInfo.timestampScaleNs,
      totalFileBytes: webm.full.byteLength,
      cuesFileOffset: headerInfo.cuesFileOffset,
      durationSec: headerInfo.durationSec,
    });

    expect(parsedCues).not.toBeNull();
    expect(parsedCues!.entries).toHaveLength(4);
    expect(parsedCues!.entries[0].byteStart).toBe(webm.clusterOffsets[0]);
    expect(parsedCues!.entries[0].byteEnd).toBe(webm.clusterOffsets[1] - 1);
    expect(parsedCues!.entries[3].byteStart).toBe(webm.clusterOffsets[3]);
    expect(parsedCues!.entries[3].byteEnd).toBe(webm.cuesFileOffset - 1);
    expect(parsedCues!.entries[3].endSec).toBeCloseTo(40, 2);

    const batches = planWebmCuesPrefetchBatches(parsedCues!, 0, 20, 10, 1);
    expect(batches).toHaveLength(2);
    expect(batches[0].coreStartSec).toBe(0);
    expect(batches[0].coreEndSec).toBe(20);
    expect(batches[0].estimatedStartSec).toBe(0);
    expect(batches[0].estimatedEndSec).toBe(30);
    expect(batches[0].hasRightOverlap).toBe(true);
    expect(batches[1].coreStartSec).toBe(20);
    expect(batches[1].coreEndSec).toBe(40);
    expect(batches[1].estimatedStartSec).toBe(10);
    expect(batches[1].hasRightOverlap).toBe(false);
  });

  it("extracts Clusters, rebases Cluster timestamps to 0 in-place, and slices WebM into overlapping batches", () => {
    const webm = buildSyntheticWebm({
      trackTypes: [2],
      clusterTimesMs: [0, 30_000, 60_000, 90_000, 120_000],
      cuesAtEnd: false,
      durationMs: 150_000,
    });

    const info = inspectWebmTracks(webm.full.buffer as ArrayBuffer);
    const { clusters } = extractWebmClusters(webm.full, info.timestampScaleNs, true);
    expect(clusters.map((c) => c.startSec)).toEqual([0, 30, 60, 90, 120]);

    // Assemble mid-video clusters [60s, 90s] -> rebased timestamps must become [0s, 30s]
    const mid = assembleWebmClusters(info.initSegment!, clusters.slice(2, 4), info.timestampScaleNs);
    expect(mid).not.toBeNull();
    expect(mid!.decodeStartSec).toBeCloseTo(60, 3);

    const reExtracted = extractWebmClusters(new Uint8Array(mid!.buffer), info.timestampScaleNs, true);
    expect(reExtracted.clusters.map((c) => c.startSec)).toEqual([0, 30]);
    expect(readClusterTimestampInfo(reExtracted.clusters[0].bytes)?.ticks).toBe(0);
    expect(readClusterTimestampInfo(reExtracted.clusters[1].bytes)?.ticks).toBe(30_000);

    // Full WebM slicing into 60s batches with ±1 overlap
    const batches = sliceWebmForDecoding(webm.full.buffer as ArrayBuffer, 60, 1);
    expect(batches.length).toBeGreaterThanOrEqual(2);
    expect(batches[0].keepStartSec).toBe(0);
    expect(batches[0].keepEndSec).toBe(60);
    expect(batches[1].keepStartSec).toBe(60);
    expect(batches[1].decodeStartSec).toBe(30); // left overlap cluster at 30s
  });
});
