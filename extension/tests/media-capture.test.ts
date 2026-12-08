import { describe, expect, it } from "vitest";
import {
  LIVE_TARGET_SAMPLE_RATE,
  LivePcmAccumulator,
  resampleMonoLinear,
} from "../src/core/live-audio-capture";
import {
  applyRangeToMediaUrl,
  assembleMseAudioWindow,
  assembleMseFmp4Window,
  buildGenericMediaKey,
  deriveTrackSignature,
  GenericMediaSniffer,
  stripTransientMediaQueryParams,
  usesQueryRangeProtocol,
} from "../src/core/media-sniffer";
import { inspectIsoBmffTracks, readFirstMoofTimestampSec } from "../src/core/wav";
import {
  EBML_ID_CLUSTER,
  EBML_ID_CLUSTER_TIMESTAMP,
  EBML_ID_EBML,
  EBML_ID_INFO,
  EBML_ID_TIMESTAMP_SCALE,
  EBML_ID_TRACK_ENTRY,
  EBML_ID_TRACK_TYPE,
  EBML_ID_TRACKS,
  extractWebmClusters,
} from "../src/core/webm";

function makeBox(type: string, payload: Uint8Array): Uint8Array {
  const out = new Uint8Array(8 + payload.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, out.length, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(payload, 8);
  return out;
}

describe("media-sniffer & live-audio-capture", () => {
  it("normalizes generic media keys by stripping tracking params while distinguishing distinct sources", () => {
    const k1 = buildGenericMediaKey(
      "https://video.example.com/watch?v=abc123&utm_source=share&t=42",
      undefined,
      600
    );
    const k2 = buildGenericMediaKey(
      "https://video.example.com/watch?v=abc123&fbclid=xyz",
      undefined,
      600
    );
    expect(k1).toBe(k2);
    expect(k1).toBe("video.example.com/watch?v=abc123#d=600");

    const directA = buildGenericMediaKey(
      "https://podcast.example.org/episode",
      "https://cdn.example.org/ep1.mp3?sig=1"
    );
    const directB = buildGenericMediaKey(
      "https://podcast.example.org/episode",
      "https://cdn.example.org/ep2.mp3?sig=9"
    );
    expect(directA).not.toBe(directB);
  });

  it("ingests MSE fMP4 init + fragments, deduplicates timestamps, and assembles decode-ready buffers", () => {
    const sniffer = new GenericMediaSniffer();
    const mdhdPayload = new Uint8Array(24);
    new DataView(mdhdPayload.buffer).setUint32(12, 1000, false);
    const ftyp = makeBox("ftyp", new Uint8Array(8));
    const moov = makeBox("moov", makeBox("trak", makeBox("mdia", makeBox("mdhd", mdhdPayload))));

    const initBuf = new Uint8Array(ftyp.length + moov.length);
    initBuf.set(ftyp, 0);
    initBuf.set(moov, ftyp.length);

    const initRes = sniffer.recordMseChunk(1, 'audio/mp4; codecs="mp4a.40.2"', initBuf);
    expect(initRes.hasInit).toBe(true);
    expect(initRes.track.timescale).toBe(1000);

    const makeFrag = (sec: number): Uint8Array => {
      const tfdt = new Uint8Array(8);
      new DataView(tfdt.buffer).setUint32(4, sec * 1000, false);
      const moof = makeBox("moof", makeBox("traf", makeBox("tfdt", tfdt)));
      const mdat = makeBox("mdat", new Uint8Array(32));
      const out = new Uint8Array(moof.length + mdat.length);
      out.set(moof, 0);
      out.set(mdat, moof.length);
      return out;
    };

    sniffer.recordMseChunk(1, "audio/mp4", makeFrag(10));
    sniffer.recordMseChunk(1, "audio/mp4", makeFrag(0));
    sniffer.recordMseChunk(1, "audio/mp4", makeFrag(10)); // duplicate

    const primary = sniffer.getPrimaryMseTrack();
    expect(primary).not.toBeNull();
    expect(primary!.fragments.map((f) => f.startSec)).toEqual([0, 10]);

    const assembled = assembleMseFmp4Window(primary!, primary!.fragments);
    expect(assembled).not.toBeNull();
    expect(assembled!.byteLength).toBeGreaterThan(initBuf.byteLength);
  });

  it("resamples 48kHz audio to 16kHz and stitches overlapping live PCM windows cleanly", () => {
    const src48k = new Float32Array(48000);
    for (let i = 0; i < src48k.length; i++) {
      src48k[i] = Math.sin((2 * Math.PI * 440 * i) / 48000);
    }
    const dst16k = resampleMonoLinear(src48k, 48000, LIVE_TARGET_SAMPLE_RATE);
    expect(dst16k.length).toBe(16000);
    expect(dst16k[0]).toBeCloseTo(0, 4);

    const acc = new LivePcmAccumulator(4, 1, LIVE_TARGET_SAMPLE_RATE);
    let emitted = null;
    for (let sec = 1; sec <= 4; sec++) {
      emitted = acc.push(new Float32Array(LIVE_TARGET_SAMPLE_RATE).fill(0.25), sec);
    }
    expect(emitted).not.toBeNull();
    expect(emitted!.startSec).toBeCloseTo(0, 2);
    expect(emitted!.endSec).toBeCloseTo(4, 2);

    // Next 4s window should include 1s trailing overlap -> [3..8]
    let second = null;
    for (let sec = 5; sec <= 8; sec++) {
      second = acc.push(new Float32Array(LIVE_TARGET_SAMPLE_RATE).fill(0.5), sec);
    }
    expect(second).not.toBeNull();
    expect(second!.startSec).toBeCloseTo(3, 2);
    expect(second!.endSec).toBeCloseTo(8, 2);

    // Large seek jump resets buffer cleanly without stitching across gap
    const afterSeek = acc.push(new Float32Array(LIVE_TARGET_SAMPLE_RATE).fill(0.1), 120);
    expect(afterSeek).toBeNull();
  });

  it("reassembles MSE fMP4 fragments split across arbitrary streaming chunks", () => {
    const sniffer = new GenericMediaSniffer();
    const mdhdPayload = new Uint8Array(24);
    new DataView(mdhdPayload.buffer).setUint32(12, 1000, false);
    const ftyp = makeBox("ftyp", new Uint8Array(8));
    const moov = makeBox("moov", makeBox("trak", makeBox("mdia", makeBox("mdhd", mdhdPayload))));

    const tfdt = new Uint8Array(8);
    new DataView(tfdt.buffer).setUint32(4, 4000, false);
    const moof = makeBox("moof", makeBox("traf", makeBox("tfdt", tfdt)));
    const mdat = makeBox("mdat", new Uint8Array(64));

    const full = new Uint8Array(ftyp.length + moov.length + moof.length + mdat.length);
    let pos = 0;
    for (const part of [ftyp, moov, moof, mdat]) {
      full.set(part, pos);
      pos += part.length;
    }

    // Split mid-moof and mid-mdat to simulate ReadableStream chunked appendBuffer
    const cut1 = ftyp.length + moov.length + 10;
    const cut2 = ftyp.length + moov.length + moof.length + 20;
    sniffer.recordMseChunk(1, "audio/mp4", full.slice(0, cut1));
    sniffer.recordMseChunk(1, "audio/mp4", full.slice(cut1, cut2));
    const res3 = sniffer.recordMseChunk(1, "audio/mp4", full.slice(cut2));

    expect(res3.hasInit).toBe(true);
    expect(res3.addedFragments).toBe(1);
    const track = sniffer.getPrimaryMseTrack()!;
    expect(track.fragments).toHaveLength(1);
    expect(track.fragments[0].startSec).toBeCloseTo(4.0, 2);
  });

  it("ranks audio streams above video streams using MSE chunk sizes, size ratio, and CDN mirror grouping", () => {
    const sniffer = new GenericMediaSniffer();

    // MSE audio SourceBuffer receives 1024-byte init and 32768-byte fragment
    sniffer.recordMseChunk(2, 'audio/mp4;codecs="mp4a.40.5"', new Uint8Array(1024));
    sniffer.recordMseChunk(2, 'audio/mp4;codecs="mp4a.40.5"', new Uint8Array(32768));

    // Both video and audio arrive as opaque .m4s with video/mp4 Content-Type
    sniffer.recordNetworkAudio({
      url: "https://edge1.cdn.example.net/media/dash_audio_128k.m4s?sig=a",
      contentType: "video/mp4",
      requestRange: "bytes=0-1023",
      contentRange: "bytes 0-1023/1200000",
      contentLength: 1024,
      acceptRanges: "bytes",
      status: 206,
      observedAt: 100,
    });
    sniffer.recordNetworkAudio({
      url: "https://edge1.cdn.example.net/media/dash_video_1080p.m4s?sig=v",
      contentType: "video/mp4",
      requestRange: "bytes=0-2047",
      contentRange: "bytes 0-2047/12000000",
      contentLength: 2048,
      acceptRanges: "bytes",
      status: 206,
      observedAt: 110,
    });
    // Fresher CDN mirror for the same audio track
    sniffer.recordNetworkAudio({
      url: "https://edge2.cdn.example.com/media/dash_audio_128k.m4s?sig=b",
      contentType: "application/octet-stream",
      requestRange: "bytes=1024-33791",
      contentRange: "bytes 1024-33791/1200000",
      contentLength: 32768,
      acceptRanges: "bytes",
      status: 206,
      observedAt: 120,
    });

    expect(deriveTrackSignature("https://edge1.cdn.example.net/media/dash_audio_128k.m4s?sig=a")).toBe(
      deriveTrackSignature("https://edge2.cdn.example.com/media/dash_audio_128k.m4s?sig=b")
    );

    const ranked = sniffer.getRankedAudioCandidates();
    expect(ranked.length).toBe(2);
    expect(ranked[0].url).toContain("edge2.cdn.example.com");
    expect(ranked[0].mirrorUrls).toHaveLength(2);
    expect(ranked[0].mseSizeMatches).toBe(2);

    // Marking the primary mirror failed fails over to the backup mirror
    sniffer.markMirrorFailed(ranked[0].signature, ranked[0].url);
    expect(sniffer.getMirrorUrlsForTrack(ranked[0].signature)[0]).toContain("edge1.cdn.example.net");

    // Marking the video track video_only removes it from candidates
    sniffer.markTrackVerdict(ranked[1].signature, "video_only");
    expect(sniffer.getRankedAudioCandidates().length).toBe(1);
  });

  it("inspects ISO BMFF hdlr boxes to distinguish soun vs vide tracks and detects truncated sidx", () => {
    const makeHdlr = (handler: string): Uint8Array => {
      const payload = new Uint8Array(24);
      for (let i = 0; i < 4; i++) payload[8 + i] = handler.charCodeAt(i);
      return makeBox("hdlr", payload);
    };
    const makeMdhd = (timescale: number): Uint8Array => {
      const payload = new Uint8Array(24);
      new DataView(payload.buffer).setUint32(12, timescale, false);
      return makeBox("mdhd", payload);
    };
    const concat = (arrs: Uint8Array[]): Uint8Array => {
      const out = new Uint8Array(arrs.reduce((a, b) => a + b.length, 0));
      let p = 0;
      for (const a of arrs) {
        out.set(a, p);
        p += a.length;
      }
      return out;
    };

    const ftyp = makeBox("ftyp", new Uint8Array(8));
    const audioMoov = makeBox("moov", makeBox("trak", makeBox("mdia", concat([makeMdhd(48000), makeHdlr("soun")]))));
    const videoMoov = makeBox("moov", makeBox("trak", makeBox("mdia", concat([makeMdhd(90000), makeHdlr("vide")]))));

    // Truncated sidx header claiming 120_000 bytes
    const truncSidx = new Uint8Array(12);
    new DataView(truncSidx.buffer).setUint32(0, 120_000, false);
    truncSidx.set([0x73, 0x69, 0x64, 0x78], 4); // "sidx"

    const audioProbe = concat([ftyp, audioMoov, truncSidx]);
    const audioInfo = inspectIsoBmffTracks(audioProbe.buffer as ArrayBuffer);
    expect(audioInfo.hasAudio).toBe(true);
    expect(audioInfo.hasVideo).toBe(false);
    expect(audioInfo.timescale).toBe(48000);
    expect(audioInfo.initSegment?.byteLength).toBe(ftyp.length + audioMoov.length);
    expect(audioInfo.hasSidx).toBe(false);
    expect(audioInfo.sidxDeclaredEnd).toBe(ftyp.length + audioMoov.length + 120_000);

    const videoProbe = concat([ftyp, videoMoov]);
    const videoInfo = inspectIsoBmffTracks(videoProbe.buffer as ArrayBuffer);
    expect(videoInfo.hasAudio).toBe(false);
    expect(videoInfo.hasVideo).toBe(true);

    // readFirstMoofTimestampSec
    const tfdt = new Uint8Array(8);
    new DataView(tfdt.buffer).setUint32(4, 48000 * 64, false);
    const moof = makeBox("moof", makeBox("traf", makeBox("tfdt", tfdt)));
    expect(readFirstMoofTimestampSec(moof, 48000, 0)).toBeCloseTo(64, 3);
  });

  it("handles query-range URLs, clen total size, distinct SPA video signatures, and YouTube tracking params", () => {
    const vidA_edge1 =
      "https://rr1---sn-abc.googlevideo.com/videoplayback?expire=1790000000&id=o-AAAA111&itag=251&mime=audio%2Fwebm&clen=4823192&lmt=17100001&range=0-65535&rn=2&rbuf=0";
    const vidA_edge2 =
      "https://rr5---sn-xyz.googlevideo.com/videoplayback?expire=1790000000&id=o-AAAA111&itag=251&mime=audio%2Fwebm&clen=4823192&lmt=17100001&range=65536-131071&rn=3&rbuf=5000";
    const vidB_edge1 =
      "https://rr1---sn-abc.googlevideo.com/videoplayback?expire=1790000000&id=o-BBBB222&itag=251&mime=audio%2Fwebm&clen=9123456&lmt=17200002&range=0-65535&rn=1&rbuf=0";

    // Same video across different CDN edge mirrors shares signature; distinct SPA videos NEVER collide
    expect(deriveTrackSignature(vidA_edge1)).toBe(deriveTrackSignature(vidA_edge2));
    expect(deriveTrackSignature(vidA_edge1)).not.toBe(deriveTrackSignature(vidB_edge1));

    // Query-range detection & transient param cleanup
    expect(usesQueryRangeProtocol(vidA_edge1)).toBe(true);
    const cleanFull = stripTransientMediaQueryParams(vidA_edge1);
    expect(cleanFull).not.toContain("range=");
    expect(cleanFull).not.toContain("rn=");
    expect(cleanFull).not.toContain("rbuf=");
    expect(cleanFull).toContain("clen=4823192");

    // Rewriting byte range to query param keeps request CORS-safelisted (no HTTP Range header)
    const ranged = applyRangeToMediaUrl(vidA_edge1, "bytes=1000-4999", true);
    expect(ranged.rangeHeader).toBeUndefined();
    expect(new URL(ranged.url).searchParams.get("range")).toBe("1000-4999");

    // Sniffer parses `clen` total size and exposes `usesQueryRange` + clean mirror URLs
    const sniffer = new GenericMediaSniffer();
    sniffer.recordNetworkAudio({
      url: vidA_edge1,
      contentType: "audio/webm",
      requestRange: "bytes=0-65535",
      contentRange: "",
      contentLength: 65536,
      acceptRanges: "",
      status: 200,
      observedAt: 100,
    });
    sniffer.recordNetworkAudio({
      url: vidA_edge2,
      contentType: "audio/webm",
      requestRange: "bytes=65536-131071",
      contentRange: "",
      contentLength: 65536,
      acceptRanges: "",
      status: 200,
      observedAt: 200,
    });

    const ranked = sniffer.getRankedAudioCandidates();
    expect(ranked).toHaveLength(1);
    expect(ranked[0].totalBytes).toBe(4823192);
    expect(ranked[0].usesQueryRange).toBe(true);
    expect(ranked[0].mirrorUrls).toHaveLength(2);
    expect(ranked[0].url).not.toContain("range=");

    // Media key strips YouTube presentation noise params (lc, ab_channel, source_ve_path)
    const ytKey1 = buildGenericMediaKey(
      "https://www.youtube.com/watch?v=dQw4w9WgXcQ&lc=Ugz123&ab_channel=Test&t=15s",
      undefined,
      212
    );
    const ytKey2 = buildGenericMediaKey(
      "https://www.youtube.com/watch?v=dQw4w9WgXcQ&source_ve_path=MTY0OTk",
      undefined,
      212
    );
    expect(ytKey1).toBe(ytKey2);
    expect(ytKey1).toBe("www.youtube.com/watch?v=dQw4w9WgXcQ#d=212");
  });

  it("ingests streaming MSE WebM/Opus chunks split across appendBuffer calls and assembles rebased windows", () => {
    const encId = (id: number): Uint8Array => {
      if (id <= 0xff) return new Uint8Array([id]);
      if (id <= 0xffff) return new Uint8Array([(id >> 8) & 0xff, id & 0xff]);
      if (id <= 0xffffff) return new Uint8Array([(id >> 16) & 0xff, (id >> 8) & 0xff, id & 0xff]);
      return new Uint8Array([(id >>> 24) & 0xff, (id >>> 16) & 0xff, (id >>> 8) & 0xff, id & 0xff]);
    };
    const encSize = (n: number): Uint8Array =>
      n < 0x7f ? new Uint8Array([0x80 | n]) : new Uint8Array([0x40 | (n >> 8), n & 0xff]);
    const cat = (parts: Uint8Array[]): Uint8Array => {
      const out = new Uint8Array(parts.reduce((a, b) => a + b.byteLength, 0));
      let p = 0;
      for (const part of parts) {
        out.set(part, p);
        p += part.byteLength;
      }
      return out;
    };
    const elem = (id: number, payload: Uint8Array): Uint8Array => cat([encId(id), encSize(payload.byteLength), payload]);
    const u32 = (v: number): Uint8Array =>
      new Uint8Array([(v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff]);

    const ebml = elem(EBML_ID_EBML, new Uint8Array([0x42, 0x82, 0x84, 0x77, 0x65, 0x62, 0x6d]));
    const info = elem(EBML_ID_INFO, elem(EBML_ID_TIMESTAMP_SCALE, new Uint8Array([0x0f, 0x42, 0x40])));
    const tracks = elem(
      EBML_ID_TRACKS,
      elem(EBML_ID_TRACK_ENTRY, elem(EBML_ID_TRACK_TYPE, new Uint8Array([2])))
    );
    const segUnknown = new Uint8Array([0x18, 0x53, 0x80, 0x67, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    const initBuf = cat([ebml, segUnknown, info, tracks]);

    const makeCluster = (tsMs: number): Uint8Array =>
      elem(
        EBML_ID_CLUSTER,
        cat([elem(EBML_ID_CLUSTER_TIMESTAMP, u32(tsMs)), elem(0xa3, new Uint8Array(24))])
      );

    const c1 = makeCluster(45_000);
    const c2 = makeCluster(55_000);
    const stream = cat([initBuf, c1, c2]);

    const sniffer = new GenericMediaSniffer();
    // Split mid-init and mid-cluster to simulate chunked SABR MSE appends
    const cut1 = Math.floor(initBuf.byteLength / 2);
    const cut2 = initBuf.byteLength + 12;
    const r1 = sniffer.recordMseChunk(7, 'audio/webm; codecs="opus"', stream.slice(0, cut1));
    expect(r1.hasInit).toBe(false);
    const r2 = sniffer.recordMseChunk(7, 'audio/webm; codecs="opus"', stream.slice(cut1, cut2));
    expect(r2.hasInit).toBe(true);
    expect(r2.addedFragments).toBe(0);
    const r3 = sniffer.recordMseChunk(7, 'audio/webm; codecs="opus"', stream.slice(cut2));
    expect(r3.addedFragments).toBe(2);

    const track = sniffer.getPrimaryMseTrack()!;
    expect(track.containerFormat).toBe("webm");
    expect(track.fragments.map((f) => f.startSec)).toEqual([45, 55]);

    const assembled = assembleMseAudioWindow(track, track.fragments);
    expect(assembled).not.toBeNull();
    expect(assembled!.format).toBe("webm");
    expect(assembled!.decodeStartSec).toBeCloseTo(45, 3);
    const decodedClusters = extractWebmClusters(new Uint8Array(assembled!.buffer), 1_000_000, true);
    expect(decodedClusters.clusters.map((c) => c.startSec)).toEqual([0, 10]);
  });

  it("prefers the newest ready MSE SourceBuffer over an older SPA video with more fragments and resets fragments on new moov", () => {
    const makeInit = (timescale: number): Uint8Array => {
      const mdhdPayload = new Uint8Array(24);
      new DataView(mdhdPayload.buffer).setUint32(12, timescale, false);
      const ftyp = makeBox("ftyp", new Uint8Array(8));
      const moov = makeBox("moov", makeBox("trak", makeBox("mdia", makeBox("mdhd", mdhdPayload))));
      const out = new Uint8Array(ftyp.length + moov.length);
      out.set(ftyp, 0);
      out.set(moov, ftyp.length);
      return out;
    };
    const makeFrag = (sec: number, timescale: number): Uint8Array => {
      const tfdt = new Uint8Array(8);
      new DataView(tfdt.buffer).setUint32(4, Math.round(sec * timescale), false);
      const moof = makeBox("moof", makeBox("traf", makeBox("tfdt", tfdt)));
      const mdat = makeBox("mdat", new Uint8Array(32));
      const out = new Uint8Array(moof.length + mdat.length);
      out.set(moof, 0);
      out.set(mdat, moof.length);
      return out;
    };

    const sniffer = new GenericMediaSniffer();
    // Old SPA video (sourceBufferId = 1) accumulated many fragments
    sniffer.recordMseChunk(1, "audio/mp4", makeInit(44100));
    for (let s = 0; s < 20; s += 5) {
      sniffer.recordMseChunk(1, "audio/mp4", makeFrag(s, 44100));
    }
    expect(sniffer.getPrimaryMseTrack()?.sourceBufferId).toBe(1);

    // New SPA video (sourceBufferId = 2) arrives with init -> immediately supersedes stale track 1
    // so playback never falls back to the previous video's fragments while waiting for fragment #1
    sniffer.recordMseChunk(2, "audio/mp4", makeInit(48000));
    expect(sniffer.getPrimaryMseTrack()?.sourceBufferId).toBe(2);
    expect(sniffer.getPrimaryMseTrack()?.fragments).toHaveLength(0);
    sniffer.recordMseChunk(2, "audio/mp4", makeFrag(0, 48000));
    expect(sniffer.getPrimaryMseTrack()?.sourceBufferId).toBe(2);
    expect(sniffer.getPrimaryMseTrack()?.fragments).toHaveLength(1);

    // Reusing track 2 with a different moov (new timescale/stream) clears stale fragments
    sniffer.recordMseChunk(2, "audio/mp4", makeInit(44100));
    expect(sniffer.getPrimaryMseTrack()?.fragments).toHaveLength(0);
    sniffer.recordMseChunk(2, "audio/mp4", makeFrag(0, 44100));
    expect(sniffer.getPrimaryMseTrack()?.fragments).toHaveLength(1);
    expect(sniffer.getPrimaryMseTrack()?.timescale).toBe(44100);

    // retainOnlyMseTrack prunes stale tracks
    sniffer.retainOnlyMseTrack(2);
    expect(sniffer.getObservedMseTrackIds()).toEqual([2]);
  });

  it("prunes already-encoded MSE fragments while retaining left-overlap neighbors and recovers refreshed signed mirrors", () => {
    const makeInit = (timescale: number): Uint8Array => {
      const mdhdPayload = new Uint8Array(24);
      new DataView(mdhdPayload.buffer).setUint32(12, timescale, false);
      const ftyp = makeBox("ftyp", new Uint8Array(8));
      const moov = makeBox("moov", makeBox("trak", makeBox("mdia", makeBox("mdhd", mdhdPayload))));
      const out = new Uint8Array(ftyp.length + moov.length);
      out.set(ftyp, 0);
      out.set(moov, ftyp.length);
      return out;
    };
    const makeFrag = (sec: number, payloadLen = 256): Uint8Array => {
      const tfdt = new Uint8Array(8);
      new DataView(tfdt.buffer).setUint32(4, Math.round(sec * 1000), false);
      const moof = makeBox("moof", makeBox("traf", makeBox("tfdt", tfdt)));
      const mdat = makeBox("mdat", new Uint8Array(payloadLen));
      const out = new Uint8Array(moof.length + mdat.length);
      out.set(moof, 0);
      out.set(mdat, moof.length);
      return out;
    };

    const sniffer = new GenericMediaSniffer();
    sniffer.recordMseChunk(10, "audio/mp4", makeInit(1000));
    for (let s = 0; s <= 20; s += 5) {
      sniffer.recordMseChunk(10, "audio/mp4", makeFrag(s));
    }
    const track = sniffer.getPrimaryMseTrack()!;
    expect(track.fragments.map((f) => f.startSec)).toEqual([0, 5, 10, 15, 20]);
    const bytesBefore = track.totalBytes;

    // Mark 0, 5, 10, 15, 20 encoded -> prunes 0..15 while keeping 20s as trailing left-overlap
    const encoded = new Set([0, 50, 100, 150, 200]);
    const removed = sniffer.pruneEncodedMseFragments(10, encoded);
    expect(removed).toBe(4);
    expect(track.fragments.map((f) => f.startSec)).toEqual([20]);
    expect(track.totalBytes).toBeLessThan(bytesBefore);

    // If an unencoded fragment exists after an encoded one, keep its immediate left neighbor too
    sniffer.recordMseChunk(10, "audio/mp4", makeFrag(25));
    sniffer.recordMseChunk(10, "audio/mp4", makeFrag(30));
    const removed2 = sniffer.pruneEncodedMseFragments(10, encoded);
    expect(removed2).toBe(0);
    expect(track.fragments.map((f) => f.startSec)).toEqual([20, 25, 30]);

    // Refreshed signed URL on the same CDN host clears prior failedAt and reports isNewMirror=true
    const first = sniffer.recordNetworkAudio({
      url: "https://upos-sz.example.com/upgcxcode/123456-1-30280.m4s?deadline=100&sig=old",
      contentType: "application/octet-stream",
      requestRange: "bytes=0-1023",
      contentRange: "bytes 0-1023/6000000",
      contentLength: 1024,
      acceptRanges: "bytes",
      status: 206,
      observedAt: 1000,
    });
    expect(first.isNewGroup).toBe(true);
    expect(first.isNewMirror).toBe(true);

    sniffer.markMirrorFailed(first.signature, "https://upos-sz.example.com/upgcxcode/123456-1-30280.m4s?deadline=100&sig=old");

    const refreshed = sniffer.recordNetworkAudio({
      url: "https://upos-sz.example.com/upgcxcode/123456-1-30280.m4s?deadline=200&sig=new",
      contentType: "application/octet-stream",
      requestRange: "bytes=1024-2047",
      contentRange: "bytes 1024-2047/6000000",
      contentLength: 1024,
      acceptRanges: "bytes",
      status: 206,
      observedAt: 2000,
    });
    expect(refreshed.isNewGroup).toBe(false);
    expect(refreshed.isNewMirror).toBe(true);
    expect(sniffer.getMirrorUrlsForTrack(first.signature)[0]).toContain("sig=new");
  });

  it("replaces differing MSE fragments on reused SourceBuffers and clears chunk-size correlation on removal", () => {
    const makeInit = (timescale: number): Uint8Array => {
      const mdhdPayload = new Uint8Array(24);
      new DataView(mdhdPayload.buffer).setUint32(12, timescale, false);
      const ftyp = makeBox("ftyp", new Uint8Array(8));
      const moov = makeBox("moov", makeBox("trak", makeBox("mdia", makeBox("mdhd", mdhdPayload))));
      const out = new Uint8Array(ftyp.length + moov.length);
      out.set(ftyp, 0);
      out.set(moov, ftyp.length);
      return out;
    };
    const makeFragWithFill = (sec: number, fillByte: number): Uint8Array => {
      const tfdt = new Uint8Array(8);
      new DataView(tfdt.buffer).setUint32(4, Math.round(sec * 1000), false);
      const moof = makeBox("moof", makeBox("traf", makeBox("tfdt", tfdt)));
      const mdat = makeBox("mdat", new Uint8Array(32).fill(fillByte));
      const out = new Uint8Array(moof.length + mdat.length);
      out.set(moof, 0);
      out.set(mdat, moof.length);
      return out;
    };

    const sniffer = new GenericMediaSniffer();
    const identicalInit = makeInit(1000);
    sniffer.recordMseChunk(5, "audio/mp4", identicalInit);
    expect(sniffer.recordMseChunk(5, "audio/mp4", makeFragWithFill(0, 0x11)).addedFragments).toBe(1);
    expect(sniffer.recordMseChunk(5, "audio/mp4", makeFragWithFill(0, 0x11)).addedFragments).toBe(0);

    sniffer.recordMseChunk(5, "audio/mp4", identicalInit);
    expect(sniffer.recordMseChunk(5, "audio/mp4", makeFragWithFill(0, 0x22)).addedFragments).toBe(1);
    const track = sniffer.getPrimaryMseTrack()!;
    expect(track.fragments).toHaveLength(1);
    expect(track.fragments[0].bytes[track.fragments[0].bytes.length - 1]).toBe(0x22);

    sniffer.clearMseTrackFragments(5);
    expect(track.initSegment).not.toBeNull();
    expect(track.fragments).toHaveLength(0);
    expect(track.totalBytes).toBe(0);

    sniffer.recordMseChunk(6, "audio/mp4", new Uint8Array(4096));
    sniffer.recordNetworkAudio({
      url: "https://cdn.example.com/old-audio-128k.m4s",
      contentType: "video/mp4",
      requestRange: "bytes=0-4095",
      contentRange: "bytes 0-4095/500000",
      contentLength: 4096,
      acceptRanges: "bytes",
      status: 206,
      observedAt: 1000,
    });
    expect(sniffer.getRankedAudioCandidates()[0].mseSizeMatches).toBe(1);
    sniffer.removeMseTracks(new Set([6]));
    expect(sniffer.getRankedAudioCandidates()[0].mseSizeMatches).toBe(0);
  });
});
