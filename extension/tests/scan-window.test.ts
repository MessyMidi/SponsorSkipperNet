import { describe, expect, it } from "vitest";
import {
  mergeDiscoveredSegments,
  mergeTimeRanges,
  planNextScanWindows,
  stabilizeStreamingSegments,
  subtractCoveredRanges,
} from "../src/core/scan-window";
import type { SponsorSegment } from "../src/shared/types";

describe("scan-window planner", () => {
  const ONE_HOUR = 3600;
  const WINDOW_20M = 1200;

  it("scans [0, 20m] on initial open of a 1-hour video", () => {
    const plan = planNextScanWindows({
      currentTime: 0,
      duration: ONE_HOUR,
      scannedRanges: [],
      inFlightRanges: [],
      windowSec: WINDOW_20M,
    });
    expect(plan).toEqual([{ start: 0, end: 1200 }]);
  });

  it("scans entire video when video duration fits inside window or windowSec=0", () => {
    expect(
      planNextScanWindows({
        currentTime: 0,
        duration: 900,
        scannedRanges: [],
        inFlightRanges: [],
        windowSec: WINDOW_20M,
      })
    ).toEqual([{ start: 0, end: 900 }]);

    expect(
      planNextScanWindows({
        currentTime: 0,
        duration: ONE_HOUR,
        scannedRanges: [],
        inFlightRanges: [],
        windowSec: 0,
      })
    ).toEqual([{ start: 0, end: ONE_HOUR }]);
  });

  it("does NOT trigger pre-scan at minute 9, and triggers [20m, 40m] at minute 10", () => {
    const scanned = [{ start: 0, end: 1200 }];

    expect(
      planNextScanWindows({
        currentTime: 540,
        duration: ONE_HOUR,
        scannedRanges: scanned,
        inFlightRanges: [],
        windowSec: WINDOW_20M,
      })
    ).toEqual([]);

    expect(
      planNextScanWindows({
        currentTime: 600,
        duration: ONE_HOUR,
        scannedRanges: scanned,
        inFlightRanges: [],
        windowSec: WINDOW_20M,
      })
    ).toEqual([{ start: 1200, end: 2400 }]);
  });

  it("on seek to unscanned 50:00, scans [40m, 60m] and skips already-scanned intervals", () => {
    const scanned = [{ start: 0, end: 1200 }];
    const plan = planNextScanWindows({
      currentTime: 3000,
      duration: ONE_HOUR,
      scannedRanges: scanned,
      inFlightRanges: [],
      windowSec: WINDOW_20M,
    });
    expect(plan).toEqual([{ start: 2400, end: 3600 }]);

    const planMiddle = planNextScanWindows({
      currentTime: 1500,
      duration: ONE_HOUR,
      scannedRanges: [
        { start: 0, end: 1200 },
        { start: 2400, end: 3600 },
      ],
      inFlightRanges: [],
      windowSec: WINDOW_20M,
    });
    expect(planMiddle).toEqual([{ start: 1200, end: 2400 }]);
  });

  it("skips in-flight ranges to prevent duplicate concurrent work", () => {
    expect(
      planNextScanWindows({
        currentTime: 620,
        duration: ONE_HOUR,
        scannedRanges: [{ start: 0, end: 1200 }],
        inFlightRanges: [{ start: 1200, end: 2400 }],
        windowSec: WINDOW_20M,
      })
    ).toEqual([]);
  });

  it("merges ranges, subtracts covered intervals, and deduplicates segments", () => {
    expect(
      mergeTimeRanges([
        { start: 2400, end: 3600 },
        { start: 0, end: 1200 },
        { start: 1199.5, end: 2400 },
      ])
    ).toEqual([{ start: 0, end: 3600 }]);

    expect(
      subtractCoveredRanges(
        { start: 100, end: 500 },
        [
          { start: 100, end: 200 },
          { start: 300, end: 350 },
        ]
      )
    ).toEqual([
      { start: 200, end: 300 },
      { start: 350, end: 500 },
    ]);

    const s1: SponsorSegment = {
      id: "sponsor-11900-12100",
      category: "sponsor",
      start: 1190,
      end: 1210,
      confidence: 0.9,
      reason: "First half sponsor",
      source: "local-onnx",
    };
    const s2: SponsorSegment = {
      id: "sponsor-12080-12450",
      category: "sponsor",
      start: 1208,
      end: 1245,
      confidence: 0.95,
      reason: "Second half sponsor",
      source: "local-onnx",
    };
    const mergedSegs = mergeDiscoveredSegments([s1], [s2]);
    expect(mergedSegs).toHaveLength(1);
    expect(mergedSegs[0].start).toBe(1190);
    expect(mergedSegs[0].end).toBe(1245);

    // Overlapping same-category segments must still merge when another category is interleaved
    const introLong: SponsorSegment = {
      id: "intro-0-840",
      category: "intro",
      start: 0,
      end: 84,
      confidence: 0.72,
      reason: "long",
      source: "local-onnx",
    };
    const introShort: SponsorSegment = {
      id: "intro-0-660",
      category: "intro",
      start: 0,
      end: 66,
      confidence: 0.75,
      reason: "short",
      source: "local-onnx",
    };
    const interleavedSponsor: SponsorSegment = {
      id: "sponsor-0-300",
      category: "sponsor",
      start: 0,
      end: 30,
      confidence: 0.9,
      reason: "ad",
      source: "local-onnx",
    };
    const mergedInterleaved = mergeDiscoveredSegments(
      [introLong, interleavedSponsor],
      [introShort]
    );
    const mergedIntros = mergedInterleaved.filter((s) => s.category === "intro");
    expect(mergedIntros).toHaveLength(1);
    expect(mergedIntros[0].start).toBe(0);
    expect(mergedIntros[0].end).toBe(84);
    expect(mergedInterleaved.filter((s) => s.category === "sponsor")).toHaveLength(1);

    // Also deduplicates existing array even when incoming is empty
    const dedupOnlyExisting = mergeDiscoveredSegments([introLong, interleavedSponsor, introShort], []);
    expect(dedupOnlyExisting.filter((s) => s.category === "intro")).toHaveLength(1);
  });

  it("stabilizes streaming segments: holds frontier-cut ads, prevents settled jitter, and commits final pass", () => {
    const settledOld: SponsorSegment = {
      id: "sponsor-400-850",
      category: "sponsor",
      start: 40.0,
      end: 85.0,
      confidence: 0.92,
      reason: "old",
      source: "local-onnx",
    };
    const jitteredIncoming: SponsorSegment = {
      id: "sponsor-406-845",
      category: "sponsor",
      start: 40.6,
      end: 84.5,
      confidence: 0.91,
      reason: "jittered",
      source: "local-onnx",
    };
    const frontierCut: SponsorSegment = {
      id: "sponsor-2250-2380",
      category: "sponsor",
      start: 225.0,
      end: 238.0,
      confidence: 0.9,
      reason: "cut-at-frontier",
      source: "local-onnx",
    };

    const mid = stabilizeStreamingSegments({
      existing: [settledOld],
      incoming: [jitteredIncoming, frontierCut],
      islandStart: 0,
      islandEnd: 240,
      totalDuration: 600,
      isFinalPass: false,
    });
    expect(mid).toHaveLength(1);
    expect(mid[0].start).toBe(40.0);
    expect(mid[0].end).toBe(85.0);

    const finalSegs = stabilizeStreamingSegments({
      existing: mid,
      incoming: [jitteredIncoming, frontierCut],
      islandStart: 0,
      islandEnd: 600,
      totalDuration: 600,
      isFinalPass: true,
    });
    expect(finalSegs).toHaveLength(2);
    expect(finalSegs[0].start).toBe(40.6);
    expect(finalSegs[1].end).toBe(238.0);
  });

  it("holds back short unfinished islands (<120s) to prevent OOD false positives while allowing short full videos", () => {
    const hallucinatedPrefix: SponsorSegment = {
      id: "sponsor-195-447",
      category: "sponsor",
      start: 19.5,
      end: 44.7,
      confidence: 0.8,
      reason: "short-prefix-ood",
      source: "local-onnx",
    };
    const hallucinatedMidBatch: SponsorSegment = {
      id: "sponsor-1440-1599",
      category: "sponsor",
      start: 144.0,
      end: 159.9,
      confidence: 0.82,
      reason: "isolated-seek-batch-ood",
      source: "local-onnx",
    };

    // Unfinished 60s prefix of a 564s video -> suppress premature segments
    expect(
      stabilizeStreamingSegments({
        existing: [],
        incoming: [hallucinatedPrefix],
        islandStart: 0,
        islandEnd: 60,
        totalDuration: 564,
        isFinalPass: false,
      })
    ).toEqual([]);

    // Isolated 60s seek island [120, 180] of a 564s video -> suppress premature segments
    expect(
      stabilizeStreamingSegments({
        existing: [],
        incoming: [hallucinatedMidBatch],
        islandStart: 120,
        islandEnd: 180,
        totalDuration: 564,
        isFinalPass: false,
      })
    ).toEqual([]);

    // Short 60s video finished (isFinalPass=true) -> allow segment normally
    const shortVideoFinal = stabilizeStreamingSegments({
      existing: [],
      incoming: [hallucinatedPrefix],
      islandStart: 0,
      islandEnd: 60,
      totalDuration: 60,
      isFinalPass: true,
    });
    expect(shortVideoFinal).toHaveLength(1);
    expect(shortVideoFinal[0].start).toBe(19.5);
  });
});
