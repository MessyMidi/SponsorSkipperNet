import { describe, expect, it } from "vitest";
import {
  isContainerDurationMismatch,
  isRetiredTrackRequestStale,
  selectDepartingTrackSignatures,
  shouldTreatReplaceStateAsBenign,
} from "../src/core/spa-navigation";

describe("spa-navigation isolation for continuous playback", () => {
  it("only treats same-path replaceState as benign when all HTML5/MSE media-unchanged signals agree", () => {
    // Truly benign query canonicalization on the same playing video
    expect(
      shouldTreatReplaceStateAsBenign({
        navTrigger: "replaceState",
        prevPathname: "/watch/episode",
        nextPathname: "/watch/episode",
        sameMediaElement: true,
        hasCurrentMediaKey: true,
        mediaSwapDetected: false,
        prevVideoSrc: "blob:https://video.example.com/aaa",
        currentVideoSrc: "blob:https://video.example.com/aaa",
        prevDuration: 300,
        currentDuration: 300,
        preNavMseSeq: 1,
        currentMseSeq: 1,
        hasNewObservedTrack: false,
        wasEnded: false,
      })
    ).toBe(true);

    // If `<video>` already fired `emptied` / swapped `blob:` src / incremented MSE / changed duration / ended -> NOT benign
    expect(
      shouldTreatReplaceStateAsBenign({
        navTrigger: "replaceState",
        prevPathname: "/watch/episode",
        nextPathname: "/watch/episode",
        sameMediaElement: true,
        hasCurrentMediaKey: true,
        mediaSwapDetected: true,
        prevVideoSrc: "blob:https://video.example.com/aaa",
        currentVideoSrc: "blob:https://video.example.com/aaa",
        prevDuration: 300,
        currentDuration: 300,
        preNavMseSeq: 1,
        currentMseSeq: 1,
        hasNewObservedTrack: false,
        wasEnded: false,
      })
    ).toBe(false);

    expect(
      shouldTreatReplaceStateAsBenign({
        navTrigger: "replaceState",
        prevPathname: "/watch/episode",
        nextPathname: "/watch/episode",
        sameMediaElement: true,
        hasCurrentMediaKey: true,
        mediaSwapDetected: false,
        prevVideoSrc: "blob:https://video.example.com/aaa",
        currentVideoSrc: "blob:https://video.example.com/bbb",
        prevDuration: 300,
        currentDuration: 300,
        preNavMseSeq: 1,
        currentMseSeq: 1,
        hasNewObservedTrack: false,
        wasEnded: false,
      })
    ).toBe(false);

    expect(
      shouldTreatReplaceStateAsBenign({
        navTrigger: "replaceState",
        prevPathname: "/watch/episode",
        nextPathname: "/watch/episode",
        sameMediaElement: true,
        hasCurrentMediaKey: true,
        mediaSwapDetected: false,
        prevVideoSrc: "blob:https://video.example.com/aaa",
        currentVideoSrc: "blob:https://video.example.com/aaa",
        prevDuration: 300,
        currentDuration: 420,
        preNavMseSeq: 1,
        currentMseSeq: 1,
        hasNewObservedTrack: false,
        wasEnded: false,
      })
    ).toBe(false);

    expect(
      shouldTreatReplaceStateAsBenign({
        navTrigger: "replaceState",
        prevPathname: "/watch/episode",
        nextPathname: "/watch/episode",
        sameMediaElement: true,
        hasCurrentMediaKey: true,
        mediaSwapDetected: false,
        prevVideoSrc: "blob:https://video.example.com/aaa",
        currentVideoSrc: "blob:https://video.example.com/aaa",
        prevDuration: 300,
        currentDuration: 300,
        preNavMseSeq: 1,
        currentMseSeq: 2,
        hasNewObservedTrack: false,
        wasEnded: false,
      })
    ).toBe(false);
  });

  it("retires departing video tracks while protecting preloaded incoming tracks when media swaps before URL update", () => {
    const firstSeen = new Map<string, number>([
      ["file:111111-audio-128k.m4s", 10_000],
      ["file:111111-video-1080p.m4s", 10_050],
      ["file:222222-audio-128k.m4s", 59_700],
    ]);

    const standard = selectDepartingTrackSignatures({
      preNavTracks: new Set(["file:111111-audio-128k.m4s", "file:111111-video-1080p.m4s"]),
      usedByPrevVideo: new Set(["file:111111-audio-128k.m4s"]),
      getTrackFirstObservedAt: (sig) => firstSeen.get(sig),
      transitionAtMs: 60_000,
      wasPreSwapped: false,
    });
    expect(standard).toEqual(new Set(["file:111111-audio-128k.m4s", "file:111111-video-1080p.m4s"]));

    const preSwapped = selectDepartingTrackSignatures({
      preNavTracks: new Set([
        "file:111111-audio-128k.m4s",
        "file:111111-video-1080p.m4s",
        "file:222222-audio-128k.m4s",
      ]),
      usedByPrevVideo: new Set(["file:111111-audio-128k.m4s"]),
      getTrackFirstObservedAt: (sig) => firstSeen.get(sig),
      transitionAtMs: 60_000,
      wasPreSwapped: true,
    });
    expect(preSwapped.has("file:111111-audio-128k.m4s")).toBe(true);
    expect(preSwapped.has("file:111111-video-1080p.m4s")).toBe(true);
    expect(preSwapped.has("file:222222-audio-128k.m4s")).toBe(false);
  });

  it("blocks stale/mid-file requests for retired tracks while allowing navigation back to the owner page", () => {
    const entry = {
      retiredAtMs: 100_000,
      ownerPageBase: "video.example.com/watch/ep1",
    };

    expect(
      isRetiredTrackRequestStale({
        entry,
        currentPageBase: "video.example.com/watch/ep2",
        url: "https://cdn.example.net/media/111111-audio-128k.m4s",
        requestRange: "bytes=0-65535",
        requestStartedAt: 99_500,
      })
    ).toBe(true);

    expect(
      isRetiredTrackRequestStale({
        entry,
        currentPageBase: "video.example.com/watch/ep2",
        url: "https://cdn.example.net/media/111111-audio-128k.m4s",
        requestRange: "bytes=524288-1048575",
        requestStartedAt: 120_000,
      })
    ).toBe(true);

    expect(
      isRetiredTrackRequestStale({
        entry,
        currentPageBase: "video.example.com/watch/ep1",
        url: "https://cdn.example.net/media/111111-audio-128k.m4s",
        requestRange: "bytes=0-65535",
        requestStartedAt: 100_400,
      })
    ).toBe(false);

    expect(
      isRetiredTrackRequestStale({
        entry,
        currentPageBase: "video.example.com/playlist?item=ep1",
        url: "https://cdn.example.net/media/111111-audio-128k.m4s",
        requestRange: "bytes=0-65535",
        requestStartedAt: 105_000,
      })
    ).toBe(false);
  });

  it("detects container duration mismatches against the active video element", () => {
    expect(isContainerDurationMismatch(6088, 1266, true)).toBe(true);
    expect(isContainerDurationMismatch(164, 2503, true)).toBe(true);
    expect(isContainerDurationMismatch(164, 2503, false)).toBe(false);
    expect(isContainerDurationMismatch(1267.5, 1266, true)).toBe(false);
    expect(isContainerDurationMismatch(12, 10, true)).toBe(false);
    expect(isContainerDurationMismatch(600, 0, true)).toBe(false);
  });
});
