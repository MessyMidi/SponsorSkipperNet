import { describe, expect, it } from "vitest";
import {
  clampSeekTarget,
  computeNextBoundaryDelayMs,
  createInitialSkipState,
  evaluateSkipStep,
  findUpcomingAutoSkipCandidate,
  markSegmentsUndone,
} from "../src/core/skip-engine";
import { DEFAULT_SETTINGS } from "../src/shared/categories";
import type { ExtensionSettings, SponsorSegment } from "../src/shared/types";

function makeSeg(overrides: Partial<SponsorSegment> = {}): SponsorSegment {
  return {
    id: overrides.id ?? "sponsor-100-500",
    category: overrides.category ?? "sponsor",
    start: overrides.start ?? 10,
    end: overrides.end ?? 50,
    confidence: overrides.confidence ?? 0.95,
    reason: overrides.reason ?? "Sponsor read",
    source: overrides.source ?? "local-onnx",
  };
}

function makeSettings(overrides: Partial<ExtensionSettings> = {}): ExtensionSettings {
  return {
    ...DEFAULT_SETTINGS,
    ...overrides,
    categories: {
      ...DEFAULT_SETTINGS.categories,
      ...(overrides.categories ?? {}),
    },
  };
}

describe("skip-engine", () => {
  it("auto-skips sponsor segment during normal playback", () => {
    const seg = makeSeg({ start: 60, end: 110 });
    const settings = makeSettings();
    let state = createInitialSkipState();

    const step1 = evaluateSkipStep({
      time: 59.5,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: false,
      segments: [seg],
      settings,
      state,
    });
    expect(step1.directive.kind).toBe("none");
    state = step1.nextState;

    const step2 = evaluateSkipStep({
      time: 60.1,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: false,
      segments: [seg],
      settings,
      state,
    });
    expect(step2.directive.kind).toBe("auto_skip");
    if (step2.directive.kind === "auto_skip") {
      expect(step2.directive.targetTime).toBe(110);
      expect(step2.directive.undoStartTime).toBe(60);
    }
  });

  it("prevents re-skip loop after user clicks Undo until playback exits segment", () => {
    const seg = makeSeg({ start: 60, end: 110 });
    const settings = makeSettings();
    let state = createInitialSkipState();

    const skipped = evaluateSkipStep({
      time: 60.2,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: false,
      segments: [seg],
      settings,
      state,
    });
    expect(skipped.directive.kind).toBe("auto_skip");

    state = markSegmentsUndone(skipped.nextState, [seg], [seg]);
    const afterUndo = evaluateSkipStep({
      time: 60.5,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: false,
      segments: [seg],
      settings,
      state,
    });
    expect(afterUndo.directive.kind).toBe("manual_prompt");

    const exited = evaluateSkipStep({
      time: 115,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: false,
      segments: [seg],
      settings,
      state: afterUndo.nextState,
    });
    expect(exited.directive.kind).toBe("none");

    const reEntered = evaluateSkipStep({
      time: 60.2,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: false,
      segments: [seg],
      settings,
      state: exited.nextState,
    });
    expect(reEntered.directive.kind).toBe("auto_skip");
  });

  it("does not immediately kick user out when user manually seeks inside an auto segment", () => {
    const seg = makeSeg({ start: 60, end: 110 });
    const settings = makeSettings({ skipOnSeekToSegment: false });
    const state = createInitialSkipState();

    const res = evaluateSkipStep({
      time: 75,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: true,
      segments: [seg],
      settings,
      state,
    });
    expect(res.directive.kind).toBe("manual_prompt");
  });

  it("merges chained/overlapping auto-skip segments into a single jump", () => {
    const s1 = makeSeg({ id: "s1", category: "sponsor", start: 60, end: 100 });
    const s2 = makeSeg({ id: "s2", category: "interaction", start: 99.8, end: 120 });
    const settings = makeSettings({
      categories: {
        ...DEFAULT_SETTINGS.categories,
        sponsor: "auto",
        interaction: "auto",
      },
    });

    const res = evaluateSkipStep({
      time: 60.1,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: false,
      segments: [s1, s2],
      settings,
      state: createInitialSkipState(),
    });
    expect(res.directive.kind).toBe("auto_skip");
    if (res.directive.kind === "auto_skip") {
      expect(res.directive.targetTime).toBe(120);
      expect(res.directive.segments.map((s) => s.id)).toEqual(["s1", "s2"]);
    }
  });

  it("does not auto-skip while paused or buffering", () => {
    const seg = makeSeg({ start: 60, end: 110 });
    const res = evaluateSkipStep({
      time: 65,
      duration: 300,
      paused: true,
      waiting: false,
      isUserSeek: false,
      segments: [seg],
      settings: makeSettings(),
      state: createInitialSkipState(),
    });
    expect(res.directive.kind).toBe("none");
  });

  it("clamps target time safely near EOF and computes adaptive boundary delay", () => {
    expect(clampSeekTarget(300, 300)).toBeCloseTo(299.9, 2);
    expect(clampSeekTarget(120, 300)).toBe(120);

    const seg = makeSeg({ start: 60, end: 100 });
    expect(computeNextBoundaryDelayMs(59.98, 1, false, false, [seg])).toBe(20);
    expect(computeNextBoundaryDelayMs(59.999, 2, false, false, [seg])).toBe(8);
    expect(computeNextBoundaryDelayMs(10, 1, false, false, [seg])).toBe(100);
  });

  it("demotes >=75% full-video sponsor spans to manual prompt instead of auto-jumping to EOF", () => {
    const fullAd = makeSeg({ id: "full-ad", start: 5, end: 295 });
    const res = evaluateSkipStep({
      time: 10,
      duration: 300,
      paused: false,
      waiting: false,
      isUserSeek: false,
      segments: [fullAd],
      settings: makeSettings(),
      state: createInitialSkipState(),
    });
    expect(res.directive.kind).toBe("manual_prompt");
  });

  it("detects upcoming auto-skip chains within the lead window and schedules wakeups", () => {
    const seg = makeSeg({ id: "up-1", start: 60, end: 90 });
    const settings = makeSettings({ advanceSkipNotice: true, skipNoticeDurationBeforeSec: 3 });
    const state = createInitialSkipState();

    expect(
      findUpcomingAutoSkipCandidate({
        time: 55,
        duration: 300,
        playbackRate: 1,
        paused: false,
        waiting: false,
        leadSec: 3,
        segments: [seg],
        settings,
        state,
      })
    ).toBeNull();

    const candidate = findUpcomingAutoSkipCandidate({
      time: 57.5,
      duration: 300,
      playbackRate: 1,
      paused: false,
      waiting: false,
      leadSec: 3,
      segments: [seg],
      settings,
      state,
    });
    expect(candidate).not.toBeNull();
    expect(candidate?.startTime).toBe(60);
    expect(candidate?.targetTime).toBe(90);

    // Boundary scheduler wakes right at preview start (60 - 3 = 57)
    expect(computeNextBoundaryDelayMs(56.97, 1, false, false, [seg], 3)).toBe(30);
  });
});
