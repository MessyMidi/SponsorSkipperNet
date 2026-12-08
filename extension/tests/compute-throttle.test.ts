import { describe, expect, it } from "vitest";
import {
  CATCH_UP_MAX_COOLDOWN_MS,
  computeChunkCooldownMs,
  computeContiguousLeadAhead,
  evaluateScanHoldState,
  MAX_CHUNK_COOLDOWN_MS,
  resolveEffectiveBackendPreference,
  resolvePacingHint,
} from "../src/core/compute-throttle";
import { DEFAULT_SETTINGS } from "../src/shared/categories";

describe("compute-throttle", () => {
  it("forces CPU WASM only in eco mode", () => {
    expect(
      resolveEffectiveBackendPreference({
        inferenceBackend: "auto",
        computeThrottleMode: "full",
      })
    ).toBe("auto");
    expect(
      resolveEffectiveBackendPreference({
        inferenceBackend: "webgpu",
        computeThrottleMode: "quiet",
      })
    ).toBe("webgpu");
    expect(
      resolveEffectiveBackendPreference({
        inferenceBackend: "webgpu",
        computeThrottleMode: "eco",
      })
    ).toBe("wasm");
  });

  it("resolves pacing presets and scales speed floor with playbackRate", () => {
    const full = resolvePacingHint({ ...DEFAULT_SETTINGS, computeThrottleMode: "full" }, 2, 0);
    expect(full.targetSpeed).toBe(0);
    expect(full.maxDutyCycle).toBe(1);
    expect(full.isCatchUp).toBe(false);

    const quiet1x = resolvePacingHint({ ...DEFAULT_SETTINGS, computeThrottleMode: "quiet" }, 1, 200);
    expect(quiet1x.targetSpeed).toBe(5);
    expect(quiet1x.maxDutyCycle).toBeCloseTo(0.2);
    expect(quiet1x.isCatchUp).toBe(false);

    const quiet3x = resolvePacingHint({ ...DEFAULT_SETTINGS, computeThrottleMode: "quiet" }, 3, 200);
    expect(quiet3x.targetSpeed).toBe(6);

    const eco2x = resolvePacingHint({ ...DEFAULT_SETTINGS, computeThrottleMode: "eco" }, 2, 40);
    expect(eco2x.targetSpeed).toBe(4);
    expect(eco2x.maxDutyCycle).toBeCloseTo(0.25);
    expect(eco2x.isCatchUp).toBe(true);

    const custom = resolvePacingHint(
      {
        ...DEFAULT_SETTINGS,
        computeThrottleMode: "custom",
        maxInferenceSpeed: 0,
        maxDutyCyclePct: 15,
        webgpuLowPower: true,
      },
      1,
      300
    );
    expect(custom.targetSpeed).toBe(0);
    expect(custom.maxDutyCycle).toBeCloseTo(0.15);
    expect(custom.webgpuLowPower).toBe(true);
  });

  it("computes chunk cooldown from both realtime speed cap and duty cycle", () => {
    // Unlimited -> 0ms
    expect(
      computeChunkCooldownMs(30, 100, {
        targetSpeed: 0,
        maxDutyCycle: 1,
        isCatchUp: false,
        webgpuLowPower: false,
      })
    ).toBe(0);

    // Fast desktop GPU: 30s chunk in 100ms at 5x realtime -> 5900ms cooldown (~1.7% GPU duty)
    expect(
      computeChunkCooldownMs(30, 100, {
        targetSpeed: 5,
        maxDutyCycle: 0.2,
        isCatchUp: false,
        webgpuLowPower: false,
      })
    ).toBe(5900);

    // Slower GPU: 30s chunk in 2000ms at 5x / 20% duty -> duty cycle demands 8000ms (> 4000ms pace)
    expect(
      computeChunkCooldownMs(30, 2000, {
        targetSpeed: 5,
        maxDutyCycle: 0.2,
        isCatchUp: false,
        webgpuLowPower: false,
      })
    ).toBe(8000);

    // Catch-up mode caps cooldown for responsive cold-start & seeks
    expect(
      computeChunkCooldownMs(30, 100, {
        targetSpeed: 5,
        maxDutyCycle: 0.2,
        isCatchUp: true,
        webgpuLowPower: false,
      })
    ).toBe(CATCH_UP_MAX_COOLDOWN_MS);

    // Respects hard upper bound
    expect(
      computeChunkCooldownMs(30, 5000, {
        targetSpeed: 1,
        maxDutyCycle: 0.05,
        isCatchUp: false,
        webgpuLowPower: false,
      })
    ).toBe(MAX_CHUNK_COOLDOWN_MS);
  });

  it("computes contiguous lead-ahead seconds accurately", () => {
    const info = computeContiguousLeadAhead([{ start: 0, end: 240 }], 60, 1200);
    expect(info.leadAheadSec).toBe(180);
    expect(info.coveredToEnd).toBe(false);

    const outside = computeContiguousLeadAhead([{ start: 0, end: 120 }], 300, 1200);
    expect(outside.leadAheadSec).toBe(0);
    expect(outside.coveredToEnd).toBe(false);

    const eof = computeContiguousLeadAhead([{ start: 0, end: 598 }], 500, 600);
    expect(eof.leadAheadSec).toBe(98);
    expect(eof.coveredToEnd).toBe(true);
  });

  it("holds and resumes cleanly for lookahead window with hysteresis and seek wake-up", () => {
    // Full video mode (lookaheadMinutes = 0) never holds
    const full = evaluateScanHoldState({
      playheadSec: 10,
      duration: 1800,
      playbackRate: 1,
      isVideoPaused: false,
      scannedRanges: [{ start: 0, end: 600 }],
      nextBatchStartSec: 600,
      nextBatchEndSec: 660,
      lookaheadMinutes: 0,
      pauseWhenVideoPaused: false,
      wasHoldingForLookahead: false,
    });
    expect(full.hold).toBe(false);

    // 5-min lookahead (300s): allows [240, 300] at playhead 10
    const allow = evaluateScanHoldState({
      playheadSec: 10,
      duration: 1800,
      playbackRate: 1,
      isVideoPaused: false,
      scannedRanges: [{ start: 0, end: 240 }],
      nextBatchStartSec: 240,
      nextBatchEndSec: 300,
      lookaheadMinutes: 5,
      pauseWhenVideoPaused: false,
      wasHoldingForLookahead: false,
    });
    expect(allow.hold).toBe(false);

    // 5-min lookahead: holds when next batch starts >= playhead + 300s
    const hold = evaluateScanHoldState({
      playheadSec: 10,
      duration: 1800,
      playbackRate: 1,
      isVideoPaused: false,
      scannedRanges: [{ start: 0, end: 360 }],
      nextBatchStartSec: 360,
      nextBatchEndSec: 420,
      lookaheadMinutes: 5,
      pauseWhenVideoPaused: false,
      wasHoldingForLookahead: false,
    });
    expect(hold.hold).toBe(true);
    expect(hold.reason).toBe("lookahead");

    // Hysteresis keeps holding while leadAheadSec (260s) >= resumeLeadSec (210s)
    const stayHeld = evaluateScanHoldState({
      playheadSec: 100,
      duration: 1800,
      playbackRate: 1,
      isVideoPaused: false,
      scannedRanges: [{ start: 0, end: 360 }],
      nextBatchStartSec: 360,
      nextBatchEndSec: 420,
      lookaheadMinutes: 5,
      pauseWhenVideoPaused: false,
      wasHoldingForLookahead: true,
    });
    expect(stayHeld.hold).toBe(true);

    // Resumes once playhead advances so leadAheadSec (180s) < resumeLeadSec (210s)
    const resume = evaluateScanHoldState({
      playheadSec: 180,
      duration: 1800,
      playbackRate: 1,
      isVideoPaused: false,
      scannedRanges: [{ start: 0, end: 360 }],
      nextBatchStartSec: 360,
      nextBatchEndSec: 420,
      lookaheadMinutes: 5,
      pauseWhenVideoPaused: false,
      wasHoldingForLookahead: true,
    });
    expect(resume.hold).toBe(false);

    // Seeking to unscanned 10:00 immediately wakes up
    const seekResume = evaluateScanHoldState({
      playheadSec: 600,
      duration: 1800,
      playbackRate: 1,
      isVideoPaused: false,
      scannedRanges: [{ start: 0, end: 360 }],
      nextBatchStartSec: 600,
      nextBatchEndSec: 660,
      lookaheadMinutes: 5,
      pauseWhenVideoPaused: false,
      wasHoldingForLookahead: true,
    });
    expect(seekResume.hold).toBe(false);

    // Wrap-around batch behind playhead holds when forward lookahead is satisfied
    const wrapHold = evaluateScanHoldState({
      playheadSec: 600,
      duration: 1200,
      playbackRate: 1,
      isVideoPaused: false,
      scannedRanges: [{ start: 600, end: 1200 }],
      nextBatchStartSec: 0,
      nextBatchEndSec: 60,
      lookaheadMinutes: 5,
      pauseWhenVideoPaused: false,
      wasHoldingForLookahead: false,
    });
    expect(wrapHold.hold).toBe(true);
    expect(wrapHold.reason).toBe("lookahead");
  });

  it("pauses when video is paused only after buffering >= 3 min ahead", () => {
    const tooEarly = evaluateScanHoldState({
      playheadSec: 10,
      duration: 1200,
      playbackRate: 1,
      isVideoPaused: true,
      scannedRanges: [{ start: 0, end: 120 }],
      nextBatchStartSec: 120,
      nextBatchEndSec: 180,
      lookaheadMinutes: 0,
      pauseWhenVideoPaused: true,
      wasHoldingForLookahead: false,
    });
    expect(tooEarly.hold).toBe(false);

    const buffered = evaluateScanHoldState({
      playheadSec: 10,
      duration: 1200,
      playbackRate: 1,
      isVideoPaused: true,
      scannedRanges: [{ start: 0, end: 240 }],
      nextBatchStartSec: 240,
      nextBatchEndSec: 300,
      lookaheadMinutes: 0,
      pauseWhenVideoPaused: true,
      wasHoldingForLookahead: false,
    });
    expect(buffered.hold).toBe(true);
    expect(buffered.reason).toBe("video_paused");
  });
});
