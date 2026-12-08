// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { PlayerUI } from "../src/content/player-ui";
import { SkipController } from "../src/content/skip-controller";
import { SkipNoticeStack } from "../src/content/skip-notice-stack";
import {
  getNoticePresentation,
  NoticeClock,
  occupiedViewport,
  secondsUntilTime,
  STACK_MOTION,
  stackOffsets,
  UpcomingSkipDecision,
} from "../src/core/notice-model";
import { DEFAULT_SETTINGS } from "../src/shared/categories";
import type { ExtensionSettings, SponsorSegment } from "../src/shared/types";

function makeSeg(overrides: Partial<SponsorSegment> = {}): SponsorSegment {
  return {
    id: overrides.id ?? "seg-sponsor-1",
    category: overrides.category ?? "sponsor",
    start: overrides.start ?? 60,
    end: overrides.end ?? 90,
    confidence: overrides.confidence ?? 0.96,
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

function mockRect(el: HTMLElement, rect: Partial<DOMRect>): void {
  const full = {
    x: rect.left ?? 0,
    y: rect.top ?? 0,
    left: rect.left ?? 0,
    top: rect.top ?? 0,
    width: rect.width ?? 0,
    height: rect.height ?? 0,
    right: (rect.left ?? 0) + (rect.width ?? 0),
    bottom: (rect.top ?? 0) + (rect.height ?? 0),
    toJSON: () => ({}),
  } as DOMRect;
  vi.spyOn(el, "getBoundingClientRect").mockReturnValue(full);
}

function createPlayerFixture(width = 960, height = 540): {
  container: HTMLDivElement;
  video: HTMLVideoElement;
  setTime: (t: number) => void;
  setPaused: (p: boolean) => void;
} {
  const container = document.createElement("div");
  container.id = "movie_player";
  document.body.appendChild(container);
  mockRect(container, { left: 0, top: 0, width, height });

  const video = document.createElement("video");
  container.appendChild(video);
  mockRect(video, { left: 0, top: 0, width, height });

  // Add a dummy ARIA slider so resolvePlayerContainer locks onto container
  const slider = document.createElement("div");
  slider.setAttribute("role", "slider");
  slider.setAttribute("aria-valuemax", "300");
  container.appendChild(slider);
  mockRect(slider, { left: 12, top: height - 44, width: width - 24, height: 6 });

  let currentTime = 0;
  let paused = false;
  Object.defineProperty(video, "duration", { configurable: true, get: () => 300 });
  Object.defineProperty(video, "playbackRate", { configurable: true, get: () => 1 });
  Object.defineProperty(video, "seeking", { configurable: true, get: () => false });
  Object.defineProperty(video, "paused", { configurable: true, get: () => paused });
  Object.defineProperty(video, "currentTime", {
    configurable: true,
    get: () => currentTime,
    set: (v: number) => {
      currentTime = v;
    },
  });

  return {
    container,
    video,
    setTime: (t: number) => {
      currentTime = t;
    },
    setPaused: (p: boolean) => {
      paused = p;
    },
  };
}

describe("notice-model", () => {
  it("maps notice visibility modes to collapsed/faded presentation", () => {
    expect(getNoticePresentation("full", "skipped")).toEqual({ collapsed: false, faded: false });
    expect(getNoticePresentation("mini-auto", "skipped")).toEqual({ collapsed: true, faded: false });
    expect(getNoticePresentation("mini-auto", "pending")).toEqual({ collapsed: false, faded: false });
    expect(getNoticePresentation("faded-auto", "skipped")).toEqual({ collapsed: true, faded: true });
    expect(getNoticePresentation("faded-auto", "upcoming")).toEqual({ collapsed: true, faded: false });
    expect(getNoticePresentation("faded-auto", "pending")).toEqual({ collapsed: true, faded: false });
    expect(getNoticePresentation("faded-all", "pending")).toEqual({ collapsed: true, faded: true });
  });

  it("tracks elapsed display time cleanly across pauses in NoticeClock", () => {
    let now = 1000;
    const clock = new NoticeClock(4000, () => now);
    now = 2500;
    expect(clock.read()).toBe(2500);
    clock.setPaused(true);
    now = 9000;
    expect(clock.read()).toBe(2500);
    clock.setPaused(false);
    now = 10000;
    expect(clock.read()).toBe(1500);
  });

  it("computes rate-adjusted media countdown seconds and stack geometry", () => {
    expect(secondsUntilTime(57.1, 1, 60)).toBe(3);
    expect(secondsUntilTime(57.1, 2, 60)).toBe(2);
    expect(secondsUntilTime(61, 1, 60)).toBe(0);

    expect(
      stackOffsets(
        [
          { header: 40, detailGap: 0 },
          { header: 40, detailGap: 30 },
          { header: 40, detailGap: 0 },
        ],
        34,
        6
      )
    ).toEqual([34, 110, 156]);

    const vp = occupiedViewport(400, [{ top: 320, bottom: 360 }], 56);
    expect(vp).toEqual({ top: 320, bottom: 40 });
  });

  it("scopes UpcomingSkipDecision cancellations per media key", () => {
    const decision = new UpcomingSkipDecision();
    decision.set("video-a", ["s1"], false);
    expect(decision.isCancelled("video-a", ["s1"])).toBe(true);
    expect(decision.consume("video-a", ["s1"])).toBe(true);
    expect(decision.isCancelled("video-a", ["s1"])).toBe(false);

    decision.set("video-a", ["s1"], false);
    expect(decision.isCancelled("video-b", ["s1"])).toBe(false);
  });
});

describe("SkipNoticeStack DOM behavior", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    document.body.innerHTML = "";
  });

  afterEach(() => {
    vi.useRealTimers();
    document.body.innerHTML = "";
  });

  it("renders stacked card structure, updates in place without re-animating, and supports countdown click-to-stop", () => {
    const { container, video } = createPlayerFixture(960, 540);
    const stack = new SkipNoticeStack();
    stack.updateHost(container, video, null);

    const onAction = vi.fn();
    const onClose = vi.fn();
    const onAutoClose = vi.fn();
    const onHideForever = vi.fn();

    stack.upsertNotice({
      id: "seg-1",
      kind: "skipped",
      segments: [makeSeg({ id: "seg-1" })],
      durationSec: 4,
      visibilityMode: "faded-auto",
      showKeybindHint: true,
      media: video,
      onAction,
      onClose,
      onAutoClose,
      onHideForever,
    });

    const card = container.querySelector<HTMLElement>(".ssn-stack-card");
    expect(card).not.toBeNull();
    expect(card?.classList.contains("ssn-stack-arriving")).toBe(true);
    expect(card?.querySelector(".ssn-notice-panel")?.classList.contains("ssn-notice-faded")).toBe(true);
    expect(card?.querySelector(".ssn-notice-title")?.textContent).toBe("Skipped Sponsor");
    expect(card?.querySelector(".ssn-notice-action")?.textContent).toBe("Undo (Enter)");
    expect(card?.querySelector(".ssn-countdown-text")?.textContent).toBe("4s");

    // Advance past arrival animation
    vi.advanceTimersByTime(STACK_MOTION.move + 50);
    expect(card?.classList.contains("ssn-stack-arriving")).toBe(false);

    // Click countdown badge to manually stop auto-dismiss timer
    const countdownBtn = card?.querySelector<HTMLButtonElement>(".ssn-notice-countdown");
    countdownBtn?.click();
    expect(card?.querySelector(".ssn-countdown-stopped")?.classList.contains("ssn-hidden")).toBe(false);

    // Even after 10 seconds, manually stopped notice remains open
    vi.advanceTimersByTime(10_000);
    expect(onAutoClose).not.toHaveBeenCalled();
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);

    // Clicking countdown again resumes timer
    countdownBtn?.click();
    expect(card?.querySelector(".ssn-countdown-stopped")?.classList.contains("ssn-hidden")).toBe(true);

    // In-place update does not replay arrival animation or duplicate DOM card
    stack.upsertNotice({
      id: "seg-1",
      kind: "undone",
      segments: [makeSeg({ id: "seg-1" })],
      durationSec: 4,
      visibilityMode: "faded-auto",
      showKeybindHint: true,
      media: video,
      playbackEnd: 90,
      onAction,
      onClose,
      onAutoClose,
    });
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);
    expect(card?.classList.contains("ssn-stack-arriving")).toBe(false);
    expect(card?.querySelector(".ssn-notice-title")?.textContent).toBe("Skip Sponsor?");
    expect(card?.querySelector(".ssn-notice-panel")?.classList.contains("ssn-notice-faded")).toBe(false);

    // Hide button triggers callback
    stack.upsertNotice({
      id: "seg-1",
      kind: "skipped",
      segments: [makeSeg({ id: "seg-1" })],
      durationSec: 4,
      visibilityMode: "faded-auto",
      showKeybindHint: true,
      media: video,
      onAction,
      onClose,
      onAutoClose,
      onHideForever,
    });
    card?.querySelector<HTMLButtonElement>(".ssn-detail-hide")?.click();
    expect(onHideForever).toHaveBeenCalledTimes(1);

    stack.destroy();
  });

  it("stacks multiple cards bottom-to-top and shows +N overflow badge when height is tight", () => {
    const { container, video } = createPlayerFixture(420, 170);
    const stack = new SkipNoticeStack();
    stack.updateHost(container, video, null);

    for (let i = 1; i <= 3; i++) {
      stack.upsertNotice({
        id: `seg-${i}`,
        kind: "pending",
        segments: [makeSeg({ id: `seg-${i}`, start: i * 10, end: i * 10 + 15 })],
        durationSec: 4,
        visibilityMode: "faded-auto",
        media: video,
        playbackEnd: i * 10 + 15,
        onAction: vi.fn(),
        onClose: vi.fn(),
        onAutoClose: vi.fn(),
      });
    }

    const cards = Array.from(container.querySelectorAll<HTMLElement>(".ssn-stack-card"));
    expect(cards.length).toBe(3);
    expect(container.querySelector(".ssn-notice-stack")?.classList.contains("ssn-compact")).toBe(true);

    const folded = cards.filter((c) => c.classList.contains("ssn-stack-folded"));
    expect(folded.length).toBeGreaterThan(0);

    const visibleBadge = cards
      .map((c) => c.querySelector<HTMLButtonElement>(".ssn-stack-count"))
      .find((b) => b && !b.hidden);
    expect(visibleBadge?.textContent).toBe(`+${folded.length}`);

    stack.destroy();
  });
});

describe("SkipController notice lifecycle", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    document.body.innerHTML = "";
  });

  afterEach(() => {
    vi.useRealTimers();
    document.body.innerHTML = "";
  });

  it("shows upcoming preview before auto-skip and transitions the same card in-place to Skipped -> Undone -> Skipped", () => {
    const { container, video, setTime } = createPlayerFixture(960, 540);
    const ui = new PlayerUI();
    const saved = vi.fn();
    const controller = new SkipController(
      ui,
      makeSettings({ advanceSkipNotice: true, skipNoticeDurationBeforeSec: 3 }),
      saved
    );

    const seg = makeSeg({ id: "sp-1", start: 60, end: 90 });
    controller.setMedia(video, "video-1");
    controller.setSegments([seg], 300, [{ start: 0, end: 300 }]);

    // 2.2s before start -> upcoming notice appears
    setTime(57.8);
    video.dispatchEvent(new Event("timeupdate"));

    const card = container.querySelector<HTMLElement>(".ssn-stack-card");
    expect(card).not.toBeNull();
    expect(card?.dataset.noticeId).toBe("sp-1");
    expect(card?.querySelector(".ssn-notice-title")?.textContent).toBe("Skipping Sponsor soon");
    expect(card?.querySelector(".ssn-notice-action")?.textContent).toBe("Don't Skip (Enter)");
    expect(card?.querySelector(".ssn-countdown-text")?.textContent).toBe("3s");

    // Enter segment -> auto-skips to 90s and updates same card in-place
    setTime(60.1);
    video.dispatchEvent(new Event("timeupdate"));

    expect(video.currentTime).toBe(90);
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);
    expect(card?.querySelector(".ssn-notice-title")?.textContent).toBe("Skipped Sponsor");
    expect(card?.querySelector(".ssn-notice-action")?.textContent).toBe("Undo (Enter)");

    // Press Enter to Undo -> seeks back to ~60.05s and flips card to undone
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    expect(video.currentTime).toBeGreaterThanOrEqual(60);
    expect(video.currentTime).toBeLessThan(61);
    expect(card?.querySelector(".ssn-notice-title")?.textContent).toBe("Skip Sponsor?");
    expect(card?.querySelector(".ssn-notice-action")?.textContent).toBe("Re-skip (Enter)");

    // Press Enter again to Re-skip -> jumps back to 90s
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    expect(video.currentTime).toBe(90);
    expect(card?.querySelector(".ssn-notice-title")?.textContent).toBe("Skipped Sponsor");

    controller.destroy();
  });

  it("cancels upcoming auto-skip when user clicks Don't Skip before segment start", () => {
    const { container, video, setTime } = createPlayerFixture(960, 540);
    const ui = new PlayerUI();
    const controller = new SkipController(
      ui,
      makeSettings({ advanceSkipNotice: true, skipNoticeDurationBeforeSec: 3 })
    );

    const seg = makeSeg({ id: "sp-cancel", start: 60, end: 90 });
    controller.setMedia(video, "video-cancel");
    controller.setSegments([seg], 300, [{ start: 0, end: 300 }]);

    setTime(58);
    video.dispatchEvent(new Event("timeupdate"));

    const actionBtn = container.querySelector<HTMLButtonElement>(".ssn-notice-action");
    expect(actionBtn?.textContent).toBe("Don't Skip (Enter)");
    actionBtn?.click();

    expect(container.querySelector(".ssn-notice-title")?.textContent).toBe("Skip Sponsor?");
    expect(container.querySelector(".ssn-notice-action")?.textContent).toBe("Skip Now (Enter)");

    // Crossing segment start must NOT auto-skip because user cancelled this visit
    setTime(60.2);
    video.dispatchEvent(new Event("timeupdate"));
    expect(video.currentTime).toBeCloseTo(60.2, 2);

    controller.destroy();
  });

  it("suppresses auto-skip notices when showSkipNotice is false while still keeping manual prompts", () => {
    const { container, video, setTime } = createPlayerFixture(960, 540);
    const ui = new PlayerUI();
    const controller = new SkipController(
      ui,
      makeSettings({ showSkipNotice: false, advanceSkipNotice: true })
    );

    const autoSeg = makeSeg({ id: "sp-auto", category: "sponsor", start: 20, end: 40 });
    const manualSeg = makeSeg({ id: "sp-manual", category: "selfpromo", start: 80, end: 100 });
    controller.setMedia(video, "video-quiet");
    controller.setSegments([autoSeg, manualSeg], 300, [{ start: 0, end: 300 }]);

    // Approaching and auto-skipping sponsor should NOT render a notice
    setTime(18);
    video.dispatchEvent(new Event("timeupdate"));
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(0);

    setTime(20.1);
    video.dispatchEvent(new Event("timeupdate"));
    expect(video.currentTime).toBe(40);
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(0);

    // Entering manual segment SHOULD still render prompt with live remaining countdown
    setTime(85);
    video.dispatchEvent(new Event("timeupdate"));
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);
    expect(container.querySelector(".ssn-notice-title")?.textContent).toBe("Skip Self-Promo?");
    expect(container.querySelector(".ssn-countdown-text")?.textContent).toBe("15s");

    controller.destroy();
  });

  it("updates an active manual intro notice in place when streaming inference refines its end time", () => {
    const { container, video, setTime } = createPlayerFixture(960, 540);
    const ui = new PlayerUI();
    const controller = new SkipController(ui, makeSettings());

    controller.setMedia(video, "video-streaming-intro");
    controller.setSegments(
      [makeSeg({ id: "intro-0-840", category: "intro", start: 0, end: 84, confidence: 0.72 })],
      300,
      [{ start: 0, end: 180 }]
    );

    setTime(12);
    video.dispatchEvent(new Event("timeupdate"));
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);
    expect(container.querySelector(".ssn-detail-meta")?.textContent).toContain("00:00 - 01:24");

    // Streaming final pass refines intro end from 84s to 66s (new segment ID)
    controller.setSegments(
      [makeSeg({ id: "intro-0-660", category: "intro", start: 0, end: 66, confidence: 0.75 })],
      300,
      [{ start: 0, end: 300 }]
    );

    // Must remain a single card updated in place with the refined range and skip target
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);
    expect(container.querySelector(".ssn-detail-meta")?.textContent).toContain("00:00 - 01:06");

    const skipBtn = container.querySelector<HTMLButtonElement>(".ssn-notice-action");
    skipBtn?.click();
    expect(video.currentTime).toBe(66);

    controller.destroy();
  });

  it("preserves Don't Skip decision and avoids duplicate upcoming notices when segment boundaries shift", () => {
    const { container, video, setTime } = createPlayerFixture(960, 540);
    const ui = new PlayerUI();
    const controller = new SkipController(
      ui,
      makeSettings({ advanceSkipNotice: true, skipNoticeDurationBeforeSec: 3 })
    );

    controller.setMedia(video, "video-upcoming-refine");
    controller.setSegments(
      [makeSeg({ id: "sponsor-600-900", category: "sponsor", start: 60, end: 90 })],
      300,
      [{ start: 0, end: 200 }]
    );

    setTime(58);
    video.dispatchEvent(new Event("timeupdate"));
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);

    // Streaming refinement shifts boundaries while upcoming notice is displayed
    controller.setSegments(
      [makeSeg({ id: "sponsor-605-880", category: "sponsor", start: 60.5, end: 88 })],
      300,
      [{ start: 0, end: 300 }]
    );
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);

    // User clicks Don't Skip, then another boundary refinement happens before playback enters
    container.querySelector<HTMLButtonElement>(".ssn-notice-action")?.click();
    controller.setSegments(
      [makeSeg({ id: "sponsor-608-875", category: "sponsor", start: 60.8, end: 87.5 })],
      300,
      [{ start: 0, end: 300 }]
    );

    setTime(61);
    video.dispatchEvent(new Event("timeupdate"));
    expect(video.currentTime).toBeCloseTo(61, 2);
    expect(container.querySelectorAll(".ssn-stack-card").length).toBe(1);

    controller.destroy();
  });
});
