// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { PlayerUI } from "../src/content/player-ui";
import {
  findPrimaryMediaElement,
  findProgressBar,
  querySelectorAllDeep,
  TimelineCorrelationTracker,
} from "../src/core/progress-bar-finder";
import { DEFAULT_SETTINGS } from "../src/shared/categories";

function mockRect(
  el: Element,
  rect: { left: number; top: number; width: number; height: number }
): void {
  const domRect = {
    x: rect.left,
    y: rect.top,
    left: rect.left,
    top: rect.top,
    width: rect.width,
    height: rect.height,
    right: rect.left + rect.width,
    bottom: rect.top + rect.height,
    toJSON: () => rect,
  };
  Object.defineProperty(el, "getBoundingClientRect", {
    configurable: true,
    value: () => domRect,
  });
}

function setMediaProps(
  media: HTMLMediaElement,
  props: { duration: number; currentTime: number; paused?: boolean; readyState?: number; src?: string }
): void {
  Object.defineProperty(media, "duration", { configurable: true, value: props.duration });
  Object.defineProperty(media, "currentTime", {
    configurable: true,
    writable: true,
    value: props.currentTime,
  });
  Object.defineProperty(media, "paused", { configurable: true, value: props.paused ?? false });
  Object.defineProperty(media, "ended", { configurable: true, value: false });
  Object.defineProperty(media, "readyState", { configurable: true, value: props.readyState ?? 4 });
  if (props.src) {
    Object.defineProperty(media, "currentSrc", { configurable: true, value: props.src });
  }
}

describe("progress-bar-finder (generic heuristic player & scrubber discovery)", () => {
  beforeEach(() => {
    document.body.innerHTML = "";
  });

  it("discovers an ARIA slider progress bar while ignoring volume sliders and top banners", () => {
    const player = document.createElement("div");
    player.className = "generic-video-player";
    mockRect(player, { left: 0, top: 0, width: 1000, height: 560 });

    const video = document.createElement("video");
    mockRect(video, { left: 0, top: 0, width: 1000, height: 560 });
    setMediaProps(video, { duration: 600, currentTime: 150, src: "https://cdn.example.com/v.mp4" });

    // Decoy 1: top progress banner
    const topBanner = document.createElement("div");
    topBanner.className = "top-announcement-bar";
    mockRect(topBanner, { left: 20, top: 10, width: 960, height: 14 });

    // Decoy 2: volume slider
    const volSlider = document.createElement("div");
    volSlider.setAttribute("role", "slider");
    volSlider.setAttribute("aria-label", "Volume");
    volSlider.setAttribute("aria-valuemax", "100");
    volSlider.setAttribute("aria-valuenow", "80");
    mockRect(volSlider, { left: 100, top: 530, width: 80, height: 8 });

    // Real ARIA timeline slider
    const sliderWrap = document.createElement("div");
    mockRect(sliderWrap, { left: 20, top: 500, width: 960, height: 22 });

    const slider = document.createElement("div");
    slider.setAttribute("role", "slider");
    slider.setAttribute("aria-label", "Seek slider");
    slider.setAttribute("aria-valuemin", "0");
    slider.setAttribute("aria-valuemax", "600");
    slider.setAttribute("aria-valuenow", "150");
    slider.style.cursor = "pointer";
    mockRect(slider, { left: 20, top: 508, width: 960, height: 6 });

    sliderWrap.appendChild(slider);
    player.append(video, topBanner, volSlider, sliderWrap);
    document.body.appendChild(player);

    const foundMedia = findPrimaryMediaElement(document);
    expect(foundMedia).toBe(video);

    const result = findProgressBar(video);
    expect(result.isFallback).toBe(false);
    expect(result.strategy).toBe("aria-slider");
    expect(result.barElement).toBe(slider);
    expect(result.interactiveContainer).toBe(sliderWrap);
    expect(result.score).toBeGreaterThanOrEqual(80);
  });

  it("discovers semantic <input type='range'> and <progress> bars and mounts on parent wrapper", () => {
    const player = document.createElement("div");
    mockRect(player, { left: 0, top: 0, width: 800, height: 450 });

    const video = document.createElement("video");
    mockRect(video, { left: 0, top: 0, width: 800, height: 450 });
    setMediaProps(video, { duration: 300, currentTime: 90 });

    const rangeWrapper = document.createElement("div");
    rangeWrapper.className = "scrubber-wrap";
    mockRect(rangeWrapper, { left: 16, top: 416, width: 768, height: 18 });

    const rangeInput = document.createElement("input");
    rangeInput.type = "range";
    rangeInput.min = "0";
    rangeInput.max = "300";
    rangeInput.value = "90";
    mockRect(rangeInput, { left: 16, top: 420, width: 768, height: 10 });

    rangeWrapper.appendChild(rangeInput);
    player.append(video, rangeWrapper);
    document.body.appendChild(player);

    const resRange = findProgressBar(video);
    expect(resRange.isFallback).toBe(false);
    expect(resRange.strategy).toBe("semantic-input");
    expect(resRange.barElement).toBe(rangeWrapper);
    expect(resRange.interactiveContainer).toBe(rangeInput);

    // Replace with <progress> element
    rangeWrapper.innerHTML = "";
    const progressEl = document.createElement("progress");
    progressEl.max = 300;
    progressEl.value = 90;
    mockRect(progressEl, { left: 16, top: 422, width: 768, height: 8 });
    rangeWrapper.appendChild(progressEl);

    const resProg = findProgressBar(video);
    expect(resProg.isFallback).toBe(false);
    expect(resProg.strategy).toBe("semantic-input");
    expect(resProg.barElement).toBe(rangeWrapper);
    expect(resProg.interactiveContainer).toBe(progressEl);
  });

  it("discovers generic custom div-based players via geometry + two-tick temporal fill correlation", () => {
    const player = document.createElement("div");
    mockRect(player, { left: 0, top: 0, width: 960, height: 540 });

    const video = document.createElement("video");
    mockRect(video, { left: 0, top: 0, width: 960, height: 540 });
    setMediaProps(video, { duration: 200, currentTime: 20 });

    // Generic obfuscated custom player bar (no ARIA, no descriptive class names)
    const controls = document.createElement("div");
    mockRect(controls, { left: 0, top: 480, width: 960, height: 60 });

    const bar = document.createElement("div");
    bar.className = "x9a2";
    bar.style.cursor = "pointer";
    mockRect(bar, { left: 20, top: 500, width: 920, height: 6 });

    const fill = document.createElement("div");
    fill.className = "x9a3";
    // Tick 1: currentTime = 20 / 200 = 10% -> fill width = 92px
    mockRect(fill, { left: 20, top: 500, width: 92, height: 6 });

    bar.appendChild(fill);
    controls.appendChild(bar);
    player.append(video, controls);
    document.body.appendChild(player);

    const tracker = new TimelineCorrelationTracker();
    // Tick 1
    tracker.sampleContainer(player, video);

    // Tick 2: playback advances to 80 / 200 = 40% -> fill scales with CSS scaleX(0.4)
    (video as unknown as { currentTime: number }).currentTime = 80;
    mockRect(fill, { left: 20, top: 500, width: 920, height: 6 });
    fill.style.transform = "scaleX(0.40)";
    const bonuses = tracker.sampleContainer(player, video);

    expect(bonuses.get(bar)).toBeGreaterThanOrEqual(22);

    const found = findProgressBar(video, { correlationBonuses: bonuses });
    expect(found.isFallback).toBe(false);
    expect(found.strategy).toBe("temporal-correlation");
    expect(found.barElement).toBe(bar);
    expect(found.score).toBeGreaterThanOrEqual(70);
  });

  it("discovers <video> and progress bar inside an open ShadowDOM tree", () => {
    const host = document.createElement("div");
    mockRect(host, { left: 0, top: 0, width: 800, height: 450 });
    document.body.appendChild(host);

    const shadow = host.attachShadow({ mode: "open" });
    const wrapper = document.createElement("div");
    mockRect(wrapper, { left: 0, top: 0, width: 800, height: 450 });

    const video = document.createElement("video");
    mockRect(video, { left: 0, top: 0, width: 800, height: 450 });
    setMediaProps(video, { duration: 400, currentTime: 100 });

    const scrubber = document.createElement("div");
    scrubber.setAttribute("role", "slider");
    scrubber.setAttribute("aria-valuemax", "400");
    scrubber.setAttribute("aria-valuenow", "100");
    mockRect(scrubber, { left: 10, top: 420, width: 780, height: 8 });

    wrapper.append(video, scrubber);
    shadow.appendChild(wrapper);

    expect(querySelectorAllDeep(document, "video")).toContain(video);
    expect(findPrimaryMediaElement(document)).toBe(video);

    const found = findProgressBar(video);
    expect(found.isFallback).toBe(false);
    expect(found.barElement).toBe(scrubber);
  });

  it("returns fallback-dock when only a native <video controls> element exists with no custom bar", () => {
    const wrapper = document.createElement("div");
    mockRect(wrapper, { left: 0, top: 0, width: 640, height: 360 });

    const video = document.createElement("video");
    video.controls = true;
    mockRect(video, { left: 0, top: 0, width: 640, height: 360 });
    setMediaProps(video, { duration: 240, currentTime: 30 });

    wrapper.appendChild(video);
    document.body.appendChild(wrapper);

    const found = findProgressBar(video);
    expect(found.isFallback).toBe(true);
    expect(found.strategy).toBe("fallback-dock");
    expect(found.barElement).toBeNull();
    expect(found.playerContainer).toBe(wrapper);
  });

  it("discovers auto-hidden (visibility: hidden) primary bar with nested scaleX fill plus secondary bottom ambient bar", () => {
    const player = document.createElement("div");
    mockRect(player, { left: 0, top: 100, width: 880, height: 495 });

    const video = document.createElement("video");
    mockRect(video, { left: 0, top: 100, width: 880, height: 495 });
    setMediaProps(video, { duration: 200, currentTime: 20 });

    // Auto-hidden main control progress bar (visibility: hidden when mouse is idle)
    const progWrap = document.createElement("div");
    progWrap.className = "video-scrubber-wrap";
    progWrap.style.visibility = "hidden";
    progWrap.style.cursor = "pointer";
    mockRect(progWrap, { left: 12, top: 535, width: 856, height: 10 });

    const progBar = document.createElement("div");
    progBar.className = "video-scrubber-track";
    progBar.style.visibility = "hidden";
    progBar.style.cursor = "pointer";
    progBar.style.overflow = "hidden";
    mockRect(progBar, { left: 12, top: 538, width: 856, height: 4 });

    const fill = document.createElement("div");
    fill.className = "video-scrubber-fill";
    fill.style.transform = "scaleX(0.10)";
    mockRect(fill, { left: 12, top: 538, width: 86, height: 4 });

    progBar.appendChild(fill);
    progWrap.appendChild(progBar);

    // Secondary thin bottom ambient progress bar shown while idle
    const miniWrap = document.createElement("div");
    miniWrap.className = "video-mini-progress";
    mockRect(miniWrap, { left: 0, top: 593, width: 880, height: 2 });

    const miniFill = document.createElement("div");
    miniFill.style.transform = "scaleX(0.10)";
    mockRect(miniFill, { left: 0, top: 593, width: 88, height: 2 });
    miniWrap.appendChild(miniFill);

    // Decoy: bottom caption / subtitle line with visible text
    const captionLine = document.createElement("div");
    captionLine.className = "center-caption-line";
    captionLine.textContent = "Sample subtitle text";
    mockRect(captionLine, { left: 100, top: 515, width: 680, height: 22 });

    // Decoy: bottom input toolbar containing text input & button
    const inputBar = document.createElement("div");
    inputBar.className = "player-input-wrap";
    mockRect(inputBar, { left: 0, top: 555, width: 880, height: 32 });
    const textInput = document.createElement("input");
    textInput.type = "text";
    inputBar.appendChild(textInput);

    player.append(video, progWrap, miniWrap, captionLine, inputBar);
    document.body.appendChild(player);

    const found = findProgressBar(video);
    expect(found.isFallback).toBe(false);
    expect(found.barElement).toBe(progBar);
    expect(found.interactiveContainer).toBe(progWrap);
    expect(found.secondaryBars).toEqual([miniWrap]);
  });

  it("keeps primary interactive bar above thin ambient bar even when both receive full temporal correlation inside a shared control bar", () => {
    const player = document.createElement("div");
    mockRect(player, { left: 40, top: 100, width: 960, height: 540 });

    const video = document.createElement("video");
    mockRect(video, { left: 40, top: 100, width: 960, height: 540 });
    setMediaProps(video, { duration: 350, currentTime: 35 });

    // Shared control container with toolbar buttons (height 36px)
    const controlsBar = document.createElement("div");
    controlsBar.className = "controls-bar";
    mockRect(controlsBar, { left: 40, top: 604, width: 960, height: 36 });
    const playBtn = document.createElement("button");
    playBtn.textContent = "Play";
    controlsBar.appendChild(playBtn);

    // Main auto-hidden interactive scrubber (4px tall, expands to 6px on hover)
    const progWrap = document.createElement("div");
    progWrap.className = "timeline-wrap";
    progWrap.style.visibility = "hidden";
    progWrap.style.cursor = "pointer";
    mockRect(progWrap, { left: 52, top: 586, width: 936, height: 10 });

    const progTrack = document.createElement("div");
    progTrack.className = "timeline-track";
    progTrack.style.visibility = "hidden";
    progTrack.style.cursor = "pointer";
    progTrack.style.overflow = "hidden";
    mockRect(progTrack, { left: 52, top: 586, width: 936, height: 4 });

    const mainFill = document.createElement("div");
    mainFill.style.transform = "scaleX(0.10)";
    mockRect(mainFill, { left: 52, top: 586, width: 94, height: 4 });
    progTrack.appendChild(mainFill);
    progWrap.appendChild(progTrack);

    // Ambient 2px mini bottom strip (visible when idle, hidden on hover)
    const ambientArea = document.createElement("div");
    ambientArea.className = "ambient-progress-area";
    mockRect(ambientArea, { left: 40, top: 638, width: 960, height: 2 });

    const ambientWrap = document.createElement("div");
    ambientWrap.className = "ambient-progress-wrap";
    mockRect(ambientWrap, { left: 40, top: 638, width: 960, height: 2 });

    const ambientTrack = document.createElement("div");
    ambientTrack.className = "timeline-track";
    ambientTrack.style.overflow = "hidden";
    mockRect(ambientTrack, { left: 40, top: 638, width: 960, height: 2 });

    const ambientFill = document.createElement("div");
    ambientFill.style.transform = "scaleX(0.10)";
    mockRect(ambientFill, { left: 40, top: 638, width: 96, height: 2 });
    ambientTrack.appendChild(ambientFill);
    ambientWrap.appendChild(ambientTrack);
    ambientArea.appendChild(ambientWrap);

    controlsBar.append(progWrap, ambientArea);
    player.append(video, controlsBar);
    document.body.appendChild(player);

    // Simulate two-tick temporal correlation giving +32 to BOTH main & ambient tracks
    const bonuses = new WeakMap<HTMLElement, number>();
    bonuses.set(progTrack, 32);
    bonuses.set(ambientTrack, 32);

    const foundIdle = findProgressBar(video, { correlationBonuses: bonuses });
    expect(foundIdle.isFallback).toBe(false);
    expect(foundIdle.barElement).toBe(progTrack);
    expect(foundIdle.interactiveContainer).toBe(progWrap);
    expect(foundIdle.interactiveContainer).not.toBe(controlsBar);
    expect(foundIdle.secondaryBars).toEqual([ambientTrack]);

    // Simulate hover state: main bar becomes visible & expands to 6px, ambient strip hides
    progWrap.style.visibility = "visible";
    progTrack.style.visibility = "visible";
    mockRect(progTrack, { left: 52, top: 585, width: 936, height: 6 });
    ambientTrack.style.visibility = "hidden";

    const foundHovered = findProgressBar(video, { correlationBonuses: bonuses });
    expect(foundHovered.isFallback).toBe(false);
    expect(foundHovered.barElement).toBe(progTrack);
    expect(foundHovered.interactiveContainer).toBe(progWrap);
    expect(foundHovered.secondaryBars).toEqual([ambientTrack]);
  });

  it("renders inline fallback bar flush inside <video> bottom edge (not below video) when container includes a lower toolbar", () => {
    const container = document.createElement("div");
    container.className = "player-container";
    mockRect(container, { left: 40, top: 100, width: 960, height: 580 });

    const video = document.createElement("video");
    video.controls = true;
    mockRect(video, { left: 40, top: 100, width: 960, height: 540 });
    setMediaProps(video, { duration: 300, currentTime: 60 });

    const lowerToolbar = document.createElement("div");
    lowerToolbar.className = "player-footer-bar";
    lowerToolbar.textContent = "Actions";
    mockRect(lowerToolbar, { left: 40, top: 640, width: 960, height: 40 });

    container.append(video, lowerToolbar);
    document.body.appendChild(container);

    const ui = new PlayerUI();
    ui.attachMedia(video);
    ui.renderSegments(
      [
        {
          id: "seg-1",
          category: "sponsor",
          start: 100,
          end: 130,
          confidence: 0.91,
          reason: "sponsor read",
          source: "local-onnx",
        },
      ],
      300,
      DEFAULT_SETTINGS,
      [{ start: 0, end: 300 }]
    );

    // Must never create the old separate floating dock card
    expect(document.querySelector(".ssn-fallback-dock")).toBeNull();

    const fallbackBar = container.querySelector<HTMLElement>(".ssn-fallback-bar");
    expect(fallbackBar).not.toBeNull();
    // Anchored flush along <video>'s bottom inside edge (40px above container bottom)
    expect(fallbackBar?.style.left).toBe("0px");
    expect(fallbackBar?.style.bottom).toBe("40px");
    expect(fallbackBar?.style.width).toBe("960px");
    expect(fallbackBar?.querySelector(".ssn-segment-bar")).not.toBeNull();

    ui.destroy();
  });

  it("stops container resolution at the tightest player root and avoids eager DOM writes on attachMedia", () => {
    // Outer page layout shell that must NEVER be mutated by extension overlays
    const appShell = document.createElement("div");
    appShell.id = "app-shell";
    mockRect(appShell, { left: 40, top: 100, width: 960, height: 580 });

    const playerFrame = document.createElement("div");
    playerFrame.className = "player-frame";
    mockRect(playerFrame, { left: 40, top: 100, width: 960, height: 580 });

    const playerStage = document.createElement("div");
    playerStage.className = "player-stage";
    mockRect(playerStage, { left: 40, top: 100, width: 960, height: 540 });

    const videoWrap = document.createElement("div");
    mockRect(videoWrap, { left: 40, top: 100, width: 960, height: 540 });
    const video = document.createElement("video");
    mockRect(video, { left: 40, top: 100, width: 960, height: 540 });
    setMediaProps(video, { duration: 240, currentTime: 10 });
    videoWrap.appendChild(video);

    const progBar = document.createElement("div");
    progBar.className = "player-progress-bar";
    progBar.style.cursor = "pointer";
    mockRect(progBar, { left: 50, top: 610, width: 940, height: 4 });

    playerStage.append(videoWrap, progBar);
    playerFrame.appendChild(playerStage);
    appShell.appendChild(playerFrame);
    document.body.appendChild(appShell);

    const found = findProgressBar(video);
    expect(found.playerContainer).toBe(playerStage);
    expect(found.playerContainer).not.toBe(appShell);

    // Attaching media with no active notice must not inject any DOM nodes into the page
    const ui = new PlayerUI();
    ui.attachMedia(video);
    expect(document.querySelectorAll("[data-ssn-owned]").length).toBe(0);
    expect(appShell.children.length).toBe(1);

    ui.destroy();
  });

  it("discovers YouTube multi-chapter progress bar cleanly, ignores scaleX play fills, and aligns overlay to slim visual track", () => {
    const moviePlayer = document.createElement("div");
    moviePlayer.id = "movie_player";
    moviePlayer.className = "html5-video-player";
    mockRect(moviePlayer, { left: 0, top: 0, width: 1280, height: 720 });

    const videoWrap = document.createElement("div");
    videoWrap.className = "html5-video-container";
    mockRect(videoWrap, { left: 0, top: 0, width: 1280, height: 720 });
    const video = document.createElement("video");
    video.className = "video-stream html5-main-video";
    mockRect(video, { left: 0, top: 0, width: 1280, height: 720 });
    setMediaProps(video, { duration: 600, currentTime: 240, src: "blob:https://www.youtube.com/1" });
    videoWrap.appendChild(video);

    const chromeBottom = document.createElement("div");
    chromeBottom.className = "ytp-chrome-bottom";
    mockRect(chromeBottom, { left: 12, top: 660, width: 1256, height: 60 });

    // Tall hit-target slider (18px high) wrapping slim 4px chapter tracks at bottom
    const barContainer = document.createElement("div");
    barContainer.className = "ytp-progress-bar-container";
    mockRect(barContainer, { left: 12, top: 660, width: 1256, height: 18 });

    const progressBar = document.createElement("div");
    progressBar.className = "ytp-progress-bar";
    progressBar.setAttribute("role", "slider");
    progressBar.setAttribute("aria-label", "Seek slider");
    progressBar.setAttribute("aria-valuemin", "0");
    progressBar.setAttribute("aria-valuemax", "600");
    progressBar.setAttribute("aria-valuenow", "240");
    progressBar.style.cursor = "pointer";
    mockRect(progressBar, { left: 12, top: 660, width: 1256, height: 18 });

    const chapters = document.createElement("div");
    chapters.className = "ytp-chapters-container";
    mockRect(chapters, { left: 12, top: 672, width: 1256, height: 4 });

    // Two chapters (each 50% width) with scaleX play/load fills inside
    for (let c = 0; c < 2; c++) {
      const ch = document.createElement("div");
      ch.className = "ytp-chapter-hover-container";
      mockRect(ch, { left: 12 + c * 628, top: 672, width: 628, height: 4 });
      const list = document.createElement("div");
      list.className = "ytp-progress-list";
      mockRect(list, { left: 12 + c * 628, top: 672, width: 628, height: 4 });
      const playFill = document.createElement("div");
      playFill.className = "ytp-play-progress";
      playFill.style.transform = c === 0 ? "scaleX(0.8)" : "scaleX(0)";
      mockRect(playFill, { left: 12 + c * 628, top: 672, width: 628, height: 4 });
      list.appendChild(playFill);
      ch.appendChild(list);
      chapters.appendChild(ch);
    }

    progressBar.appendChild(chapters);
    barContainer.appendChild(progressBar);
    chromeBottom.appendChild(barContainer);
    moviePlayer.append(videoWrap, chromeBottom);
    document.body.appendChild(moviePlayer);

    const found = findProgressBar(video);
    expect(found.isFallback).toBe(false);
    expect(found.playerContainer).toBe(moviePlayer);
    expect(found.barElement).toBe(progressBar);
    expect(found.secondaryBars ?? []).toEqual([]);

    // PlayerUI vertically aligns the overlay onto the 4px visual track inside the 18px slider hitbox
    const ui = new PlayerUI();
    ui.attachMedia(video);
    ui.renderSegments(
      [
        {
          id: "yt-seg-1",
          category: "sponsor",
          start: 120,
          end: 180,
          confidence: 0.95,
          reason: "sponsor",
          source: "local-onnx",
        },
      ],
      600,
      DEFAULT_SETTINGS,
      [{ start: 0, end: 600 }]
    );
    const overlay = progressBar.querySelector<HTMLElement>(".ssn-segment-overlay");
    expect(overlay).not.toBeNull();
    expect(overlay?.style.top).toBe("12px");
    expect(overlay?.style.height).toBe("4px");
    ui.destroy();
  });

  it("resolves theater/fullscreen pillarboxed player container for portrait videos and ignores off-screen Shorts videos", () => {
    // Portrait 9:16 video (405x720) centered inside 1920x720 theater player
    const theaterPlayer = document.createElement("div");
    theaterPlayer.id = "movie_player";
    mockRect(theaterPlayer, { left: 0, top: 0, width: 1920, height: 720 });

    const videoWrap = document.createElement("div");
    mockRect(videoWrap, { left: 757, top: 0, width: 405, height: 720 });
    const portraitVideo = document.createElement("video");
    mockRect(portraitVideo, { left: 757, top: 0, width: 405, height: 720 });
    setMediaProps(portraitVideo, { duration: 180, currentTime: 30, paused: false });
    videoWrap.appendChild(portraitVideo);

    const slider = document.createElement("div");
    slider.setAttribute("role", "slider");
    slider.setAttribute("aria-valuemax", "180");
    slider.setAttribute("aria-valuenow", "30");
    mockRect(slider, { left: 20, top: 680, width: 1880, height: 5 });

    theaterPlayer.append(videoWrap, slider);

    // Off-screen adjacent Shorts video (above viewport) that shouldn't beat the visible video
    const offscreenVideo = document.createElement("video");
    mockRect(offscreenVideo, { left: 0, top: -900, width: 500, height: 800 });
    setMediaProps(offscreenVideo, { duration: 60, currentTime: 0, paused: false });

    document.body.append(theaterPlayer, offscreenVideo);

    expect(findPrimaryMediaElement(document)).toBe(portraitVideo);
    const found = findProgressBar(portraitVideo);
    expect(found.isFallback).toBe(false);
    expect(found.playerContainer).toBe(theaterPlayer);
    expect(found.barElement).toBe(slider);
  });
});
