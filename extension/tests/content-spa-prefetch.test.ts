// @vitest-environment happy-dom
// @vitest-environment-options {"url":"https://video.example.com/video/first"}

import { afterEach, expect, it, vi } from "vitest";
import { DEFAULT_SETTINGS } from "../src/shared/categories";
import { MEDIA_HOOK_CHANNEL } from "../src/shared/messages";

vi.mock("../src/core/progress-bar-finder", () => ({
  findPrimaryMediaElement: () => document.querySelector("video"),
}));

vi.mock("../src/shared/storage", () => ({
  loadSettings: async () => ({ ...DEFAULT_SETTINGS, enabledSites: ["video.example.com"] }),
  saveSettings: vi.fn(),
}));

vi.mock("../src/content/player-ui", () => ({ PlayerUI: class {} }));
vi.mock("../src/content/skip-controller", () => ({
  SkipController: class {
    setNavigationSuspended = vi.fn();
    setAdSuspended = vi.fn();
    setSettings = vi.fn();
    setMedia = vi.fn();
    setPlaybackMonitor = vi.fn();
    setSegments = vi.fn();
    resetForNavigation = vi.fn();
    destroy = vi.fn();
  },
}));

function sendHookMessage(data: Record<string, unknown>): void {
  window.dispatchEvent(new MessageEvent("message", {
    source: window,
    data: { channel: MEDIA_HOOK_CHANNEL, ...data },
  }));
}

afterEach(() => {
  window.dispatchEvent(new Event("beforeunload"));
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("keeps valid audio candidates across SPA and in-place player swaps", async () => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date("2026-01-01T00:00:00Z"));
  vi.stubGlobal("chrome", {
    runtime: {
      sendMessage: vi.fn((_message, callback) => callback({ ok: false })),
      onMessage: { addListener: vi.fn() },
    },
  });
  const fetchMedia = vi.spyOn(window, "fetch").mockImplementation(async () =>
    new Response(null, { status: 404 })
  );
  const player = document.createElement("video");
  let source = "blob:https://video.example.com/first";
  let duration = 300;
  Object.defineProperties(player, {
    currentSrc: { get: () => source },
    duration: { get: () => duration },
    readyState: { value: 1 },
  });
  document.body.append(player);

  const stream = "https://cdn.example.com/tracks/shared-audio.m4s";
  const observeStream = (url = stream) => sendHookMessage({
    kind: "NETWORK_AUDIO_URL",
    url,
    requestRange: "bytes=0-65535",
    status: 206,
    contentType: "audio/mp4",
    timestamp: Date.now(),
    requestStartedAt: Date.now(),
  });

  await import("../src/content/index");
  document.dispatchEvent(new Event("DOMContentLoaded"));
  observeStream();
  await vi.advanceTimersByTimeAsync(500);
  expect(fetchMedia).toHaveBeenCalledTimes(1);

  window.history.pushState({}, "", "/video/second");
  sendHookMessage({ kind: "URL_CHANGED", method: "pushState" });
  await vi.advanceTimersByTimeAsync(2100);
  // A fresh byte-zero request is accepted once the old track's grace period expires.
  observeStream();
  await vi.advanceTimersByTimeAsync(50);
  expect(fetchMedia).toHaveBeenCalledTimes(1);

  source = "blob:https://video.example.com/second";
  player.dispatchEvent(new Event("emptied"));
  await vi.advanceTimersByTimeAsync(500);
  expect(fetchMedia).toHaveBeenCalledTimes(2);

  const preloadedStream = "https://cdn.example.com/tracks/preloaded-audio.m4s";
  player.dispatchEvent(new Event("emptied"));
  source = "blob:https://video.example.com/third";
  duration = 440;
  player.dispatchEvent(new Event("loadedmetadata"));
  observeStream(preloadedStream);
  await vi.advanceTimersByTimeAsync(650);
  expect(fetchMedia).toHaveBeenCalledTimes(2);

  // The player changes the media source before it updates the page URL.
  window.history.pushState({}, "", "/video/third");
  sendHookMessage({ kind: "URL_CHANGED", method: "pushState" });
  await vi.advanceTimersByTimeAsync(500);
  expect(fetchMedia).toHaveBeenCalledTimes(3);
  expect(fetchMedia.mock.calls[2][0]).toBe(preloadedStream);

  const samePageStream = "https://cdn.example.com/tracks/same-page-next-audio.m4s";
  observeStream("https://cdn.example.com/tracks/departing-audio.m4s");
  player.dispatchEvent(new Event("emptied"));
  source = "blob:https://video.example.com/fourth";
  duration = 550;
  player.dispatchEvent(new Event("loadedmetadata"));
  observeStream(samePageStream);
  // The queued Tier 1 upgrade must not run during the swap grace period.
  await vi.advanceTimersByTimeAsync(650);
  expect(fetchMedia).toHaveBeenCalledTimes(3);
  // Repeated metadata must keep the original swap deadline.
  player.dispatchEvent(new Event("loadedmetadata"));
  await vi.advanceTimersByTimeAsync(650);
  expect(fetchMedia).toHaveBeenCalledTimes(4);
  expect(fetchMedia.mock.calls[3][0]).toBe(samePageStream);
});
