import { afterEach, describe, expect, it, vi } from "vitest";
import {
  mergeUrlNavTrigger,
  type UrlChangeBurst,
  UrlChangeDebouncer,
} from "../src/core/url-change-debouncer";

describe("UrlChangeDebouncer", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("coalesces rapid pushState + replaceState bursts and preserves the initial pre-burst snapshot", () => {
    vi.useFakeTimers();
    let seq = 1;
    const settled: UrlChangeBurst<{ seq: number }>[] = [];

    const debouncer = new UrlChangeDebouncer({
      delayMs: 450,
      captureSnapshot: () => ({ seq }),
      onSettled: (burst) => settled.push(burst),
    });

    debouncer.schedule("pushState");
    expect(debouncer.hasPending()).toBe(true);

    // Incoming SPA video initializes new tracks/MSE before site cleans URL via replaceState
    seq = 2;
    vi.advanceTimersByTime(120);
    debouncer.schedule("replaceState");

    // Not settled yet — timer reset on the replaceState event
    vi.advanceTimersByTime(400);
    expect(settled).toHaveLength(0);
    expect(debouncer.hasPending()).toBe(true);

    // Settles 450ms after the last event in the burst
    vi.advanceTimersByTime(50);
    expect(debouncer.hasPending()).toBe(false);
    expect(settled).toEqual([
      {
        method: "pushState",
        snapshot: { seq: 1 },
        eventCount: 2,
      },
    ]);
  });

  it("upgrades poll-detected URL changes to replaceState when URL_CHANGED(replaceState) arrives during debounce", () => {
    vi.useFakeTimers();
    const settled: UrlChangeBurst<string>[] = [];

    const debouncer = new UrlChangeDebouncer({
      delayMs: 450,
      captureSnapshot: () => "snap-a",
      onSettled: (burst) => settled.push(burst),
    });

    debouncer.schedule("poll");
    vi.advanceTimersByTime(20);
    debouncer.schedule("replaceState");
    vi.advanceTimersByTime(450);

    expect(settled).toHaveLength(1);
    expect(settled[0].method).toBe("replaceState");
    expect(settled[0].snapshot).toBe("snap-a");
    expect(settled[0].eventCount).toBe(2);
  });

  it("never downgrades replaceState to poll or pushState to replaceState", () => {
    expect(mergeUrlNavTrigger("poll", "replaceState")).toBe("replaceState");
    expect(mergeUrlNavTrigger("replaceState", "poll")).toBe("replaceState");
    expect(mergeUrlNavTrigger("replaceState", "pushState")).toBe("pushState");
    expect(mergeUrlNavTrigger("pushState", "replaceState")).toBe("pushState");
    expect(mergeUrlNavTrigger("pushState", "poll")).toBe("pushState");
  });

  it("cancels pending bursts cleanly without invoking onSettled", () => {
    vi.useFakeTimers();
    const settled: UrlChangeBurst<number>[] = [];

    const debouncer = new UrlChangeDebouncer({
      delayMs: 450,
      captureSnapshot: () => 42,
      onSettled: (burst) => settled.push(burst),
    });

    debouncer.schedule("replaceState");
    expect(debouncer.hasPending()).toBe(true);
    debouncer.cancel();
    expect(debouncer.hasPending()).toBe(false);

    vi.advanceTimersByTime(1000);
    expect(settled).toHaveLength(0);
  });
});
