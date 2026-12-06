import { afterEach, describe, expect, it } from "vitest";
import {
  addEnabledSite,
  buildMatchPatternsForHostnames,
  extractSupportedHostname,
  isDefaultEnabledSite,
  isSiteEnabled,
  normalizeHostname,
  removeEnabledSite,
  sanitizeEnabledSites,
} from "../src/shared/site-access";
import { loadSettings, saveSettings } from "../src/shared/storage";

describe("site-access", () => {
  it("normalizes hostnames consistently", () => {
    expect(normalizeHostname("  WWW.YouTube.COM. ")).toBe("www.youtube.com");
    expect(normalizeHostname("Vimeo.com")).toBe("vimeo.com");
    expect(normalizeHostname("")).toBe("");
    expect(normalizeHostname(null)).toBe("");
  });

  it("extracts supported http/https hostnames and rejects restricted schemes", () => {
    expect(extractSupportedHostname("https://www.youtube.com/watch?v=abc")).toBe("www.youtube.com");
    expect(extractSupportedHostname("http://localhost:8080/video")).toBe("localhost");
    expect(extractSupportedHostname("chrome://extensions")).toBeNull();
    expect(extractSupportedHostname("about:blank")).toBeNull();
    expect(extractSupportedHostname("file:///tmp/video.mp4")).toBeNull();
    expect(extractSupportedHostname("not-a-url")).toBeNull();
  });

  it("enables only youtube.com and its subdomains by default", () => {
    expect(isDefaultEnabledSite("youtube.com")).toBe(true);
    expect(isDefaultEnabledSite("www.youtube.com")).toBe(true);
    expect(isDefaultEnabledSite("m.youtube.com")).toBe(true);
    expect(isDefaultEnabledSite("music.youtube.com")).toBe(true);

    expect(isDefaultEnabledSite("vimeo.com")).toBe(false);
    expect(isDefaultEnabledSite("www.twitch.tv")).toBe(false);
    expect(isDefaultEnabledSite("notyoutube.com")).toBe(false);
    expect(isDefaultEnabledSite("evil-youtube.com")).toBe(false);
    expect(isDefaultEnabledSite("youtube.com.evil.org")).toBe(false);
  });

  it("evaluates per-site enablement against persisted enabledSites", () => {
    expect(isSiteEnabled("www.youtube.com", [])).toBe(true);
    expect(isSiteEnabled("vimeo.com", [])).toBe(false);
    expect(isSiteEnabled("vimeo.com", ["vimeo.com"])).toBe(true);
    expect(isSiteEnabled("VIMEO.COM.", ["vimeo.com"])).toBe(true);
    expect(isSiteEnabled("sub.vimeo.com", ["vimeo.com"])).toBe(false);
  });

  it("adds, removes, and sanitizes persisted hostnames cleanly", () => {
    const added = addEnabledSite([], "WWW.Vimeo.com.");
    expect(added).toEqual(["www.vimeo.com"]);

    const addedMore = addEnabledSite(added, "courses.example.org");
    expect(addedMore).toEqual(["courses.example.org", "www.vimeo.com"]);

    // Default-enabled YouTube hosts are not redundantly stored
    expect(addEnabledSite(addedMore, "www.youtube.com")).toEqual(addedMore);
    expect(
      sanitizeEnabledSites(["youtube.com", "m.youtube.com", "VIMEO.COM", "vimeo.com", "bad/host", 123])
    ).toEqual(["vimeo.com"]);

    expect(removeEnabledSite(addedMore, "WWW.VIMEO.COM")).toEqual(["courses.example.org"]);
  });

  it("builds valid MV3 match patterns for custom hostnames", () => {
    expect(buildMatchPatternsForHostnames(["vimeo.com", "www.youtube.com", "[::1]"])).toEqual([
      "http://vimeo.com/*",
      "https://vimeo.com/*",
    ]);
  });
});

describe("enabledSites storage persistence", () => {
  const originalChrome = (globalThis as unknown as { chrome?: unknown }).chrome;

  afterEach(() => {
    if (originalChrome === undefined) {
      delete (globalThis as unknown as { chrome?: unknown }).chrome;
    } else {
      (globalThis as unknown as { chrome?: unknown }).chrome = originalChrome;
    }
  });

  it("persists enabledSites across loadSettings and partial saveSettings updates", async () => {
    const store: Record<string, unknown> = {};
    (globalThis as unknown as { chrome: unknown }).chrome = {
      storage: {
        sync: {
          get: async (key: string) => ({ [key]: store[key] }),
          set: async (obj: Record<string, unknown>) => {
            Object.assign(store, obj);
          },
        },
      },
    };

    const initial = await loadSettings();
    expect(initial.enabledSites).toEqual([]);

    await saveSettings({ enabledSites: ["Vimeo.com", "www.youtube.com", "twitch.tv"] });
    const reloaded = await loadSettings();
    expect(reloaded.enabledSites).toEqual(["twitch.tv", "vimeo.com"]);

    // Saving an unrelated setting must keep enabledSites persisted
    await saveSettings({ sponsorThreshold: 0.9 });
    const afterOtherSave = await loadSettings();
    expect(afterOtherSave.sponsorThreshold).toBe(0.9);
    expect(afterOtherSave.enabledSites).toEqual(["twitch.tv", "vimeo.com"]);
  });
});
