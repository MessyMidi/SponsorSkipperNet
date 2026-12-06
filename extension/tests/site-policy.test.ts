// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";
import {
  DEFAULT_SITE_POLICY,
  parseSitePolicy,
  readSitePolicyGlobalInPage,
  SITE_POLICY_GLOBAL_KEY,
} from "../src/shared/site-policy";

describe("site-policy", () => {
  afterEach(() => {
    delete (window as unknown as Record<string, unknown>)[SITE_POLICY_GLOBAL_KEY];
  });

  it("defaults to allow when unset or unrecognized", () => {
    expect(parseSitePolicy(undefined)).toEqual(DEFAULT_SITE_POLICY);
    expect(parseSitePolicy(null)).toEqual(DEFAULT_SITE_POLICY);
    expect(parseSitePolicy("")).toEqual(DEFAULT_SITE_POLICY);
    expect(parseSitePolicy("allow")).toEqual(DEFAULT_SITE_POLICY);
    expect(parseSitePolicy("unknown")).toEqual(DEFAULT_SITE_POLICY);
    expect(parseSitePolicy(false)).toEqual(DEFAULT_SITE_POLICY);
    expect(parseSitePolicy(123)).toEqual(DEFAULT_SITE_POLICY);
    expect(parseSitePolicy(["warn"])).toEqual(DEFAULT_SITE_POLICY);
    expect(parseSitePolicy({ mode: "allow", reason: "ignored" })).toEqual(DEFAULT_SITE_POLICY);
  });

  it("parses string policy flags for warn and disable levels", () => {
    expect(parseSitePolicy("warn")).toEqual({ level: "warn" });
    expect(parseSitePolicy("  NOT-RECOMMENDED  ")).toEqual({ level: "warn" });
    expect(parseSitePolicy("not_recommended")).toEqual({ level: "warn" });
    expect(parseSitePolicy("discouraged")).toEqual({ level: "warn" });
    expect(parseSitePolicy("warning")).toEqual({ level: "warn" });

    expect(parseSitePolicy("disable")).toEqual({ level: "disable" });
    expect(parseSitePolicy("  DISABLED ")).toEqual({ level: "disable" });
    expect(parseSitePolicy("block")).toEqual({ level: "disable" });
    expect(parseSitePolicy("disallow")).toEqual({ level: "disable" });
    expect(parseSitePolicy("deny")).toEqual({ level: "disable" });
  });

  it("parses object policy declarations with optional sanitized reason", () => {
    expect(
      parseSitePolicy({
        mode: "warn",
        reason: "  Custom   audio   pipeline  ",
      })
    ).toEqual({
      level: "warn",
      reason: "Custom audio pipeline",
    });

    expect(
      parseSitePolicy({
        level: "disable",
        message: "Extension disabled on this player.",
      })
    ).toEqual({
      level: "disable",
      reason: "Extension disabled on this player.",
    });

    expect(parseSitePolicy({ policy: "warn", reason: "   " })).toEqual({
      level: "warn",
    });

    const longReason = "a".repeat(300);
    const parsed = parseSitePolicy({ mode: "warn", reason: longReason });
    expect(parsed.level).toBe("warn");
    expect(parsed.reason?.length).toBeLessThanOrEqual(240);
    expect(parsed.reason?.endsWith("…")).toBe(true);
  });

  it("reads primitive and plain object policies safely from window", () => {
    expect(readSitePolicyGlobalInPage(SITE_POLICY_GLOBAL_KEY)).toBeNull();

    (window as unknown as Record<string, unknown>)[SITE_POLICY_GLOBAL_KEY] = "warn";
    expect(parseSitePolicy(readSitePolicyGlobalInPage(SITE_POLICY_GLOBAL_KEY))).toEqual({
      level: "warn",
    });

    (window as unknown as Record<string, unknown>)[SITE_POLICY_GLOBAL_KEY] = {
      mode: "disable",
      reason: "Not supported here",
      nonSerializable: () => "ignored",
    };
    const raw = readSitePolicyGlobalInPage(SITE_POLICY_GLOBAL_KEY);
    expect(typeof raw).toBe("object");
    expect(parseSitePolicy(raw)).toEqual({
      level: "disable",
      reason: "Not supported here",
    });
  });

  it("handles throwing getters on window gracefully", () => {
    Object.defineProperty(window, SITE_POLICY_GLOBAL_KEY, {
      configurable: true,
      get() {
        throw new Error("blocked getter");
      },
    });
    expect(readSitePolicyGlobalInPage(SITE_POLICY_GLOBAL_KEY)).toBeNull();
  });
});
