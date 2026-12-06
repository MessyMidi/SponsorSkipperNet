/**
 * Website detection and site-declared policy helpers for SponsorSkipperNet.
 *
 * Websites may declare `window.__SPONSOR_SKIPPER_NET_POLICY__` as either:
 *   - `"warn"` / `"disable"`
 *   - `{ mode: "warn" | "disable", reason?: string }`
 */

export const EXTENSION_GLOBAL_KEY = "__SPONSOR_SKIPPER_NET__" as const;
export const SITE_POLICY_GLOBAL_KEY = "__SPONSOR_SKIPPER_NET_POLICY__" as const;

export type SitePolicyLevel = "allow" | "warn" | "disable";

export interface SitePolicy {
  level: SitePolicyLevel;
  reason?: string;
}

export const DEFAULT_SITE_POLICY: Readonly<SitePolicy> = Object.freeze({
  level: "allow",
});

const MAX_REASON_LENGTH = 240;

function normalizePolicyLevel(raw: unknown): SitePolicyLevel {
  if (typeof raw !== "string") return "allow";
  const value = raw.trim().toLowerCase();
  if (
    value === "disable" ||
    value === "disabled" ||
    value === "block" ||
    value === "blocked" ||
    value === "disallow" ||
    value === "deny" ||
    value === "off"
  ) {
    return "disable";
  }
  if (
    value === "warn" ||
    value === "warning" ||
    value === "discouraged" ||
    value === "not-recommended" ||
    value === "not_recommended"
  ) {
    return "warn";
  }
  return "allow";
}

function normalizePolicyReason(raw: unknown): string | undefined {
  if (typeof raw !== "string") return undefined;
  const collapsed = raw.replace(/\s+/g, " ").trim();
  if (!collapsed) return undefined;
  if (collapsed.length <= MAX_REASON_LENGTH) return collapsed;
  return `${collapsed.slice(0, MAX_REASON_LENGTH - 1).trimEnd()}…`;
}

export function parseSitePolicy(raw: unknown): SitePolicy {
  if (typeof raw === "string") {
    return { level: normalizePolicyLevel(raw) };
  }

  if (raw && typeof raw === "object" && !Array.isArray(raw)) {
    const rec = raw as Record<string, unknown>;
    const level = normalizePolicyLevel(rec.mode ?? rec.level ?? rec.policy);
    if (level === "allow") {
      return { level: "allow" };
    }
    const reason = normalizePolicyReason(rec.reason ?? rec.message);
    return reason ? { level, reason } : { level };
  }

  return { level: "allow" };
}

/**
 * Self-contained probe executed in the active tab's MAIN world via
 * `chrome.scripting.executeScript`. Must not reference outer module symbols.
 */
export function readSitePolicyGlobalInPage(globalKey: string): unknown {
  try {
    const raw = (window as unknown as Record<string, unknown>)[globalKey];
    if (typeof raw === "string") {
      return raw;
    }
    if (raw && typeof raw === "object") {
      const rec = raw as Record<string, unknown>;
      return {
        mode: typeof rec.mode === "string" ? rec.mode : undefined,
        level: typeof rec.level === "string" ? rec.level : undefined,
        policy: typeof rec.policy === "string" ? rec.policy : undefined,
        reason: typeof rec.reason === "string" ? rec.reason : undefined,
        message: typeof rec.message === "string" ? rec.message : undefined,
      };
    }
  } catch {
    // Ignore page getter exceptions
  }
  return null;
}
