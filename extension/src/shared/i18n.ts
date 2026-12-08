import enMessages from "../../public/_locales/en/messages.json";
import zhCnMessages from "../../public/_locales/zh_CN/messages.json";
import type { SegmentCategory, UiLanguagePreference } from "./types";

export type ResolvedLocale = "zh_CN" | "en";
export type MessageKey = keyof typeof enMessages;

interface MessageEntry {
  message: string;
  description?: string;
}

const CATALOGS: Record<ResolvedLocale, Record<MessageKey, MessageEntry>> = {
  en: enMessages as Record<MessageKey, MessageEntry>,
  zh_CN: zhCnMessages as Record<MessageKey, MessageEntry>,
};

let currentPreference: UiLanguagePreference = "auto";

export function sanitizeUiLanguage(value: unknown): UiLanguagePreference {
  if (value === "zh_CN" || value === "en" || value === "auto") {
    return value;
  }
  return "auto";
}

export function detectBrowserLocale(languageHint?: string): ResolvedLocale {
  let raw = languageHint;
  if (!raw) {
    try {
      const chromeObj = (
        globalThis as { chrome?: { i18n?: { getUILanguage?: () => string } } }
      ).chrome;
      if (typeof chromeObj?.i18n?.getUILanguage === "function") {
        raw = chromeObj.i18n.getUILanguage();
      }
    } catch {
      // Ignore outside extension context
    }
  }
  if (!raw && typeof navigator !== "undefined" && typeof navigator.language === "string") {
    raw = navigator.language;
  }
  if (raw && raw.trim().toLowerCase().startsWith("zh")) {
    return "zh_CN";
  }
  return "en";
}

export function resolveLocale(pref: UiLanguagePreference = currentPreference): ResolvedLocale {
  if (pref === "zh_CN" || pref === "en") return pref;
  return detectBrowserLocale();
}

export function setUiLanguage(pref: UiLanguagePreference): ResolvedLocale {
  currentPreference = sanitizeUiLanguage(pref);
  return resolveLocale(currentPreference);
}

export function getUiLanguage(): UiLanguagePreference {
  return currentPreference;
}

export function getResolvedLocale(): ResolvedLocale {
  return resolveLocale(currentPreference);
}

export function formatMessageTemplate(
  template: string,
  substitutions?: ReadonlyArray<string | number> | string | number
): string {
  const list =
    substitutions === undefined
      ? []
      : Array.isArray(substitutions)
        ? substitutions.map(String)
        : [String(substitutions)];
  return template.replace(/\$([1-9]|\$)/g, (match, token: string) => {
    if (token === "$") return "$";
    const idx = Number(token) - 1;
    return idx >= 0 && idx < list.length ? list[idx] : match;
  });
}

export function t(
  key: MessageKey,
  substitutions?: ReadonlyArray<string | number> | string | number,
  localeOverride?: ResolvedLocale
): string {
  const locale = localeOverride ?? resolveLocale(currentPreference);
  const entry = CATALOGS[locale]?.[key] ?? CATALOGS.en[key];
  const template = entry?.message ?? String(key);
  return formatMessageTemplate(template, substitutions);
}

const CATEGORY_KEY_MAP: Record<
  SegmentCategory,
  { name: MessageKey; shortName: MessageKey; description: MessageKey }
> = {
  sponsor: {
    name: "catSponsorName",
    shortName: "catSponsorShort",
    description: "catSponsorDesc",
  },
  selfpromo: {
    name: "catSelfpromoName",
    shortName: "catSelfpromoShort",
    description: "catSelfpromoDesc",
  },
  interaction: {
    name: "catInteractionName",
    shortName: "catInteractionShort",
    description: "catInteractionDesc",
  },
  intro: {
    name: "catIntroName",
    shortName: "catIntroShort",
    description: "catIntroDesc",
  },
  outro: {
    name: "catOutroName",
    shortName: "catOutroShort",
    description: "catOutroDesc",
  },
};

export function getCategoryName(category: SegmentCategory): string {
  const keys = CATEGORY_KEY_MAP[category];
  return keys ? t(keys.name) : category;
}

export function getCategoryShortName(category: SegmentCategory): string {
  const keys = CATEGORY_KEY_MAP[category];
  return keys ? t(keys.shortName) : category;
}

export function getCategoryDescription(category: SegmentCategory): string {
  const keys = CATEGORY_KEY_MAP[category];
  return keys ? t(keys.description) : "";
}

const LOCAL_AI_CONF_RE = /^Local AI confidence (\d+)%$/i;

export function formatSegmentReason(reason: string, confidence?: number): string {
  const trimmed = reason.trim();
  if (!trimmed) {
    return t("segmentFallbackReason");
  }
  const m = LOCAL_AI_CONF_RE.exec(trimmed);
  if (m) {
    return t("segmentLocalAiConfidence", [m[1]]);
  }
  if (confidence !== undefined && trimmed === "local-onnx") {
    return t("segmentLocalAiConfidence", [Math.round(confidence * 100)]);
  }
  return trimmed;
}

export function formatBuiltinHeadName(rawName: string | undefined): string {
  const trimmed = rawName?.trim();
  if (!trimmed) {
    return t("headBuiltinDefault");
  }
  if (/^Built-in\s+/i.test(trimmed)) {
    return `${t("headBuiltinPrefix")}${trimmed.replace(/^Built-in\s+/i, "")}`;
  }
  return trimmed;
}

export function renderLocalizedWithStrong(
  el: HTMLElement,
  key: MessageKey,
  strongText: string
): void {
  const locale = resolveLocale(currentPreference);
  const template = (CATALOGS[locale]?.[key] ?? CATALOGS.en[key])?.message ?? String(key);
  const parts = template.split("$1");
  const nodes: Node[] = [];
  parts.forEach((part, idx) => {
    if (part) {
      nodes.push(document.createTextNode(part));
    }
    if (idx < parts.length - 1) {
      const strong = document.createElement("strong");
      strong.textContent = strongText;
      nodes.push(strong);
    }
  });
  el.replaceChildren(...nodes);
}

export function applyDocumentI18n(root: ParentNode = document): void {
  if (typeof document !== "undefined" && document.documentElement) {
    document.documentElement.lang = getResolvedLocale() === "zh_CN" ? "zh-CN" : "en";
  }

  for (const el of Array.from(root.querySelectorAll<HTMLElement>("[data-i18n]"))) {
    const key = el.dataset.i18n as MessageKey | undefined;
    if (!key) continue;
    const rawArgs = el.dataset.i18nArgs;
    const args = rawArgs ? rawArgs.split("|") : undefined;
    el.textContent = t(key, args);
  }

  for (const el of Array.from(root.querySelectorAll<HTMLElement>("[data-i18n-title]"))) {
    const key = el.dataset.i18nTitle as MessageKey | undefined;
    if (!key) continue;
    el.title = t(key);
  }

  for (const el of Array.from(root.querySelectorAll<HTMLElement>("[data-i18n-aria-label]"))) {
    const key = el.dataset.i18nAriaLabel as MessageKey | undefined;
    if (!key) continue;
    el.setAttribute("aria-label", t(key));
  }
}
