// @vitest-environment happy-dom
import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import enMessages from "../public/_locales/en/messages.json";
import zhCnMessages from "../public/_locales/zh_CN/messages.json";
import { SkipNoticeStack } from "../src/content/skip-notice-stack";
import { MODEL_CATEGORIES } from "../src/shared/categories";
import {
  applyDocumentI18n,
  detectBrowserLocale,
  formatBuiltinHeadName,
  formatSegmentReason,
  getCategoryDescription,
  getCategoryName,
  getCategoryShortName,
  type MessageKey,
  renderLocalizedWithStrong,
  setUiLanguage,
  t,
} from "../src/shared/i18n";

function extractPlaceholderIndices(msg: string): string[] {
  const matches = msg.match(/\$([1-9])/g) ?? [];
  return Array.from(new Set(matches)).sort();
}

describe("i18n catalogs and helpers", () => {
  afterEach(() => {
    setUiLanguage("auto");
    document.body.innerHTML = "";
  });

  it("keeps en and zh_CN catalogs in complete key and placeholder parity", () => {
    const enKeys = Object.keys(enMessages).sort();
    const zhKeys = Object.keys(zhCnMessages).sort();
    expect(zhKeys).toEqual(enKeys);

    for (const key of enKeys) {
      expect(key).toMatch(/^[A-Za-z0-9_@]+$/);
      const enMsg = (enMessages as Record<string, { message: string }>)[key].message;
      const zhMsg = (zhCnMessages as Record<string, { message: string }>)[key].message;
      expect(enMsg.trim().length).toBeGreaterThan(0);
      expect(zhMsg.trim().length).toBeGreaterThan(0);
      expect(extractPlaceholderIndices(zhMsg)).toEqual(extractPlaceholderIndices(enMsg));
    }
  });

  it("detects zh locales as zh_CN and non-zh locales as en", () => {
    expect(detectBrowserLocale("zh-CN")).toBe("zh_CN");
    expect(detectBrowserLocale("zh_CN")).toBe("zh_CN");
    expect(detectBrowserLocale("zh-TW")).toBe("zh_CN");
    expect(detectBrowserLocale("zh")).toBe("zh_CN");
    expect(detectBrowserLocale("en-US")).toBe("en");
    expect(detectBrowserLocale("en")).toBe("en");
    expect(detectBrowserLocale("ja-JP")).toBe("en");
  });

  it("translates messages, categories, segment reasons, and builtin head names in en and zh_CN", () => {
    setUiLanguage("en");
    expect(t("tabCurrentMedia")).toBe("Current Media");
    expect(t("segmentsHeaderTitle", [3])).toBe("Detected Segments (3)");
    expect(formatSegmentReason("Local AI confidence 94%")).toBe("Local AI confidence 94%");
    expect(formatBuiltinHeadName("Built-in SponsorSkipperNet v1.2 (PR-AUC 94.3%)")).toBe(
      "Built-in SponsorSkipperNet v1.2 (PR-AUC 94.3%)"
    );

    setUiLanguage("zh_CN");
    expect(t("tabCurrentMedia")).toBe("当前媒体");
    expect(t("segmentsHeaderTitle", [3])).toBe("检测到的片段 (3)");
    expect(formatSegmentReason("Local AI confidence 94%")).toBe("本地 AI 置信度 94%");
    expect(formatBuiltinHeadName("Built-in SponsorSkipperNet v1.2 (PR-AUC 94.3%)")).toBe(
      "内置 SponsorSkipperNet v1.2 (PR-AUC 94.3%)"
    );

    for (const cat of MODEL_CATEGORIES) {
      expect(getCategoryName(cat).length).toBeGreaterThan(0);
      expect(getCategoryShortName(cat).length).toBeGreaterThan(0);
      expect(getCategoryDescription(cat).length).toBeGreaterThan(0);
    }
    expect(getCategoryShortName("sponsor")).toBe("赞助");
    expect(getCategoryShortName("intro")).toBe("片头");
  });

  it("validates every data-i18n attribute in popup.html and applies zh_CN translation", () => {
    const popupHtmlPath = path.resolve(__dirname, "../public/popup.html");
    const html = fs.readFileSync(popupHtmlPath, "utf8");
    const bodyMatch = /<body[^>]*>([\s\S]*?)<\/body>/i.exec(html);
    expect(bodyMatch).not.toBeNull();
    const sanitizedBody = (bodyMatch?.[1] ?? "").replace(/<script[\s\S]*?<\/script>/gi, "");
    document.body.innerHTML = sanitizedBody;

    const validKeys = new Set(Object.keys(enMessages));
    for (const el of Array.from(document.querySelectorAll<HTMLElement>("[data-i18n]"))) {
      expect(validKeys.has(el.dataset.i18n ?? "")).toBe(true);
    }
    for (const el of Array.from(document.querySelectorAll<HTMLElement>("[data-i18n-title]"))) {
      expect(validKeys.has(el.dataset.i18nTitle ?? "")).toBe(true);
    }
    for (const el of Array.from(document.querySelectorAll<HTMLElement>("[data-i18n-aria-label]"))) {
      expect(validKeys.has(el.dataset.i18nAriaLabel ?? "")).toBe(true);
    }

    setUiLanguage("zh_CN");
    applyDocumentI18n(document);

    expect(document.documentElement.lang).toBe("zh-CN");
    expect(document.getElementById("tab-btn-video")?.textContent).toBe("当前媒体");
    expect(document.getElementById("tab-btn-settings")?.textContent).toBe("设置");
    expect(document.getElementById("btn-save-settings")?.textContent).toBe("保存设置");
    expect(document.getElementById("segments-count")?.textContent).toBe("检测到的片段 (0)");

    const descEl = document.getElementById("site-disabled-desc") as HTMLElement;
    renderLocalizedWithStrong(descEl, "siteDisabledDefaultDesc" as MessageKey, "youtube.com");
    expect(descEl.textContent).toContain("youtube.com");
    expect(descEl.querySelector("strong")?.textContent).toBe("youtube.com");
    expect(descEl.textContent).toContain("默认仅在");
  });

  it("renders SkipNoticeStack in Chinese when uiLanguage is zh_CN", () => {
    setUiLanguage("zh_CN");
    const container = document.createElement("div");
    document.body.appendChild(container);
    const video = document.createElement("video");
    container.appendChild(video);

    const stack = new SkipNoticeStack();
    stack.updateHost(container, video, null);
    stack.upsertNotice({
      id: "seg-zh-1",
      kind: "skipped",
      segments: [
        {
          id: "seg-zh-1",
          category: "sponsor",
          start: 30,
          end: 65,
          confidence: 0.95,
          reason: "Local AI confidence 95%",
          source: "local-onnx",
        },
      ],
      durationSec: 4,
      visibilityMode: "full",
      showKeybindHint: true,
      media: video,
      onAction: () => undefined,
      onClose: () => undefined,
      onAutoClose: () => undefined,
      onHideForever: () => undefined,
    });

    expect(container.querySelector(".ssn-notice-title")?.textContent).toBe("已跳过赞助");
    expect(container.querySelector(".ssn-notice-action")?.textContent).toBe("撤销 (Enter)");
    expect(container.querySelector(".ssn-detail-hide")?.textContent).toBe("不再提示");
    expect(container.querySelector(".ssn-detail-meta")?.textContent).toContain("本地 AI 置信度 95%");

    stack.destroy();
  });
});
