import { formatTimeMMSS } from "../core/format";
import {
  type DiscoveredProgressBar,
  findProgressBar,
  resolvePlayerContainer,
  TimelineCorrelationTracker,
} from "../core/progress-bar-finder";
import { mergeTimeRanges } from "../core/scan-window";
import { CATEGORY_MAP } from "../shared/categories";
import type {
  ExtensionSettings,
  SponsorSegment,
  TimeRange,
} from "../shared/types";

export type NoticeKind = "skipped" | "pending" | "undone";

export interface SkipNoticeOptions {
  kind: NoticeKind;
  segments: SponsorSegment[];
  durationSec: number;
  onAction: () => void;
  onClose: () => void;
  onAutoClose: () => void;
}

interface ActiveNoticeView {
  element: HTMLElement;
  iconSvg: SVGSVGElement;
  titleEl: HTMLElement;
  actionBtn: HTMLButtonElement;
  countdownEl: HTMLElement;
  detailEl: HTMLElement;
  kind: NoticeKind;
  onAction: () => void;
  onClose: () => void;
  onAutoClose: () => void;
  remainingMs: number;
  lastTickAt: number;
  paused: boolean;
  lastCountdownText: string;
  rafId: number | null;
}

const SVG_NS = "http://www.w3.org/2000/svg";
const SHIELD_SKIP_PATH =
  "M12 2L4 5.4V11.2C4 16.4 7.4 21.1 12 22.5C16.6 21.1 20 16.4 20 11.2V5.4L12 2ZM8.5 8.2L13.3 11.5L8.5 14.8V8.2ZM14.2 8.2H15.8V14.8H14.2V8.2Z";

function createShieldSkipSvg(size: number, className: string, fillColor?: string): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", className);
  if (fillColor) {
    svg.style.fill = fillColor;
  }
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", SHIELD_SKIP_PATH);
  path.setAttribute("fill-rule", "evenodd");
  path.setAttribute("clip-rule", "evenodd");
  svg.appendChild(path);
  return svg;
}

function preventFocusSteal(el: HTMLElement): void {
  el.addEventListener(
    "mousedown",
    (e) => {
      e.preventDefault();
    },
    { capture: true }
  );
}

function ensureRelativePosition(el: HTMLElement): void {
  try {
    const pos = window.getComputedStyle(el).position;
    if (pos === "static" || !pos) {
      el.style.position = "relative";
    }
  } catch {
    // Ignore computed style issues
  }
}

export class PlayerUI {
  private media: HTMLMediaElement | null = null;
  private container: HTMLElement | null = null;
  private discoveredBar: DiscoveredProgressBar | null = null;
  private readonly correlationTracker = new TimelineCorrelationTracker();

  private overlayList: HTMLUListElement | null = null;
  private secondaryOverlays: HTMLUListElement[] = [];
  private fallbackBar: HTMLElement | null = null;
  private fallbackPlayhead: HTMLElement | null = null;
  private hoverTarget: HTMLElement | null = null;
  private tooltipEl: HTMLElement | null = null;
  private noticeStack: HTMLElement | null = null;

  private resizeObserver: ResizeObserver | null = null;
  private mutationObserver: MutationObserver | null = null;
  private healScheduled = false;
  private isCompact = false;
  private lastDiscoveryAt = 0;

  private visibleSegments: SponsorSegment[] = [];
  private scannedRanges: TimeRange[] = [];
  private lastDuration = 0;
  private lastSettings: ExtensionSettings | null = null;
  private activeNotice: ActiveNoticeView | null = null;

  private readonly handleTrackMouseMove = (event: MouseEvent): void => {
    this.updateHoverTooltip(event);
  };

  private readonly handleTrackMouseLeave = (): void => {
    this.hideTooltip();
  };

  private readonly handleFullscreenChange = (): void => {
    this.hideTooltip();
    this.scheduleSelfHeal();
  };

  private fullscreenListenerAttached = false;

  public attachMedia(media: HTMLMediaElement): void {
    this.media = media;
    this.detachObservers();
    this.detachHoverTarget();

    if (!this.fullscreenListenerAttached) {
      document.addEventListener("fullscreenchange", this.handleFullscreenChange);
      this.fullscreenListenerAttached = true;
    }

    const container = resolvePlayerContainer(media);
    const containerChanged = container !== this.container;
    this.container = container;

    // Only keep an existing notice stack synced if a notice is currently active;
    // avoid mutating host DOM before any overlay/notice actually needs to be shown.
    if (this.activeNotice) {
      if (containerChanged) {
        this.mountNoticeStack();
      } else {
        this.ensureNoticeStackMounted();
      }
      this.updateNoticeStackLayout();
    } else if (containerChanged && this.noticeStack) {
      this.noticeStack.remove();
      this.noticeStack = null;
    }

    this.attachObservers(container, media);

    this.rediscoverProgressBar(true);
    this.renderSegmentBars();
  }

  public notifyPlaybackTick(): void {
    if (!this.media || !this.container) return;

    // Update inline fallback progress playhead smoothly
    if (this.fallbackPlayhead && this.lastDuration > 0) {
      const pct = Math.max(0, Math.min(100, (this.media.currentTime / this.lastDuration) * 100));
      this.fallbackPlayhead.style.width = `${pct}%`;
    }
    if (this.fallbackBar?.isConnected) {
      this.positionFallbackBar();
    }

    // Periodically sample child fill widths to upgrade discovery via two-tick correlation
    const now = Date.now();
    const intervalMs = this.discoveredBar?.isFallback ? 600 : 2500;
    if (now - this.lastDiscoveryAt >= intervalMs) {
      this.rediscoverProgressBar(false);
    }
  }

  public renderSegments(
    segments: SponsorSegment[],
    duration: number,
    settings: ExtensionSettings,
    scannedRanges: TimeRange[]
  ): void {
    this.lastDuration = duration;
    this.lastSettings = settings;
    this.scannedRanges =
      Number.isFinite(duration) && duration > 0
        ? mergeTimeRanges(scannedRanges, duration)
        : mergeTimeRanges(scannedRanges);
    this.visibleSegments =
      this.scannedRanges.length > 0
        ? this.computeVisibleSegments(segments, duration, settings)
        : [];

    this.renderSegmentBars();
    if (!this.shouldRenderProgressOverlay()) {
      this.hideTooltip();
    }
  }

  public showSkipNotice(options: SkipNoticeOptions): void {
    if (options.segments.length === 0) return;

    this.ensureNoticeStackMounted();
    if (!this.noticeStack) return;

    this.updateNoticeStackLayout();

    const existing = this.activeNotice;
    if (existing && existing.element.isConnected) {
      this.updateActiveNoticeInPlace(existing, options);
      return;
    }

    this.clearNotices();

    const bar = document.createElement("div");
    bar.className = "ssn-notice-bar";
    bar.dataset.ssnOwned = "true";
    bar.addEventListener("click", (e) => e.stopPropagation());
    bar.addEventListener("dblclick", (e) => e.stopPropagation());

    const row = document.createElement("div");
    row.className = "ssn-notice-row";

    const iconSvg = createShieldSkipSvg(18, "ssn-notice-icon");

    const titleEl = document.createElement("span");
    titleEl.className = "ssn-notice-title";

    const actionWrap = document.createElement("span");
    actionWrap.className = "ssn-notice-action-wrap";

    const actionBtn = document.createElement("button");
    actionBtn.type = "button";
    actionBtn.className = "ssn-notice-action";
    preventFocusSteal(actionBtn);
    actionBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.activeNotice?.onAction();
    });
    actionWrap.appendChild(actionBtn);

    const countdownEl = document.createElement("span");
    countdownEl.className = "ssn-notice-countdown ssn-hidden";

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "ssn-notice-close";
    closeBtn.setAttribute("aria-label", "Dismiss notice");
    closeBtn.textContent = "×";
    preventFocusSteal(closeBtn);
    closeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.activeNotice?.onClose();
    });

    row.append(iconSvg, titleEl, actionWrap, countdownEl, closeBtn);

    const detailEl = document.createElement("div");
    detailEl.className = "ssn-notice-detail";

    bar.append(row, detailEl);
    this.noticeStack.appendChild(bar);

    const view: ActiveNoticeView = {
      element: bar,
      iconSvg,
      titleEl,
      actionBtn,
      countdownEl,
      detailEl,
      kind: options.kind,
      onAction: options.onAction,
      onClose: options.onClose,
      onAutoClose: options.onAutoClose,
      remainingMs: 0,
      lastTickAt: performance.now(),
      paused: false,
      lastCountdownText: "",
      rafId: null,
    };

    bar.addEventListener("mouseenter", () => {
      if (this.activeNotice !== view) return;
      view.paused = true;
      if (view.kind === "skipped") {
        this.syncCountdownDisplay(view);
      }
    });

    bar.addEventListener("mouseleave", () => {
      if (this.activeNotice !== view) return;
      view.paused = false;
      view.lastTickAt = performance.now();
      if (view.kind === "skipped") {
        this.syncCountdownDisplay(view);
      }
    });

    this.activeNotice = view;
    this.updateActiveNoticeInPlace(view, options);
  }

  public clearNotices(): void {
    if (this.activeNotice) {
      if (this.activeNotice.rafId !== null) {
        window.cancelAnimationFrame(this.activeNotice.rafId);
      }
      this.activeNotice.element.remove();
      this.activeNotice = null;
    }
    this.noticeStack?.remove();
    this.noticeStack = null;
  }

  public destroy(): void {
    if (this.fullscreenListenerAttached) {
      document.removeEventListener("fullscreenchange", this.handleFullscreenChange);
      this.fullscreenListenerAttached = false;
    }
    this.clearNotices();
    this.detachObservers();
    this.detachHoverTarget();
    this.overlayList?.remove();
    this.clearSecondaryOverlays();
    this.fallbackBar?.remove();
    this.tooltipEl?.remove();
    this.noticeStack?.remove();

    this.overlayList = null;
    this.fallbackBar = null;
    this.fallbackPlayhead = null;
    this.tooltipEl = null;
    this.noticeStack = null;
    this.media = null;
    this.container = null;
    this.discoveredBar = null;
    this.visibleSegments = [];
    this.scannedRanges = [];
  }

  private attachObservers(container: HTMLElement, media: HTMLMediaElement): void {
    this.detachObservers();

    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(() => {
        this.scheduleSelfHeal();
      });
      this.resizeObserver.observe(container);
      if (media !== container) {
        this.resizeObserver.observe(media);
      }
    }

    if (typeof MutationObserver !== "undefined") {
      this.mutationObserver = new MutationObserver(() => {
        this.scheduleSelfHeal();
      });
      this.mutationObserver.observe(container, {
        childList: true,
        subtree: true,
      });
    }
  }

  private rediscoverProgressBar(force: boolean, renderOnChange = true): void {
    if (!this.media || !this.media.isConnected) return;
    this.lastDiscoveryAt = Date.now();

    const resolvedContainer = resolvePlayerContainer(this.media);
    if (!resolvedContainer || !resolvedContainer.isConnected) return;

    if (resolvedContainer !== this.container) {
      this.container = resolvedContainer;
      this.attachObservers(resolvedContainer, this.media);
      if (this.activeNotice) {
        this.mountNoticeStack();
        this.updateNoticeStackLayout();
      } else if (this.noticeStack) {
        this.noticeStack.remove();
        this.noticeStack = null;
      }
    }

    const bonuses = this.correlationTracker.sampleContainer(this.container, this.media);
    const next = findProgressBar(this.media, { correlationBonuses: bonuses });

    const prevSec = this.discoveredBar?.secondaryBars ?? [];
    const nextSec = next.secondaryBars ?? [];
    const secChanged =
      prevSec.length !== nextSec.length ||
      prevSec.some((el, idx) => el !== nextSec[idx]);

    const changed =
      force ||
      !this.discoveredBar ||
      this.discoveredBar.barElement !== next.barElement ||
      this.discoveredBar.interactiveContainer !== next.interactiveContainer ||
      this.discoveredBar.isFallback !== next.isFallback ||
      secChanged;

    this.discoveredBar = next;
    if (changed && renderOnChange) {
      this.renderSegmentBars();
    }
  }

  private shouldRenderProgressOverlay(): boolean {
    return (
      Boolean(this.lastSettings?.enabled) &&
      Number.isFinite(this.lastDuration) &&
      this.lastDuration > 0 &&
      this.scannedRanges.length > 0
    );
  }

  private mountNoticeStack(): void {
    this.noticeStack?.remove();
    if (!this.container) {
      this.clearNotices();
      this.noticeStack = null;
      return;
    }
    ensureRelativePosition(this.container);
    const stack = document.createElement("div");
    stack.className = "ssn-notice-stack";
    stack.dataset.ssnOwned = "true";
    if (this.activeNotice) {
      stack.appendChild(this.activeNotice.element);
    }
    this.container.appendChild(stack);
    this.noticeStack = stack;
  }

  private ensureNoticeStackMounted(): void {
    if (!this.container || !this.container.isConnected) {
      if (this.media && this.media.isConnected) {
        this.container = resolvePlayerContainer(this.media);
      }
    }
    if (!this.container || !this.container.isConnected) return;
    ensureRelativePosition(this.container);

    if (!this.noticeStack) {
      this.noticeStack = document.createElement("div");
      this.noticeStack.className = "ssn-notice-stack";
      this.noticeStack.dataset.ssnOwned = "true";
    }
    if (this.noticeStack.parentElement !== this.container) {
      this.container.appendChild(this.noticeStack);
    }
  }

  private computeMediaFrameInContainer(): {
    leftPx: number;
    bottomPx: number;
    widthPx: number;
    hasMediaBox: boolean;
  } {
    if (!this.container || !this.media || !this.media.isConnected) {
      return { leftPx: 0, bottomPx: 0, widthPx: 0, hasMediaBox: false };
    }
    const mediaRect = this.media.getBoundingClientRect();
    const containerRect = this.container.getBoundingClientRect();
    if (
      mediaRect.width <= 0 ||
      mediaRect.height <= 0 ||
      containerRect.width <= 0 ||
      containerRect.height <= 0
    ) {
      return { leftPx: 0, bottomPx: 0, widthPx: 0, hasMediaBox: false };
    }

    const borderLeft = this.container.clientLeft || 0;
    const borderTop = this.container.clientTop || 0;
    const borderBottom = Math.max(
      0,
      this.container.offsetHeight - this.container.clientHeight - borderTop
    );
    const innerWidth = this.container.clientWidth || containerRect.width;
    const leftPx = Math.max(0, mediaRect.left - containerRect.left - borderLeft);
    const bottomPx = Math.max(0, containerRect.bottom - borderBottom - mediaRect.bottom);
    const availableWidth = Math.max(0, innerWidth - leftPx);
    const widthPx =
      availableWidth > 0 ? Math.min(mediaRect.width, availableWidth) : mediaRect.width;

    return { leftPx, bottomPx, widthPx, hasMediaBox: true };
  }

  private updateNoticeStackLayout(): void {
    if (!this.noticeStack || !this.container) return;
    const refRect =
      this.media && this.media.isConnected && this.media.getBoundingClientRect().height > 0
        ? this.media.getBoundingClientRect()
        : this.container.getBoundingClientRect();
    const nextCompact = refRect.width > 0 && (refRect.width <= 480 || refRect.height <= 270);
    const frame = this.computeMediaFrameInContainer();
    const baseBottomPx = nextCompact ? 50 : 72;
    let bottomPx = baseBottomPx + (frame.hasMediaBox ? Math.round(frame.bottomPx) : 0);

    // Keep notice bar cleanly above the native progress bar when it sits higher (e.g. YouTube tall bottom chrome)
    const barEl = this.discoveredBar?.barElement;
    if (barEl && barEl.isConnected && !this.discoveredBar?.isFallback) {
      const containerRect = this.container.getBoundingClientRect();
      const barRect = barEl.getBoundingClientRect();
      if (containerRect.height > 0 && barRect.height > 0 && barRect.top >= containerRect.top) {
        const barTopFromBottom = containerRect.bottom - barRect.top;
        if (barTopFromBottom > 0 && barTopFromBottom < containerRect.height * 0.45) {
          bottomPx = Math.max(bottomPx, Math.round(barTopFromBottom + 14));
        }
      }
    }

    this.noticeStack.style.bottom = `${bottomPx}px`;
    this.noticeStack.classList.toggle("ssn-compact", nextCompact);

    if (nextCompact !== this.isCompact) {
      this.isCompact = nextCompact;
      if (this.activeNotice) {
        this.activeNotice.actionBtn.textContent = this.formatActionButtonLabel(
          this.activeNotice.kind
        );
      }
    }
  }

  private formatActionButtonLabel(kind: NoticeKind): string {
    const suffix = this.isCompact ? "" : " (Enter)";
    switch (kind) {
      case "pending":
        return `Skip${suffix}`;
      case "skipped":
        return `Undo${suffix}`;
      case "undone":
        return `Re-skip${suffix}`;
    }
  }

  private updateActiveNoticeInPlace(view: ActiveNoticeView, options: SkipNoticeOptions): void {
    if (view.rafId !== null) {
      window.cancelAnimationFrame(view.rafId);
      view.rafId = null;
    }

    view.kind = options.kind;
    view.onAction = options.onAction;
    view.onClose = options.onClose;
    view.onAutoClose = options.onAutoClose;

    const primary = options.segments[0];
    const primaryMeta = CATEGORY_MAP[primary.category];
    const uniqueNames = Array.from(
      new Set(options.segments.map((s) => CATEGORY_MAP[s.category]?.shortName ?? s.category))
    );
    const catLabel = uniqueNames.join(" + ");

    view.iconSvg.style.fill = primaryMeta?.color ?? "#00d400";
    view.titleEl.textContent =
      options.kind === "skipped" ? `Skipped ${catLabel}` : `Skip ${catLabel}?`;
    view.actionBtn.textContent = this.formatActionButtonLabel(options.kind);

    const minStart = Math.min(...options.segments.map((s) => s.start));
    const maxEnd = Math.max(...options.segments.map((s) => s.end));
    const timeRange = `${formatTimeMMSS(minStart)} - ${formatTimeMMSS(maxEnd)}`;
    const reasonText = options.segments
      .map((s) => s.reason.trim())
      .filter(Boolean)
      .join("; ");
    view.detailEl.textContent = reasonText ? `${timeRange} · ${reasonText}` : timeRange;

    if (options.kind === "skipped") {
      view.element.classList.add("ssn-notice-faded");
      const totalMs = Math.max(1500, Math.round(options.durationSec * 1000));
      view.remainingMs = totalMs;
      view.lastTickAt = performance.now();
      view.paused = view.element.matches(":hover");
      view.lastCountdownText = "";
      view.countdownEl.classList.remove("ssn-hidden");
      this.syncCountdownDisplay(view);

      const tick = (now: number): void => {
        if (this.activeNotice !== view || view.kind !== "skipped") return;
        if (!view.paused) {
          const elapsed = Math.max(0, now - view.lastTickAt);
          view.remainingMs -= elapsed;
        }
        view.lastTickAt = now;

        if (view.remainingMs <= 0) {
          const onAutoClose = view.onAutoClose;
          this.clearNotices();
          onAutoClose();
          return;
        }

        this.syncCountdownDisplay(view);
        view.rafId = window.requestAnimationFrame(tick);
      };

      view.rafId = window.requestAnimationFrame(tick);
    } else {
      view.element.classList.remove("ssn-notice-faded");
      view.countdownEl.classList.add("ssn-hidden");
      view.lastCountdownText = "";
    }
  }

  private syncCountdownDisplay(view: ActiveNoticeView): void {
    const nextText = view.paused
      ? "❚❚"
      : `${Math.max(1, Math.ceil(view.remainingMs / 1000))}s`;
    if (nextText !== view.lastCountdownText) {
      view.lastCountdownText = nextText;
      view.countdownEl.textContent = nextText;
    }
  }

  private computeVisibleSegments(
    segments: SponsorSegment[],
    duration: number,
    settings: ExtensionSettings
  ): SponsorSegment[] {
    if (!settings.enabled || !Number.isFinite(duration) || duration <= 0) {
      return [];
    }

    const clipped: SponsorSegment[] = [];
    for (const seg of segments) {
      const action = settings.categories[seg.category] ?? "disabled";
      if (action === "disabled") continue;
      const start = Math.max(0, Math.min(seg.start, duration));
      const end = Math.max(0, Math.min(seg.end, duration));
      if (end <= start) continue;
      clipped.push({ ...seg, start, end });
    }
    clipped.sort((a, b) => b.end - b.start - (a.end - a.start));
    return clipped;
  }

  private positionFallbackBar(): void {
    if (!this.fallbackBar || !this.container) return;
    const frame = this.computeMediaFrameInContainer();
    if (frame.hasMediaBox) {
      this.fallbackBar.style.left = `${Math.round(frame.leftPx)}px`;
      this.fallbackBar.style.bottom = `${Math.round(frame.bottomPx)}px`;
      this.fallbackBar.style.width = `${Math.round(frame.widthPx)}px`;
      this.fallbackBar.style.right = "auto";
    } else {
      this.fallbackBar.style.left = "0px";
      this.fallbackBar.style.right = "0px";
      this.fallbackBar.style.bottom = "0px";
      this.fallbackBar.style.width = "auto";
    }
  }

  private ensureFallbackBarMounted(): HTMLElement | null {
    if (!this.container || !this.container.isConnected) return null;
    ensureRelativePosition(this.container);

    if (!this.fallbackBar) {
      const bar = document.createElement("div");
      bar.className = "ssn-fallback-bar";
      bar.dataset.ssnOwned = "true";

      const playhead = document.createElement("div");
      playhead.className = "ssn-fallback-playhead";
      bar.appendChild(playhead);

      bar.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!this.media || this.lastDuration <= 0) return;
        const rect = bar.getBoundingClientRect();
        if (rect.width <= 0) return;
        const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        this.media.currentTime = ratio * this.lastDuration;
      });

      this.fallbackBar = bar;
      this.fallbackPlayhead = playhead;
    }

    if (this.fallbackBar.parentElement !== this.container) {
      this.container.appendChild(this.fallbackBar);
    }
    this.positionFallbackBar();
    if (this.fallbackPlayhead && this.media && this.lastDuration > 0) {
      const pct = Math.max(0, Math.min(100, (this.media.currentTime / this.lastDuration) * 100));
      this.fallbackPlayhead.style.width = `${pct}%`;
    }
    return this.fallbackBar;
  }

  private clearSecondaryOverlays(): void {
    for (const ul of this.secondaryOverlays) {
      ul.remove();
    }
    this.secondaryOverlays = [];
  }

  private buildOverlayFragment(mergedRanges: TimeRange[], duration: number): DocumentFragment {
    const fragment = document.createDocumentFragment();
    for (const r of mergedRanges) {
      const scannedTrack = document.createElement("li");
      scannedTrack.className = "ssn-scanned-track";
      scannedTrack.style.left = `${(r.start / duration) * 100}%`;
      scannedTrack.style.width = `${((r.end - r.start) / duration) * 100}%`;
      fragment.appendChild(scannedTrack);
    }

    for (const seg of this.visibleSegments) {
      const meta = CATEGORY_MAP[seg.category];
      const li = document.createElement("li");
      li.className = "ssn-segment-bar";
      li.dataset.category = seg.category;
      li.dataset.segmentId = seg.id;
      li.style.left = `${(seg.start / duration) * 100}%`;
      li.style.width = `${((seg.end - seg.start) / duration) * 100}%`;
      li.style.backgroundColor = meta?.color ?? "#00d400";
      fragment.appendChild(li);
    }
    return fragment;
  }

  /**
   * When an overlay is mounted on a tall hit-target scrubber wrapper (e.g. > 10px high ARIA slider
   * containing a slim 3-5px visual progress track or chapter tracks), align the overlay vertically
   * with the actual slim visual track so markers never look bloated or vertically misaligned.
   */
  private syncOverlayTrackMetrics(overlay: HTMLUListElement, host: HTMLElement): void {
    const hostRect = host.getBoundingClientRect();
    if (hostRect.width <= 0 || hostRect.height <= 10) {
      overlay.style.top = "";
      overlay.style.height = "";
      return;
    }

    // Search shallow descendants (depth <= 3) for slim track bars (2..8px tall) spanning the bar width
    const slimTracks: DOMRect[] = [];
    const scan = (node: HTMLElement, depth: number): void => {
      if (depth > 3) return;
      for (const child of Array.from(node.children)) {
        if (!(child instanceof HTMLElement)) continue;
        if (child.dataset.ssnOwned === "true" || child.classList.contains("ssn-segment-overlay")) {
          continue;
        }
        const r = child.getBoundingClientRect();
        if (r.height >= 2 && r.height <= 8 && r.height <= hostRect.height - 3 && r.width >= hostRect.width * 0.12) {
          // Only consider children inside host vertical bounds
          if (r.top >= hostRect.top - 2 && r.bottom <= hostRect.bottom + 2) {
            slimTracks.push(r);
          }
        }
        if (depth < 3 && child.children.length > 0) {
          scan(child, depth + 1);
        }
      }
    };
    scan(host, 1);

    if (slimTracks.length === 0) {
      overlay.style.top = "";
      overlay.style.height = "";
      return;
    }

    // Prefer a full-width slim track; otherwise compute the shared vertical band of chapter tracks
    const fullWidthTrack = slimTracks.find((r) => r.width >= hostRect.width * 0.9);
    const chosen = fullWidthTrack ?? slimTracks[0];
    if (!fullWidthTrack) {
      const coveredWidth = slimTracks
        .filter((r) => Math.abs(r.top - chosen.top) <= 2 && Math.abs(r.height - chosen.height) <= 2)
        .reduce((sum, r) => sum + r.width, 0);
      if (coveredWidth < hostRect.width * 0.8) {
        overlay.style.top = "";
        overlay.style.height = "";
        return;
      }
    }

    const topPx = Math.max(0, Math.round(chosen.top - hostRect.top));
    const heightPx = Math.max(2, Math.round(chosen.height));
    overlay.style.top = `${topPx}px`;
    overlay.style.height = `${heightPx}px`;
  }

  private renderSegmentBars(): void {
    if (!this.container || !this.container.isConnected) return;

    const shouldRender = this.shouldRenderProgressOverlay();
    const duration = this.lastDuration;
    const mergedRanges = shouldRender ? mergeTimeRanges(this.scannedRanges, duration) : [];

    if (!shouldRender || mergedRanges.length === 0) {
      this.overlayList?.remove();
      this.clearSecondaryOverlays();
      this.fallbackBar?.remove();
      this.detachHoverTarget();
      return;
    }

    // If we previously fell back before custom player controls finished hydrating,
    // probe once right now so we lock onto the native progress bar without flashing fallback.
    if (
      (!this.discoveredBar ||
        this.discoveredBar.isFallback ||
        !this.discoveredBar.barElement?.isConnected) &&
      Date.now() - this.lastDiscoveryAt >= 150
    ) {
      this.rediscoverProgressBar(false, false);
    }

    let host: HTMLElement | null = null;
    let interactive: HTMLElement | null = null;
    let secondaryHosts: HTMLElement[] = [];

    if (this.discoveredBar && !this.discoveredBar.isFallback && this.discoveredBar.barElement?.isConnected) {
      this.fallbackBar?.remove();
      host = this.discoveredBar.barElement;
      interactive = this.discoveredBar.interactiveContainer ?? host;
      secondaryHosts = (this.discoveredBar.secondaryBars ?? []).filter((el) => el.isConnected);
      ensureRelativePosition(host);
    } else {
      host = this.ensureFallbackBarMounted();
      interactive = host;
    }

    if (!host) return;

    if (!this.overlayList) {
      this.overlayList = document.createElement("ul");
      this.overlayList.className = "ssn-segment-overlay";
      this.overlayList.dataset.ssnOwned = "true";
    }
    if (this.overlayList.parentElement !== host) {
      host.appendChild(this.overlayList);
    }

    this.syncOverlayTrackMetrics(this.overlayList, host);
    this.overlayList.replaceChildren(this.buildOverlayFragment(mergedRanges, duration));

    // Synchronize secondary ambient/mini progress bar overlays
    while (this.secondaryOverlays.length > secondaryHosts.length) {
      this.secondaryOverlays.pop()?.remove();
    }
    for (let i = 0; i < secondaryHosts.length; i++) {
      const secHost = secondaryHosts[i];
      ensureRelativePosition(secHost);
      let secList = this.secondaryOverlays[i];
      if (!secList) {
        secList = document.createElement("ul");
        secList.className = "ssn-segment-overlay";
        secList.dataset.ssnOwned = "true";
        this.secondaryOverlays.push(secList);
      }
      if (secList.parentElement !== secHost) {
        secHost.appendChild(secList);
      }
      secList.replaceChildren(this.buildOverlayFragment(mergedRanges, duration));
    }

    if (interactive && interactive !== this.hoverTarget) {
      this.detachHoverTarget();
      interactive.addEventListener("mousemove", this.handleTrackMouseMove);
      interactive.addEventListener("mouseleave", this.handleTrackMouseLeave);
      this.hoverTarget = interactive;
    }
  }

  private detachHoverTarget(): void {
    if (this.hoverTarget) {
      this.hoverTarget.removeEventListener("mousemove", this.handleTrackMouseMove);
      this.hoverTarget.removeEventListener("mouseleave", this.handleTrackMouseLeave);
      this.hoverTarget = null;
    }
    this.hideTooltip();
  }

  private updateHoverTooltip(event: MouseEvent): void {
    if (
      !this.hoverTarget ||
      !this.shouldRenderProgressOverlay() ||
      this.visibleSegments.length === 0 ||
      this.lastDuration <= 0
    ) {
      this.hideTooltip();
      return;
    }

    const rect = this.hoverTarget.getBoundingClientRect();
    if (rect.width <= 0) {
      this.hideTooltip();
      return;
    }

    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const hoverTime = ratio * this.lastDuration;

    let matched: SponsorSegment | null = null;
    for (let i = this.visibleSegments.length - 1; i >= 0; i--) {
      const seg = this.visibleSegments[i];
      if (hoverTime >= seg.start && hoverTime <= seg.end) {
        matched = seg;
        break;
      }
    }

    if (!matched) {
      this.hideTooltip();
      return;
    }

    const tooltipHost =
      document.fullscreenElement instanceof HTMLElement
        ? document.fullscreenElement
        : document.body;

    if (!this.tooltipEl) {
      this.tooltipEl = document.createElement("div");
      this.tooltipEl.className = "ssn-hover-tooltip ssn-hidden";
      this.tooltipEl.dataset.ssnOwned = "true";
    }
    if (this.tooltipEl.parentElement !== tooltipHost) {
      tooltipHost.appendChild(this.tooltipEl);
    }

    const meta = CATEGORY_MAP[matched.category];
    const dot = document.createElement("span");
    dot.className = "ssn-tooltip-dot";
    dot.style.backgroundColor = meta?.color ?? "#00d400";

    const label = `${meta?.shortName ?? matched.category} · ${formatTimeMMSS(matched.start)}-${formatTimeMMSS(matched.end)} (${Math.round(matched.confidence * 100)}%)`;
    this.tooltipEl.replaceChildren(dot, document.createTextNode(label));

    const clampedLeft = Math.max(16, Math.min(window.innerWidth - 16, event.clientX));
    this.tooltipEl.style.left = `${Math.round(clampedLeft)}px`;
    this.tooltipEl.style.top = `${Math.round(rect.top)}px`;
    this.tooltipEl.classList.remove("ssn-hidden");
  }

  private hideTooltip(): void {
    this.tooltipEl?.classList.add("ssn-hidden");
  }

  private scheduleSelfHeal(): void {
    if (this.healScheduled) return;
    this.healScheduled = true;
    window.requestAnimationFrame(() => {
      this.healScheduled = false;
      if (!this.container || !this.container.isConnected) return;
      if (this.activeNotice) {
        this.ensureNoticeStackMounted();
        this.updateNoticeStackLayout();
      }
      if (this.fallbackBar?.isConnected) {
        this.positionFallbackBar();
      }
      if (!this.shouldRenderProgressOverlay()) return;
      const anyOverlayDetached =
        !this.overlayList?.isConnected ||
        this.secondaryOverlays.some((ul) => !ul.isConnected);
      if (anyOverlayDetached) {
        this.rediscoverProgressBar(true);
      } else if (this.discoveredBar?.isFallback && Date.now() - this.lastDiscoveryAt >= 250) {
        // Retry native progress bar discovery promptly as custom player controls hydrate
        this.rediscoverProgressBar(false);
      } else if (this.overlayList?.isConnected && this.discoveredBar?.barElement?.isConnected) {
        this.syncOverlayTrackMetrics(this.overlayList, this.discoveredBar.barElement);
      }
    });
  }

  private detachObservers(): void {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.mutationObserver?.disconnect();
    this.mutationObserver = null;
  }
}
