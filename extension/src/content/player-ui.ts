import { formatTimeMMSS } from "../core/format";
import type { NoticeKind } from "../core/notice-model";
import {
  type DiscoveredProgressBar,
  findProgressBar,
  resolvePlayerContainer,
  TimelineCorrelationTracker,
} from "../core/progress-bar-finder";
import { mergeTimeRanges } from "../core/scan-window";
import { CATEGORY_MAP } from "../shared/categories";
import { getCategoryShortName } from "../shared/i18n";
import type {
  ExtensionSettings,
  SponsorSegment,
  TimeRange,
} from "../shared/types";
import { SkipNoticeStack, type SkipNoticeOptions } from "./skip-notice-stack";

export type { NoticeKind, SkipNoticeOptions };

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
  private readonly noticeStack = new SkipNoticeStack();

  private overlayList: HTMLUListElement | null = null;
  private secondaryOverlays: HTMLUListElement[] = [];
  private fallbackBar: HTMLElement | null = null;
  private fallbackPlayhead: HTMLElement | null = null;
  private hoverTarget: HTMLElement | null = null;
  private tooltipEl: HTMLElement | null = null;

  private resizeObserver: ResizeObserver | null = null;
  private mutationObserver: MutationObserver | null = null;
  private healScheduled = false;
  private lastDiscoveryAt = 0;

  private visibleSegments: SponsorSegment[] = [];
  private scannedRanges: TimeRange[] = [];
  private lastDuration = 0;
  private lastSettings: ExtensionSettings | null = null;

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
    this.container = container;
    this.noticeStack.updateHost(container, media, this.discoveredBar);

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

    if ((!this.container || !this.container.isConnected) && this.media?.isConnected) {
      this.container = resolvePlayerContainer(this.media);
    }
    this.noticeStack.updateHost(this.container, this.media, this.discoveredBar);
    this.noticeStack.upsertNotice({
      ...options,
      media: options.media ?? this.media,
    });
  }

  public dismissSkipNotice(id: string, immediate = false): void {
    this.noticeStack.dismissNotice(id, immediate);
  }

  public setNoticeKeybindTarget(id: string | null): void {
    this.noticeStack.setKeybindTarget(id);
  }

  public clearNotices(): void {
    this.noticeStack.clearAll();
  }

  public destroy(): void {
    if (this.fullscreenListenerAttached) {
      document.removeEventListener("fullscreenchange", this.handleFullscreenChange);
      this.fullscreenListenerAttached = false;
    }
    this.noticeStack.destroy();
    this.detachObservers();
    this.detachHoverTarget();
    this.overlayList?.remove();
    this.clearSecondaryOverlays();
    this.fallbackBar?.remove();
    this.tooltipEl?.remove();

    this.overlayList = null;
    this.fallbackBar = null;
    this.fallbackPlayhead = null;
    this.tooltipEl = null;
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

    const containerChanged = resolvedContainer !== this.container;
    if (containerChanged) {
      this.container = resolvedContainer;
      this.attachObservers(resolvedContainer, this.media);
    }

    const bonuses = this.correlationTracker.sampleContainer(resolvedContainer, this.media);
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
    if (containerChanged || changed) {
      this.noticeStack.updateHost(this.container, this.media, this.discoveredBar);
    }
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

    const label = `${getCategoryShortName(matched.category)} · ${formatTimeMMSS(matched.start)}-${formatTimeMMSS(matched.end)} (${Math.round(matched.confidence * 100)}%)`;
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
      this.noticeStack.syncLayout();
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
