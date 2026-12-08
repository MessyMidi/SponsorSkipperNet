import { formatTimeMMSS } from "../core/format";
import {
  getNoticePresentation,
  NoticeClock,
  type NoticeKind,
  occupiedViewport,
  secondsUntilTime,
  STACK_MOTION,
  stackOffsets,
} from "../core/notice-model";
import { CATEGORY_MAP } from "../shared/categories";
import { formatSegmentReason, getCategoryShortName, t } from "../shared/i18n";
import type { NoticeVisibilityMode, SponsorSegment } from "../shared/types";

export interface SkipNoticeOptions {
  id: string;
  kind: NoticeKind;
  segments: SponsorSegment[];
  durationSec: number;
  visibilityMode: NoticeVisibilityMode;
  showKeybindHint?: boolean;
  media?: HTMLMediaElement | null;
  upcomingStart?: number;
  playbackEnd?: number;
  onAction: () => void;
  onClose: () => void;
  onAutoClose: () => void;
  onHideForever?: () => void;
}

export interface NoticeHostBarInfo {
  barElement: HTMLElement | null;
  isFallback: boolean;
}

type CountdownDisplayMode = "running" | "paused" | "stopped";

interface StackEntry {
  id: string;
  options: SkipNoticeOptions;
  element: HTMLElement;
  panelEl: HTMLElement;
  headerEl: HTMLElement;
  iconSvg: SVGSVGElement;
  titleEl: HTMLElement;
  actionBtn: HTMLButtonElement;
  countBtn: HTMLButtonElement;
  countdownBtn: HTMLButtonElement;
  countdownTextEl: HTMLElement;
  countdownPausedSvg: SVGSVGElement;
  countdownStoppedSvg: SVGSVGElement;
  closeBtn: HTMLButtonElement;
  detailWrapEl: HTMLElement;
  detailInnerEl: HTMLElement;
  detailMetaEl: HTMLElement;
  detailHideBtn: HTMLButtonElement;
  detailListEl: HTMLElement;
  clock: NoticeClock;
  stopped: boolean;
  defaultExpanded: boolean;
  expanded: boolean;
  gap: number;
  offset: number;
  visible: boolean;
  positioned: boolean;
  shown: boolean;
  closing: boolean;
  lastCountdownKey: string;
  finishClose?: () => void;
}

const SVG_NS = "http://www.w3.org/2000/svg";
const SHIELD_SKIP_PATH =
  "M12 2L4 5.4V11.2C4 16.4 7.4 21.1 12 22.5C16.6 21.1 20 16.4 20 11.2V5.4L12 2ZM8.5 8.2L13.3 11.5L8.5 14.8V8.2ZM14.2 8.2H15.8V14.8H14.2V8.2Z";
const CARD_GAP = 6;
const TICK_INTERVAL_MS = 100;
const LEAVE_BRIDGE_MS = 180;
const AUTO_COLLAPSE_MS = 800;

function createSvgElement(
  viewBox: string,
  size: number,
  className: string,
  paths: Array<{ d: string; fillRule?: string; clipRule?: string }>,
  fillColor?: string
): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", className);
  if (fillColor) {
    svg.style.fill = fillColor;
  }
  for (const spec of paths) {
    const p = document.createElementNS(SVG_NS, "path");
    p.setAttribute("d", spec.d);
    if (spec.fillRule) p.setAttribute("fill-rule", spec.fillRule);
    if (spec.clipRule) p.setAttribute("clip-rule", spec.clipRule);
    svg.appendChild(p);
  }
  return svg;
}

function createShieldSkipSvg(size: number, className: string, fillColor?: string): SVGSVGElement {
  return createSvgElement(
    "0 0 24 24",
    size,
    className,
    [{ d: SHIELD_SKIP_PATH, fillRule: "evenodd", clipRule: "evenodd" }],
    fillColor
  );
}

function createPauseSvg(): SVGSVGElement {
  return createSvgElement(
    "0 0 16 16",
    12,
    "ssn-countdown-icon ssn-countdown-paused ssn-hidden",
    [{ d: "M4 3h3v10H4V3zm5 0h3v10H9V3z" }]
  );
}

function createStopSvg(): SVGSVGElement {
  return createSvgElement(
    "0 0 16 16",
    11,
    "ssn-countdown-icon ssn-countdown-stopped ssn-hidden",
    [{ d: "M3.5 3.5h9v9h-9v-9z" }]
  );
}

function createCloseSvg(): SVGSVGElement {
  return createSvgElement(
    "0 0 16 16",
    12,
    "ssn-close-icon",
    [
      {
        d: "M3.72 3.72a.75.75 0 0 1 1.06 0L8 6.94l3.22-3.22a.75.75 0 1 1 1.06 1.06L9.06 8l3.22 3.22a.75.75 0 1 1-1.06 1.06L8 9.06l-3.22 3.22a.75.75 0 0 1-1.06-1.06L6.94 8 3.72 4.78a.75.75 0 0 1 0-1.06Z",
      },
    ]
  );
}

function ensureRelativePosition(el: HTMLElement): void {
  if (el === document.body || el === document.documentElement) return;
  try {
    const pos = window.getComputedStyle(el).position;
    if (pos === "static" || !pos) {
      el.style.position = "relative";
    }
  } catch {
    // Ignore computed style issues
  }
}

function readTranslateY(el: HTMLElement): number {
  const inline = el.style.transform || "";
  const match = /translateY\(\s*([0-9.eE+-]+)px\s*\)/i.exec(inline);
  if (match) {
    const val = Number.parseFloat(match[1]);
    if (Number.isFinite(val)) return val;
  }
  try {
    const tf = window.getComputedStyle(el).transform;
    if (tf && tf !== "none" && typeof DOMMatrixReadOnly !== "undefined") {
      const m = new DOMMatrixReadOnly(tf);
      if (Number.isFinite(m.m42)) return m.m42;
    }
  } catch {
    // Ignore computed style issues in tests
  }
  return 0;
}

function prefersReducedMotion(): boolean {
  try {
    return Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
  } catch {
    return false;
  }
}

function formatCategorySummary(segments: SponsorSegment[]): string {
  const names = Array.from(new Set(segments.map((s) => getCategoryShortName(s.category))));
  return names.join(" + ");
}

function formatNoticeTitle(kind: NoticeKind, segments: SponsorSegment[]): string {
  const label = formatCategorySummary(segments);
  switch (kind) {
    case "upcoming":
      return t("noticeTitleUpcoming", [label]);
    case "skipped":
      return t("noticeTitleSkipped", [label]);
    case "pending":
    case "undone":
      return t("noticeTitlePrompt", [label]);
  }
}

function formatActionLabel(
  kind: NoticeKind,
  compact: boolean,
  showKeybindHint: boolean,
  isBeforeStart: boolean
): string {
  const suffix = !compact && showKeybindHint ? " (Enter)" : "";
  switch (kind) {
    case "upcoming":
      return `${t("noticeActionDontSkip")}${suffix}`;
    case "pending":
      return `${t("noticeActionSkip")}${suffix}`;
    case "skipped":
      return `${t("noticeActionUndo")}${suffix}`;
    case "undone":
      return `${isBeforeStart ? t("noticeActionSkipNow") : t("noticeActionReskip")}${suffix}`;
  }
}

/**
 * Bottom-right stacked skip notice overlay:
 * - Bottom-to-top card stacking with downward detail expansion (hovered headers never jump)
 * - Smooth arrival (`-40px`), exit fade, and survivor downward settle transitions
 * - Overflow peeking stack with `+N` review badge on compact / short players
 * - Interactive countdown badge supporting hover-pause (`❚❚`), click-to-stop (`■`),
 *   and live media-clock countdown for upcoming & manual-prompt segments
 */
export class SkipNoticeStack {
  private host: HTMLElement | null = null;
  private body: HTMLElement | null = null;
  private container: HTMLElement | null = null;
  private media: HTMLMediaElement | null = null;
  private discoveredBar: NoticeHostBarInfo | null = null;

  private entries: StackEntry[] = [];
  private timers = new Set<number>();
  private collapseTimer: number | null = null;
  private leaveTimer: number | null = null;
  private tickInterval: number | null = null;

  private pointer?: StackEntry;
  private stateAnchor?: StackEntry;
  private focus?: StackEntry;
  private keybindTargetId: string | null = null;

  private reviewing = false;
  private busy = 0;
  private suppressHover = false;
  private pressed = false;
  private isCompact = false;
  private windowFocused = typeof document !== "undefined" ? document.hasFocus() : true;
  private disposed = false;

  private available = 0;
  private previousHeight = 0;
  private topInset = 0;
  private bottomInset = 0;
  private bottomReserve = 0;
  private below = 0;
  private visibleLimit = Infinity;

  private readonly onWindowPointerUp = (): void => {
    this.pressed = false;
    if (!this.pointer && !this.focus) {
      this.handlePointerLeave();
    } else {
      this.armAutoCollapse();
    }
  };

  private readonly onWindowBlur = (): void => {
    this.cancelTimer(this.collapseTimer);
    this.collapseTimer = null;
    this.pressed = false;
    this.windowFocused = false;
    for (const entry of this.entries) {
      this.syncEntryClockPause(entry);
    }
    this.tickCountdowns();
  };

  private readonly onWindowFocus = (): void => {
    this.windowFocused = true;
    for (const entry of this.entries) {
      this.syncEntryClockPause(entry);
    }
    this.tickCountdowns();
  };

  private globalListenersAttached = false;

  public updateHost(
    container: HTMLElement | null,
    media: HTMLMediaElement | null,
    discoveredBar?: NoticeHostBarInfo | null
  ): void {
    this.container = container;
    this.media = media;
    if (discoveredBar !== undefined) {
      this.discoveredBar = discoveredBar;
    }

    if (this.entries.length > 0 && this.container?.isConnected) {
      this.ensureMounted();
      this.layout();
    } else if (!this.container && this.host) {
      this.host.remove();
      this.host = null;
      this.body = null;
    }
  }

  public syncLayout(): void {
    if (this.disposed || this.entries.length === 0) return;
    if (this.container?.isConnected) {
      this.ensureMounted();
      this.layout();
    }
  }

  public getActiveIds(): string[] {
    return this.entries.filter((e) => !e.closing).map((e) => e.id);
  }

  public hasNotice(id: string): boolean {
    return this.entries.some((e) => e.id === id && !e.closing);
  }

  public setKeybindTarget(id: string | null): void {
    if (this.keybindTargetId === id) return;
    this.keybindTargetId = id;
    for (const entry of this.entries) {
      this.refreshActionLabel(entry);
    }
  }

  public upsertNotice(options: SkipNoticeOptions): void {
    if (this.disposed || options.segments.length === 0) return;
    if (options.media) {
      this.media = options.media;
    }
    this.ensureMounted();
    if (!this.host || !this.body) return;

    const existing = this.entries.find((e) => e.id === options.id && !e.closing);
    if (existing) {
      this.updateEntryInPlace(existing, options);
      return;
    }

    const entry = this.createEntry(options);
    // Incoming notices queue above the current working set during active interaction.
    if (this.pointer || this.focus || this.busy) {
      const visibleCount = this.entries.filter((item) => item.visible && !item.closing).length;
      this.visibleLimit = Math.min(this.visibleLimit, visibleCount);
    }

    this.entries.push(entry);
    this.body.appendChild(entry.element);
    this.ensureTickRunning();
    this.layout();
    this.tickCountdowns();
  }

  public dismissNotice(id: string, immediate = false): void {
    const entry = this.entries.find((e) => e.id === id);
    if (!entry) return;
    if (immediate) {
      this.removeEntryImmediately(entry);
      return;
    }
    this.dismissEntryAnimated(entry);
  }

  public clearAll(): void {
    this.clearTimers();
    this.stopTick();
    this.pointer = undefined;
    this.stateAnchor = undefined;
    this.focus = undefined;
    this.reviewing = false;
    this.busy = 0;
    this.suppressHover = false;
    this.pressed = false;
    this.visibleLimit = Infinity;
    this.previousHeight = 0;
    this.topInset = 0;
    this.bottomInset = 0;
    this.bottomReserve = 0;

    for (const entry of this.entries) {
      entry.closing = true;
      entry.element.remove();
    }
    this.entries = [];

    if (this.host) {
      this.host.remove();
      this.host = null;
      this.body = null;
    }
    this.detachGlobalListeners();
  }

  public destroy(): void {
    this.disposed = true;
    this.clearAll();
    this.container = null;
    this.media = null;
    this.discoveredBar = null;
  }

  private motionMs(ms: number): number {
    return prefersReducedMotion() ? 0 : ms;
  }

  private scheduleLater(cb: () => void, ms: number): number {
    const id = window.setTimeout(() => {
      this.timers.delete(id);
      if (!this.disposed) cb();
    }, Math.max(0, ms));
    this.timers.add(id);
    return id;
  }

  private cancelTimer(id: number | null): void {
    if (id !== null) {
      window.clearTimeout(id);
      this.timers.delete(id);
    }
  }

  private clearTimers(): void {
    for (const id of this.timers) {
      window.clearTimeout(id);
    }
    this.timers.clear();
    this.collapseTimer = null;
    this.leaveTimer = null;
  }

  private attachGlobalListeners(): void {
    if (this.globalListenersAttached) return;
    document.addEventListener("pointerup", this.onWindowPointerUp);
    window.addEventListener("blur", this.onWindowBlur);
    window.addEventListener("focus", this.onWindowFocus);
    this.globalListenersAttached = true;
  }

  private detachGlobalListeners(): void {
    if (!this.globalListenersAttached) return;
    document.removeEventListener("pointerup", this.onWindowPointerUp);
    window.removeEventListener("blur", this.onWindowBlur);
    window.removeEventListener("focus", this.onWindowFocus);
    this.globalListenersAttached = false;
  }

  private ensureMounted(): void {
    if (!this.container || !this.container.isConnected) return;
    const useFixedBody =
      this.container === document.body || this.container === document.documentElement;
    if (!useFixedBody) {
      ensureRelativePosition(this.container);
    }

    if (!this.host || !this.body) {
      const host = document.createElement("div");
      host.className = "ssn-notice-stack";
      host.dataset.ssnOwned = "true";
      host.style.setProperty("--ssn-move-duration", `${STACK_MOTION.move}ms`);
      host.style.setProperty("--ssn-exit-duration", `${STACK_MOTION.exit}ms`);
      host.style.setProperty("--ssn-settle-duration", `${STACK_MOTION.settle}ms`);

      const body = document.createElement("div");
      body.className = "ssn-notice-stack-body";
      host.appendChild(body);

      this.bindHostEvents(host);
      this.host = host;
      this.body = body;
      this.attachGlobalListeners();
    }

    this.host.classList.toggle("ssn-notice-stack-fixed", useFixedBody);
    const mountParent = useFixedBody ? document.body : this.container;
    if (mountParent && this.host.parentElement !== mountParent) {
      mountParent.appendChild(this.host);
    }
  }

  private bindHostEvents(host: HTMLElement): void {
    host.addEventListener("click", (e) => {
      e.stopPropagation();
      const target = e.target as Element | null;
      if (target?.closest(".ssn-stack-count")) {
        this.openReview(e.detail === 0);
      }
    });
    host.addEventListener("dblclick", (e) => e.stopPropagation());

    host.addEventListener(
      "mousedown",
      (e) => {
        if (e.button === 0 && (e.target as Element | null)?.closest("button")) {
          // Keep keyboard focus on the player so Space/Arrow shortcuts still work.
          e.preventDefault();
        }
      },
      { capture: true }
    );

    host.addEventListener("pointermove", (e) => {
      if (this.busy || this.pressed) return;
      this.suppressHover = false;
      this.cancelTimer(this.leaveTimer);
      this.leaveTimer = null;
      const entry = this.lookupEntry(e.target);
      if (!entry) return;
      if (!entry.visible) {
        this.openReview(false);
        return;
      }
      if (this.pointer !== entry) {
        this.stateAnchor = undefined;
        this.freezePositions();
        this.pointer = entry;
        this.expandEntry(entry);
        this.tickCountdowns();
      }
      this.armAutoCollapse();
    });

    host.addEventListener("pointerover", (e) => {
      if ((e.target as Element | null)?.closest(".ssn-stack-count") && !this.suppressHover) {
        this.openReview(false);
      }
    });

    host.addEventListener("pointerleave", () => {
      this.handlePointerLeave();
    });

    host.addEventListener("pointerdown", (e) => {
      const entry = this.lookupEntry(e.target);
      if (entry?.visible) {
        this.cancelTimer(this.leaveTimer);
        this.leaveTimer = null;
        this.pointer = entry;
        this.stateAnchor = undefined;
      }
      this.pressed = true;
      this.cancelTimer(this.collapseTimer);
      this.collapseTimer = null;
      this.freezePositions();
    });

    host.addEventListener("focusin", (e) => {
      if (this.pressed) return;
      const entry = this.lookupEntry(e.target);
      if (!entry) return;
      this.freezePositions();
      this.focus = entry;
      if (!entry.visible) this.openReview(false);
      this.expandEntry(entry);
      this.tickCountdowns();
      this.armAutoCollapse();
    });

    host.addEventListener("focusout", (e) => {
      this.focus = this.pressed ? undefined : this.lookupEntry(e.relatedTarget);
      if (!this.focus && !this.pointer) {
        this.handlePointerLeave();
      } else {
        this.armAutoCollapse();
      }
    });

    host.addEventListener("transitionend", (e) => {
      const target = e.target as Element | null;
      if (target?.matches(".ssn-stack-card, .ssn-stack-detail")) {
        this.layout();
      }
    });

    host.addEventListener(
      "wheel",
      () => {
        this.cancelTimer(this.collapseTimer);
        this.collapseTimer = null;
      },
      { passive: true }
    );
  }

  private lookupEntry(target: EventTarget | null): StackEntry | undefined {
    if (!target || !(target instanceof Node)) return undefined;
    return this.entries.find((entry) => !entry.closing && entry.element.contains(target));
  }

  private handlePointerLeave(): void {
    this.cancelTimer(this.collapseTimer);
    this.collapseTimer = null;
    this.pointer = undefined;
    if (this.focus || this.busy || this.pressed) return;

    // 180ms bridge allows moving across the 6px card gap without flickering collapse.
    this.leaveTimer = this.scheduleLater(() => {
      this.leaveTimer = null;
      if (this.pointer || this.focus || this.busy) return;
      this.reviewing = false;
      this.stateAnchor = undefined;
      this.visibleLimit = Infinity;
      for (const entry of this.entries) {
        entry.expanded = entry.defaultExpanded;
        entry.gap = entry.expanded ? this.measureDetailHeight(entry) : 0;
      }
      this.layout();
      this.tickCountdowns();
    }, LEAVE_BRIDGE_MS);
  }

  private expandEntry(entry: StackEntry): void {
    if (entry.closing || this.busy || this.suppressHover) return;
    const index = this.entries.indexOf(entry);
    const protectedIndices = [this.pointer, this.focus]
      .filter((item): item is StackEntry => Boolean(item))
      .map((item) => this.entries.indexOf(item));
    if (
      protectedIndices.some((pi) => pi >= 0 && pi < index) &&
      entry.gap < this.measureDetailHeight(entry)
    ) {
      this.layout();
      return;
    }
    entry.expanded = true;
    entry.gap = this.measureDetailHeight(entry);
    this.layout();
  }

  private armAutoCollapse(): void {
    this.cancelTimer(this.collapseTimer);
    this.collapseTimer = null;
    if (this.reviewing || this.busy || this.pressed || (!this.pointer && !this.focus)) return;

    this.collapseTimer = this.scheduleLater(() => {
      this.collapseTimer = null;
      const pIdx = this.pointer ? this.entries.indexOf(this.pointer) : -1;
      const fIdx = this.focus ? this.entries.indexOf(this.focus) : -1;
      const protectedIndex = Math.max(pIdx, fIdx);
      if (protectedIndex < 0 || this.reviewing || this.busy || this.pressed) return;
      this.visibleLimit = this.entries.filter((e) => e.visible && !e.closing).length;
      this.entries.forEach((entry, idx) => {
        if (idx > protectedIndex && !entry.defaultExpanded) {
          entry.expanded = false;
          entry.gap = 0;
        }
      });
      this.layout();
    }, AUTO_COLLAPSE_MS);
  }

  private openReview(focusFirst: boolean): void {
    if (this.reviewing || this.busy) return;
    this.freezePositions();
    this.reviewing = true;
    this.cancelTimer(this.collapseTimer);
    this.collapseTimer = null;
    const firstHidden = this.entries.find((e) => !e.visible && !e.closing);
    this.layout();
    if (firstHidden && this.host) {
      this.host.scrollTop = Math.max(
        0,
        this.previousHeight -
          this.topInset -
          firstHidden.offset -
          this.measureHeaderHeight(firstHidden) -
          12
      );
      if (focusFirst) {
        firstHidden.headerEl.querySelector<HTMLButtonElement>("button")?.focus({
          preventScroll: true,
        });
      }
    }
  }

  private createEntry(options: SkipNoticeOptions): StackEntry {
    const card = document.createElement("div");
    card.className = "ssn-stack-card";
    card.dataset.ssnOwned = "true";
    card.dataset.noticeId = options.id;

    const panelEl = document.createElement("div");
    panelEl.className = "ssn-notice-panel";

    const headerEl = document.createElement("div");
    headerEl.className = "ssn-notice-header";

    const iconSvg = createShieldSkipSvg(18, "ssn-notice-icon");

    const titleEl = document.createElement("span");
    titleEl.className = "ssn-notice-title";

    const actionWrap = document.createElement("span");
    actionWrap.className = "ssn-notice-action-wrap";

    const actionBtn = document.createElement("button");
    actionBtn.type = "button";
    actionBtn.className = "ssn-notice-btn ssn-notice-action";
    actionWrap.appendChild(actionBtn);

    const countBtn = document.createElement("button");
    countBtn.type = "button";
    countBtn.className = "ssn-notice-btn ssn-stack-count";
    countBtn.hidden = true;
    countBtn.setAttribute("aria-label", t("noticeExpandAria"));

    const countdownBtn = document.createElement("button");
    countdownBtn.type = "button";
    countdownBtn.className = "ssn-notice-countdown";

    const countdownTextEl = document.createElement("span");
    countdownTextEl.className = "ssn-countdown-text";
    const countdownPausedSvg = createPauseSvg();
    const countdownStoppedSvg = createStopSvg();
    countdownBtn.append(countdownTextEl, countdownPausedSvg, countdownStoppedSvg);

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "ssn-notice-btn ssn-notice-close";
    closeBtn.setAttribute("aria-label", t("noticeDismissAria"));
    closeBtn.appendChild(createCloseSvg());

    headerEl.append(iconSvg, titleEl, actionWrap, countBtn, countdownBtn, closeBtn);

    const detailWrapEl = document.createElement("div");
    detailWrapEl.className = "ssn-stack-detail";

    const detailInnerEl = document.createElement("div");
    detailInnerEl.className = "ssn-stack-detail-inner";

    const detailRow = document.createElement("div");
    detailRow.className = "ssn-detail-row";

    const detailMetaEl = document.createElement("div");
    detailMetaEl.className = "ssn-detail-meta";

    const detailHideBtn = document.createElement("button");
    detailHideBtn.type = "button";
    detailHideBtn.className = "ssn-notice-btn ssn-detail-hide";
    detailHideBtn.textContent = t("noticeHideBtn");
    detailHideBtn.title = t("noticeHideTitle");

    detailRow.append(detailMetaEl, detailHideBtn);

    const detailListEl = document.createElement("div");
    detailListEl.className = "ssn-detail-segments ssn-hidden";

    detailInnerEl.append(detailRow, detailListEl);
    detailWrapEl.appendChild(detailInnerEl);

    panelEl.append(headerEl, detailWrapEl);
    card.appendChild(panelEl);

    const presentation = getNoticePresentation(options.visibilityMode, options.kind);
    const totalMs = Math.max(1000, Math.round(options.durationSec * 1000));

    const entry: StackEntry = {
      id: options.id,
      options,
      element: card,
      panelEl,
      headerEl,
      iconSvg,
      titleEl,
      actionBtn,
      countBtn,
      countdownBtn,
      countdownTextEl,
      countdownPausedSvg,
      countdownStoppedSvg,
      closeBtn,
      detailWrapEl,
      detailInnerEl,
      detailMetaEl,
      detailHideBtn,
      detailListEl,
      clock: new NoticeClock(totalMs),
      stopped: false,
      defaultExpanded: !presentation.collapsed,
      expanded: !presentation.collapsed,
      gap: 0,
      offset: 0,
      visible: false,
      positioned: false,
      shown: false,
      closing: false,
      lastCountdownKey: "",
    };

    actionBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!entry.closing) {
        entry.options.onAction();
      }
    });

    countdownBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (entry.closing || this.isMediaTimed(entry)) return;
      entry.stopped = !entry.stopped;
      this.syncEntryClockPause(entry);
      this.renderEntryCountdown(entry);
    });

    closeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (entry.closing) return;
      const onClose = entry.options.onClose;
      this.dismissEntryAnimated(entry);
      onClose();
    });

    detailHideBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (entry.closing) return;
      const onHide = entry.options.onHideForever;
      this.dismissEntryAnimated(entry);
      onHide?.();
    });

    this.applyEntryContent(entry, options, true);
    return entry;
  }

  private updateEntryInPlace(entry: StackEntry, options: SkipNoticeOptions): void {
    const prevKind = entry.options.kind;
    const prevDuration = entry.options.durationSec;
    entry.options = options;

    // Keep card anchored in place without replaying entrance animation.
    entry.element.classList.remove("ssn-stack-arriving");
    if (!this.pointer && !this.focus && entry.visible) {
      this.stateAnchor = entry;
    }

    const kindChanged = prevKind !== options.kind;
    if (kindChanged || prevDuration !== options.durationSec) {
      entry.stopped = false;
      entry.clock.reset(Math.max(1000, Math.round(options.durationSec * 1000)));
    }

    this.applyEntryContent(entry, options, kindChanged);
    this.freezePositions();
    entry.expanded =
      entry.defaultExpanded || entry === this.pointer || entry === this.focus;
    entry.gap = entry.expanded ? this.measureDetailHeight(entry) : 0;
    this.layout();
    this.tickCountdowns();
  }

  private applyEntryContent(
    entry: StackEntry,
    options: SkipNoticeOptions,
    updatePresentation: boolean
  ): void {
    const primary = options.segments[0];
    const primaryMeta = CATEGORY_MAP[primary.category];
    const presentation = getNoticePresentation(options.visibilityMode, options.kind);

    entry.iconSvg.style.fill = primaryMeta?.color ?? "#00d400";
    const title = formatNoticeTitle(options.kind, options.segments);
    entry.titleEl.textContent = title;
    entry.titleEl.title = title;

    entry.element.classList.toggle("ssn-notice-upcoming", options.kind === "upcoming");
    entry.panelEl.classList.toggle("ssn-notice-faded", presentation.faded);

    if (updatePresentation) {
      entry.defaultExpanded = !presentation.collapsed;
      if (entry !== this.pointer && entry !== this.focus) {
        entry.expanded = entry.defaultExpanded;
      }
    }

    this.refreshActionLabel(entry);

    // Detail drawer content
    const minStart = Math.min(...options.segments.map((s) => s.start));
    const maxEnd = Math.max(...options.segments.map((s) => s.end));
    const spanSec = Math.max(1, Math.round(maxEnd - minStart));
    const rangeStr = `${formatTimeMMSS(minStart)} - ${formatTimeMMSS(maxEnd)} (${spanSec}s)`;
    const avgConf = Math.round(
      (options.segments.reduce((sum, s) => sum + s.confidence, 0) / options.segments.length) * 100
    );
    const reasonText = options.segments
      .map((s) => (s.reason.trim() ? formatSegmentReason(s.reason, s.confidence) : ""))
      .filter(Boolean)
      .join("; ");

    const parts = [rangeStr, `${avgConf}%`];
    if (reasonText) parts.push(reasonText);
    entry.detailMetaEl.textContent = parts.join(" · ");

    entry.countBtn.setAttribute("aria-label", t("noticeExpandAria"));
    entry.closeBtn.setAttribute("aria-label", t("noticeDismissAria"));
    entry.detailHideBtn.textContent = t("noticeHideBtn");
    entry.detailHideBtn.title = t("noticeHideTitle");

    const showHideBtn =
      Boolean(options.onHideForever) &&
      (options.kind === "skipped" || options.kind === "upcoming");
    entry.detailHideBtn.classList.toggle("ssn-hidden", !showHideBtn);

    if (options.segments.length > 1) {
      entry.detailListEl.replaceChildren();
      for (const seg of options.segments) {
        const row = document.createElement("div");
        row.className = "ssn-detail-seg-item";
        const dot = document.createElement("span");
        dot.className = "ssn-detail-seg-dot";
        dot.style.backgroundColor = CATEGORY_MAP[seg.category]?.color ?? "#00d400";
        const text = document.createElement("span");
        const catName = getCategoryShortName(seg.category);
        text.textContent = `${catName} ${formatTimeMMSS(seg.start)}-${formatTimeMMSS(seg.end)}`;
        row.append(dot, text);
        entry.detailListEl.appendChild(row);
      }
      entry.detailListEl.classList.remove("ssn-hidden");
    } else {
      entry.detailListEl.replaceChildren();
      entry.detailListEl.classList.add("ssn-hidden");
    }

    const mediaTimed = this.isMediaTimed(entry);
    entry.countdownBtn.disabled = mediaTimed;
    entry.countdownBtn.title = mediaTimed
      ? options.kind === "upcoming"
        ? t("noticeCountdownUpcomingTitle")
        : t("noticeCountdownRemainingTitle")
      : t("noticeCountdownToggleTitle");

    entry.lastCountdownKey = "";
    this.syncEntryClockPause(entry);
    this.renderEntryCountdown(entry);
  }

  private refreshActionLabel(entry: StackEntry): void {
    const showHint =
      entry.options.showKeybindHint !== undefined
        ? entry.options.showKeybindHint
        : this.keybindTargetId === entry.id;
    const minStart = Math.min(...entry.options.segments.map((s) => s.start));
    const media = entry.options.media ?? this.media;
    const isBeforeStart =
      entry.options.kind === "undone" &&
      Boolean(media && Number.isFinite(media.currentTime) && media.currentTime < minStart);
    entry.actionBtn.textContent = formatActionLabel(
      entry.options.kind,
      this.isCompact,
      showHint,
      isBeforeStart
    );
  }

  private isMediaTimed(entry: StackEntry): boolean {
    return (
      entry.options.upcomingStart !== undefined || entry.options.playbackEnd !== undefined
    );
  }

  private syncEntryClockPause(entry: StackEntry): void {
    const shouldPause =
      !this.windowFocused ||
      !entry.visible ||
      Boolean(this.pointer) ||
      Boolean(this.focus) ||
      Boolean(this.busy) ||
      this.reviewing ||
      entry.stopped ||
      this.isMediaTimed(entry);
    entry.clock.setPaused(shouldPause);
  }

  private ensureTickRunning(): void {
    if (this.tickInterval !== null) return;
    this.tickInterval = window.setInterval(() => {
      this.tickCountdowns();
    }, TICK_INTERVAL_MS);
  }

  private stopTick(): void {
    if (this.tickInterval !== null) {
      window.clearInterval(this.tickInterval);
      this.tickInterval = null;
    }
  }

  private tickCountdowns(): void {
    if (this.disposed) return;
    if (this.entries.length === 0) {
      this.stopTick();
      return;
    }

    const snapshot = [...this.entries];
    for (const entry of snapshot) {
      if (entry.closing) continue;
      this.renderEntryCountdown(entry);
    }
  }

  private renderEntryCountdown(entry: StackEntry): void {
    const media = entry.options.media ?? this.media;
    const upcomingStart = entry.options.upcomingStart;
    const playbackEnd = entry.options.playbackEnd;

    let seconds = 0;
    let mode: CountdownDisplayMode = "running";

    if (upcomingStart !== undefined) {
      seconds = media
        ? secondsUntilTime(media.currentTime, media.playbackRate, upcomingStart)
        : 0;
      mode = media?.paused ? "paused" : "running";
    } else if (playbackEnd !== undefined) {
      seconds = media
        ? secondsUntilTime(media.currentTime, media.playbackRate, playbackEnd)
        : 0;
      mode = media?.paused ? "paused" : "running";
    } else {
      const limitMs = Math.max(1000, Math.round(entry.options.durationSec * 1000));
      const remainingMs = entry.clock.read(limitMs);
      if (remainingMs <= 0) {
        const onAutoClose = entry.options.onAutoClose;
        this.dismissEntryAnimated(entry);
        onAutoClose();
        return;
      }
      seconds = Math.max(1, Math.ceil(remainingMs / 1000));
      mode = entry.stopped
        ? "stopped"
        : entry.clock.isPaused()
          ? "paused"
          : "running";
    }

    const key = `${mode}:${seconds}`;
    if (key === entry.lastCountdownKey) return;
    entry.lastCountdownKey = key;

    entry.countdownTextEl.textContent = `${seconds}s`;
    entry.countdownTextEl.classList.toggle("ssn-hidden", mode !== "running");
    entry.countdownPausedSvg.classList.toggle("ssn-hidden", mode !== "paused");
    entry.countdownStoppedSvg.classList.toggle("ssn-hidden", mode !== "stopped");

    const ariaLabel =
      mode === "stopped"
        ? t("noticeCountdownStoppedAria")
        : mode === "paused"
          ? t("noticeCountdownPausedAria")
          : t("noticeCountdownSecondsAria", [seconds]);
    entry.countdownBtn.setAttribute("aria-label", ariaLabel);
  }

  private dismissEntryAnimated(entry: StackEntry): void {
    if (entry.closing) return;
    entry.closing = true;
    entry.clock.setPaused(true);
    entry.element.setAttribute("inert", "");
    entry.element.classList.add("ssn-stack-exiting");

    const exitMs = this.motionMs(STACK_MOTION.exit);
    const settleMs = this.motionMs(STACK_MOTION.settle);

    if (exitMs === 0) {
      this.removeEntryImmediately(entry);
      return;
    }

    this.stateAnchor = undefined;
    this.freezePositions();
    this.busy++;
    this.host?.classList.add("ssn-stack-settling");
    this.suppressHover = true;
    this.cancelTimer(this.collapseTimer);
    this.collapseTimer = null;
    this.visibleLimit = this.entries.filter((item) => item.visible && !item.closing).length;

    const finalize = () => {
      this.finalizeEntryRemoval(entry);
      if (this.entries.length > 0) {
        this.layout();
      }
      this.scheduleLater(() => {
        this.busy = Math.max(0, this.busy - 1);
        if (this.busy === 0) {
          this.host?.classList.remove("ssn-stack-settling");
          this.visibleLimit = Infinity;
          this.suppressHover = false;
          if (this.entries.length > 0) {
            this.layout();
          }
        }
      }, settleMs);
    };

    entry.finishClose = finalize;
    this.scheduleLater(finalize, exitMs);
  }

  private removeEntryImmediately(entry: StackEntry): void {
    entry.closing = true;
    this.finalizeEntryRemoval(entry);
    if (this.entries.length > 0) {
      this.layout();
    }
  }

  private finalizeEntryRemoval(entry: StackEntry): void {
    entry.element.remove();
    this.entries = this.entries.filter((item) => item !== entry);
    if (this.pointer === entry) this.pointer = undefined;
    if (this.stateAnchor === entry) this.stateAnchor = undefined;
    if (this.focus === entry) this.focus = undefined;

    if (this.entries.length === 0) {
      this.stopTick();
      this.reviewing = false;
      this.busy = 0;
      this.suppressHover = false;
      this.visibleLimit = Infinity;
      this.previousHeight = 0;
      this.topInset = 0;
      this.bottomInset = 0;
      this.bottomReserve = 0;
      if (this.host) {
        this.host.remove();
        this.host = null;
        this.body = null;
      }
      this.detachGlobalListeners();
    }
  }

  private measureHeaderHeight(entry: StackEntry): number {
    const h = entry.headerEl.offsetHeight || entry.headerEl.getBoundingClientRect().height;
    if (h > 0) return h;
    return this.isCompact ? 34 : 40;
  }

  private measureDetailHeight(entry: StackEntry): number {
    const raw =
      entry.detailInnerEl.getBoundingClientRect().height || entry.detailInnerEl.scrollHeight || 0;
    const room =
      entry === this.entries[0]
        ? this.bottomReserve + this.below
        : Math.max(0, this.available - this.measureHeaderHeight(entry));
    if (room <= 0) return raw;
    return Math.min(raw, room);
  }

  private freezePositions(): void {
    const visible = this.entries.filter((e) => e.visible && !e.closing);
    if (visible.length === 0 || !this.body) return;
    const offsets = visible.map((e) => -readTranslateY(e.element) + this.bottomInset);
    visible.forEach((entry, index) => {
      if (index > 0) {
        const gap = Math.max(
          0,
          offsets[index] -
            offsets[index - 1] -
            this.measureHeaderHeight(visible[index - 1]) -
            CARD_GAP
        );
        if (Math.abs(gap - entry.gap) > 0.01) entry.expanded = false;
        entry.gap = gap;
      }
      entry.element.style.transition = "none";
      entry.element.style.transform = `translateY(${this.bottomInset - offsets[index]}px)`;
      entry.offset = offsets[index];
    });
    void this.body.offsetHeight;
    visible.forEach((entry) => entry.element.style.removeProperty("transition"));
  }

  private computeAnchorBox(): {
    width: number;
    height: number;
    bottomPx: number;
    rightPx: number;
    compact: boolean;
  } {
    const container = this.container;
    const media = this.media;
    const useFixedBody =
      !container || container === document.body || container === document.documentElement;

    const mediaRect =
      media && media.isConnected ? media.getBoundingClientRect() : null;
    const containerRect =
      container && container.isConnected ? container.getBoundingClientRect() : null;

    const refWidth =
      mediaRect && mediaRect.width > 0
        ? mediaRect.width
        : containerRect && containerRect.width > 0
          ? containerRect.width
          : window.innerWidth || 800;
    const refHeight =
      mediaRect && mediaRect.height > 0
        ? mediaRect.height
        : containerRect && containerRect.height > 0
          ? containerRect.height
          : window.innerHeight || 450;

    const compact = refWidth > 0 && (refWidth <= 480 || refHeight <= 270);
    const baseBottom = compact ? 44 : 68;
    const baseRight = compact ? 8 : 12;

    if (useFixedBody) {
      if (mediaRect && mediaRect.width > 0 && mediaRect.height > 0) {
        const rightPx = Math.max(
          baseRight,
          Math.round((window.innerWidth || mediaRect.right) - mediaRect.right + baseRight)
        );
        const bottomPx = Math.max(
          baseBottom,
          Math.round((window.innerHeight || mediaRect.bottom) - mediaRect.bottom + baseBottom)
        );
        return {
          width: mediaRect.width,
          height: mediaRect.height,
          bottomPx,
          rightPx,
          compact,
        };
      }
      return {
        width: window.innerWidth || 800,
        height: window.innerHeight || 450,
        bottomPx: baseBottom,
        rightPx: baseRight,
        compact,
      };
    }

    let bottomPx = baseBottom;
    let rightPx = baseRight;
    if (containerRect && containerRect.width > 0 && containerRect.height > 0) {
      if (mediaRect && mediaRect.width > 0 && mediaRect.height > 0) {
        const borderTop = container.clientTop || 0;
        const borderBottom = Math.max(
          0,
          container.offsetHeight - container.clientHeight - borderTop
        );
        const mediaBottomInset = Math.max(
          0,
          containerRect.bottom - borderBottom - mediaRect.bottom
        );
        bottomPx += Math.round(mediaBottomInset);
      }

      const barEl = this.discoveredBar?.barElement;
      if (barEl && barEl.isConnected && !this.discoveredBar?.isFallback) {
        const barRect = barEl.getBoundingClientRect();
        if (barRect.height > 0 && barRect.top >= containerRect.top) {
          const barTopFromBottom = containerRect.bottom - barRect.top;
          if (barTopFromBottom > 0 && barTopFromBottom < containerRect.height * 0.45) {
            bottomPx = Math.max(bottomPx, Math.round(barTopFromBottom + 14));
          }
        }
      }

      return {
        width: containerRect.width,
        height: containerRect.height,
        bottomPx,
        rightPx,
        compact,
      };
    }

    return {
      width: refWidth,
      height: refHeight,
      bottomPx,
      rightPx,
      compact,
    };
  }

  private layout(): void {
    if (this.disposed || !this.host || !this.body || this.entries.length === 0) return;

    const anchorBox = this.computeAnchorBox();
    const compactChanged = anchorBox.compact !== this.isCompact;
    this.isCompact = anchorBox.compact;
    this.host.classList.toggle("ssn-compact", this.isCompact);
    this.host.style.right = `${anchorBox.rightPx}px`;

    if (compactChanged) {
      for (const entry of this.entries) {
        this.refreshActionLabel(entry);
      }
    }

    const bottom = anchorBox.bottomPx;
    this.available = Math.max(40, anchorBox.height - bottom - 12);
    this.below = Math.max(0, bottom - 12);

    const first = this.entries[0];
    const firstHeader = this.measureHeaderHeight(first);
    const anchor = !this.busy ? this.pointer ?? this.focus ?? this.stateAnchor : undefined;

    // Reserve detail space below the bottom-most card so expanding it opens downward
    // without ever shifting the header or action button under the user's cursor.
    const rawFirstDetail =
      first.detailInnerEl.getBoundingClientRect().height || first.detailInnerEl.scrollHeight || 34;
    const reserveTarget = Math.max(34, Math.ceil(rawFirstDetail));
    const reserve = anchor && this.bottomReserve ? this.bottomReserve : reserveTarget;
    this.bottomReserve = Math.min(reserve, Math.max(0, this.available - firstHeader));

    const oldScroll = this.host.scrollTop;
    const oldOrigin = this.previousHeight - oldScroll;
    const containerRect = this.container?.getBoundingClientRect();
    const hostTop =
      containerRect && containerRect.height > 0
        ? containerRect.bottom - bottom - this.available
        : (window.innerHeight || anchorBox.height) - bottom - this.available;
    const previousBottomInset = this.bottomInset;
    const anchorTop =
      anchor?.visible && anchor.headerEl.getBoundingClientRect().height > 0
        ? anchor.headerEl.getBoundingClientRect().top - hostTop
        : undefined;

    const previousVisible = new Set(this.entries.filter((e) => e.visible));
    const prevTransforms = new Map(this.entries.map((e) => [e, readTranslateY(e.element)]));

    const measurements = this.entries.map((entry) => {
      if (entry.expanded) {
        entry.gap = this.measureDetailHeight(entry);
      }
      return {
        header: this.measureHeaderHeight(entry),
        detailGap: entry.gap,
      };
    });
    const offsets = stackOffsets(measurements, this.bottomReserve, CARD_GAP);
    this.entries.forEach((entry, idx) => {
      entry.offset = offsets[idx];
    });

    let origin =
      this.reviewing || this.busy || this.suppressHover
        ? Math.max(this.available, oldOrigin)
        : this.available;
    if (anchorTop !== undefined && anchor) {
      origin = anchorTop + anchor.offset + this.measureHeaderHeight(anchor);
    }

    let visibleCount = 0;
    let folded = false;
    for (const entry of this.entries) {
      const protectedCard = entry === this.pointer || entry === this.focus;
      const headerH = this.measureHeaderHeight(entry);
      const fits = entry.offset + headerH <= origin - 20;
      entry.visible =
        this.reviewing ||
        (!folded && (protectedCard || (fits && visibleCount < this.visibleLimit))) ||
        visibleCount === 0;
      if (entry.visible) {
        visibleCount++;
      } else {
        folded = true;
      }

      const detailH = entry.expanded ? this.measureDetailHeight(entry) : 0;
      entry.element.style.setProperty("--ssn-detail-height", `${detailH}px`);
      entry.element.setAttribute("aria-expanded", String(entry.expanded));
      entry.element.setAttribute("data-default-expanded", String(entry.defaultExpanded));
      entry.element.classList.toggle("ssn-stack-folded", !entry.visible);
      entry.element.toggleAttribute("inert", entry.closing);
      entry.panelEl.toggleAttribute("inert", !entry.visible || entry.closing);
      entry.element.setAttribute("aria-hidden", String(!entry.visible));
      this.syncEntryClockPause(entry);
    }

    const hidden = this.entries.filter((e) => !e.visible);
    const visibleList = this.entries.filter((e) => e.visible);
    const highest = visibleList[visibleList.length - 1];
    const highestHeader = highest ? this.measureHeaderHeight(highest) : 0;
    const contentHeight = highest ? highest.offset + highestHeader + 20 : 0;
    const height = Math.max(
      this.available,
      origin,
      contentHeight,
      this.reviewing || this.busy ? this.previousHeight : 0
    );

    const bounds = visibleList.map((entry) => ({
      top: origin - entry.offset - this.measureHeaderHeight(entry),
      bottom: origin - entry.offset + (entry.expanded ? this.measureDetailHeight(entry) : 0),
    }));
    if (highest && hidden.length > 0) {
      bounds.push({
        top: origin - highest.offset - highestHeader - Math.min(hidden.length, 2) * 8,
        bottom: origin - highest.offset,
      });
    }

    const insets = occupiedViewport(this.available, bounds, this.below);
    this.topInset = insets.top;
    this.bottomInset = insets.bottom;
    const viewportHeight = Math.max(40, this.available - this.topInset - this.bottomInset);

    this.host.style.bottom = `${bottom + this.bottomInset}px`;
    this.host.style.height = `${viewportHeight}px`;
    this.body.style.height = `${Math.max(viewportHeight, height - this.topInset - this.bottomInset)}px`;
    this.host.classList.toggle("ssn-stack-reviewing", this.reviewing);
    this.host.classList.toggle("ssn-stack-scrollable", height > this.available);
    this.host.scrollTop = Math.max(0, height - origin);

    const originChange =
      height - this.host.scrollTop - oldOrigin - (this.bottomInset - previousBottomInset);
    if (this.previousHeight > 0 && Math.abs(originChange) > 0.01) {
      previousVisible.forEach((entry) => {
        entry.element.style.transition = "none";
        entry.element.style.transform = `translateY(${(prevTransforms.get(entry) ?? 0) - originChange}px)`;
      });
      void this.body.offsetHeight;
      previousVisible.forEach((entry) => entry.element.style.removeProperty("transition"));
    }

    const entering = this.entries.filter(
      (e) => !e.positioned || (e.visible && !previousVisible.has(e) && !e.shown)
    );
    entering.forEach((e) => {
      e.element.style.transition = "none";
    });

    const moveMs = this.motionMs(STACK_MOTION.move);
    for (const entry of this.entries) {
      const showCount = entry === highest && hidden.length > 0;
      entry.countBtn.textContent = showCount ? `+${hidden.length}` : "";
      entry.countBtn.hidden = !showCount;

      if (entry.visible) {
        entry.element.style.visibility = "visible";
        entry.element.style.clipPath = "";
        entry.element.style.transform = `translateY(${this.bottomInset - entry.offset}px)`;
        if (!entry.shown) {
          entry.shown = true;
          if (moveMs > 0) {
            entry.element.classList.add("ssn-stack-arriving");
            this.scheduleLater(() => {
              entry.element.classList.remove("ssn-stack-arriving");
            }, moveMs);
          }
        }
      } else if (highest) {
        const hiddenIndex = hidden.indexOf(entry);
        entry.element.style.visibility = hiddenIndex < 2 ? "visible" : "hidden";
        entry.element.style.clipPath = "inset(0 0 calc(100% - 10px) 0)";
        const peekOffset =
          highest.offset +
          highestHeader +
          (hiddenIndex + 1) * 8 -
          this.measureHeaderHeight(entry);
        entry.element.style.transform = `translateY(${this.bottomInset - peekOffset}px)`;
        entry.element.style.setProperty("--ssn-detail-height", "0px");
      }
    }

    if (entering.length > 0) {
      void this.body.offsetHeight;
      entering.forEach((entry) => {
        entry.positioned = true;
        entry.element.style.removeProperty("transition");
      });
    }

    this.previousHeight = height;
  }
}
