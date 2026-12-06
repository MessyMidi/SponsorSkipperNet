import {
  getTotalScannedSeconds,
  mergeTimeRanges,
  subtractCoveredRanges,
} from "../core/scan-window";
import {
  clampSeekTarget,
  computeNextBoundaryDelayMs,
  createInitialSkipState,
  evaluateSkipStep,
  getSegmentAction,
  isInsideHalfOpen,
  markSegmentsUndone,
  type SkipEngineState,
} from "../core/skip-engine";
import type { ExtensionSettings, SponsorSegment, TimeRange } from "../shared/types";
import type { NoticeKind, PlayerUI } from "./player-ui";

const MONITOR_THROTTLE_MS = 1500;

interface ActiveNoticeState {
  kind: NoticeKind;
  segments: SponsorSegment[];
  undoStartTime: number;
  targetTime: number;
}

export class SkipController {
  private media: HTMLMediaElement | null = null;
  private readonly ui: PlayerUI;
  private segments: SponsorSegment[] = [];
  private settings: ExtensionSettings;
  private state: SkipEngineState = createInitialSkipState();
  private mediaKey = "";
  private durationHint = 0;
  private scannedRanges: TimeRange[] = [];
  private playbackMonitor: ((time: number, isSeek: boolean) => void) | null = null;
  private onTimeSaved: ((seconds: number) => void) | null = null;
  private recordedSkippedRanges: TimeRange[] = [];
  private lastMonitorEmitAt = 0;

  private readonly extensionSeeks = new WeakMap<HTMLMediaElement, { time: number }>();
  private pendingUserSeek = false;
  private waiting = false;
  private timerId: number | null = null;
  private readonly dismissedManualIds = new Set<string>();
  private activeNotice: ActiveNoticeState | null = null;
  private adSuspended = false;
  private destroyed = false;

  private readonly onTimeUpdate = (): void => {
    this.evaluate(this.pendingUserSeek);
    this.scheduleNextTick();
    if (this.media && !this.media.seeking) {
      this.ui.notifyPlaybackTick();
      this.notifyPlaybackMonitor(this.media.currentTime, false);
    }
  };

  private readonly onSeeking = (): void => {
    if (!this.media) return;
    if (this.isExtensionSeek(this.media)) {
      this.pendingUserSeek = false;
    } else {
      this.pendingUserSeek = true;
    }
  };

  private readonly onSeeked = (): void => {
    if (!this.media) return;
    const wasExtensionSeek = this.isExtensionSeek(this.media);
    if (wasExtensionSeek) {
      this.extensionSeeks.delete(this.media);
      this.pendingUserSeek = false;
      this.evaluate(false);
    } else {
      this.pendingUserSeek = false;
      this.evaluate(true);
    }
    this.scheduleNextTick();
    this.notifyPlaybackMonitor(this.media.currentTime, !wasExtensionSeek);
  };

  private readonly onPlaying = (): void => {
    this.waiting = false;
    this.evaluate(false);
    this.scheduleNextTick();
  };

  private readonly onPause = (): void => {
    this.clearTimer();
    this.evaluate(false);
  };

  private readonly onWaiting = (): void => {
    this.waiting = true;
    this.clearTimer();
  };

  private readonly onRateChange = (): void => {
    this.scheduleNextTick();
  };

  private readonly onLoadedMetadata = (): void => {
    this.refreshOverlays();
    this.evaluate(false);
    this.scheduleNextTick();
  };

  private readonly onKeyDown = (event: KeyboardEvent): void => {
    if (this.destroyed || !this.activeNotice) return;
    if (event.defaultPrevented || event.isComposing) return;
    if (event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
    if (this.isEditableEventTarget(event)) return;

    if (event.key === "Enter") {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) {
        this.handleNoticePrimaryAction();
      }
      return;
    }

    if (event.key === "Backspace") {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) {
        this.dismissActiveNotice();
      }
    }
  };

  constructor(
    ui: PlayerUI,
    initialSettings: ExtensionSettings,
    onTimeSaved?: (seconds: number) => void
  ) {
    this.ui = ui;
    this.settings = initialSettings;
    this.onTimeSaved = onTimeSaved ?? null;
    document.addEventListener("keydown", this.onKeyDown, { capture: true });
  }

  public setOnTimeSaved(cb: ((seconds: number) => void) | null): void {
    this.onTimeSaved = cb;
  }

  public setMedia(media: HTMLMediaElement, mediaKey: string): void {
    if (this.destroyed) return;

    const isSameElement = this.media === media;
    const isSameKey = this.mediaKey === mediaKey && mediaKey !== "";

    if (!isSameElement) {
      this.detachMediaListeners();
    }

    if (!isSameKey) {
      if (this.mediaKey !== "") {
        this.segments = [];
        this.scannedRanges = [];
      }
      this.state = createInitialSkipState();
      this.dismissedManualIds.clear();
      this.recordedSkippedRanges = [];
      this.pendingUserSeek = false;
      this.waiting = false;
      this.lastMonitorEmitAt = 0;
      this.clearActiveNotice();
    }

    this.media = media;
    this.mediaKey = mediaKey;

    if (!isSameElement) {
      this.attachMediaListeners(media);
      this.ui.attachMedia(media);
    }

    this.refreshOverlays();
    this.evaluate(false);
    this.scheduleNextTick();
  }

  public setPlaybackMonitor(cb: ((time: number, isSeek: boolean) => void) | null): void {
    this.playbackMonitor = cb;
    this.lastMonitorEmitAt = 0;
  }

  public setSegments(
    segments: SponsorSegment[],
    durationHint?: number,
    scannedRanges?: TimeRange[]
  ): void {
    if (this.destroyed) return;
    const prevSegments = this.segments;
    this.segments = [...segments];
    if (typeof durationHint === "number" && Number.isFinite(durationHint) && durationHint > 0) {
      this.durationHint = durationHint;
    }
    if (Array.isArray(scannedRanges)) {
      this.scannedRanges = scannedRanges.map((r) => ({ ...r }));
    }

    if (prevSegments.length > 0 && this.segments.length > 0) {
      const nextVisits = { ...this.state.visits };
      let visitsChanged = false;
      for (const nextSeg of this.segments) {
        if (nextVisits[nextSeg.id]) continue;
        for (const oldSeg of prevSegments) {
          if (oldSeg.category !== nextSeg.category) continue;
          const inter = Math.max(
            0,
            Math.min(oldSeg.end, nextSeg.end) - Math.max(oldSeg.start, nextSeg.start)
          );
          if (inter <= 0) continue;
          const union = Math.max(oldSeg.end, nextSeg.end) - Math.min(oldSeg.start, nextSeg.start);
          const minLen = Math.max(
            0.5,
            Math.min(oldSeg.end - oldSeg.start, nextSeg.end - nextSeg.start)
          );
          if ((union > 0 && inter / union >= 0.3) || inter / minLen >= 0.5) {
            const oldVisit = this.state.visits[oldSeg.id];
            if (oldVisit) {
              nextVisits[nextSeg.id] = { ...oldVisit };
              visitsChanged = true;
            }
            if (this.dismissedManualIds.has(oldSeg.id)) {
              this.dismissedManualIds.add(nextSeg.id);
            }
            break;
          }
        }
      }
      if (visitsChanged) {
        this.state = { visits: nextVisits };
      }
    }

    if (this.activeNotice) {
      const stillValid = this.activeNotice.segments.every((noticeSeg) =>
        this.segments.some(
          (cur) =>
            cur.id === noticeSeg.id ||
            (cur.category === noticeSeg.category &&
              Math.min(cur.end, noticeSeg.end) - Math.max(cur.start, noticeSeg.start) >= 1.0)
        )
      );
      if (!stillValid) {
        this.clearActiveNotice();
      }
    }

    this.refreshOverlays();
    this.evaluate(false);
    this.scheduleNextTick();
  }

  public setAdSuspended(suspended: boolean): void {
    if (this.destroyed || this.adSuspended === suspended) return;
    this.adSuspended = suspended;
    if (suspended) {
      this.clearTimer();
      this.clearActiveNotice();
      this.ui.renderSegments([], 0, this.settings, []);
    } else {
      this.refreshOverlays();
      this.evaluate(false);
      this.scheduleNextTick();
    }
  }

  public setSettings(settings: ExtensionSettings): void {
    if (this.destroyed) return;
    this.settings = settings;
    this.refreshOverlays();
    if (!settings.enabled) {
      this.clearTimer();
      this.clearActiveNotice();
      return;
    }
    this.evaluate(false);
    this.scheduleNextTick();
  }

  public seekTo(time: number): void {
    if (this.destroyed || !this.media || !Number.isFinite(time)) return;
    const duration = this.getDuration();
    const clamped = duration > 0 ? Math.max(0, Math.min(time, duration)) : Math.max(0, time);
    this.extensionSeeks.delete(this.media);
    this.pendingUserSeek = true;
    this.media.currentTime = clamped;
    this.scheduleNextTick();
  }

  public resetForNavigation(): void {
    this.clearTimer();
    this.segments = [];
    this.mediaKey = "";
    this.durationHint = 0;
    this.scannedRanges = [];
    this.lastMonitorEmitAt = 0;
    this.state = createInitialSkipState();
    this.dismissedManualIds.clear();
    this.recordedSkippedRanges = [];
    this.pendingUserSeek = false;
    this.waiting = false;
    this.clearActiveNotice();
    this.refreshOverlays();
  }

  public destroy(): void {
    this.destroyed = true;
    document.removeEventListener("keydown", this.onKeyDown, { capture: true });
    this.clearTimer();
    this.detachMediaListeners();
    this.media = null;
    this.segments = [];
    this.scannedRanges = [];
    this.playbackMonitor = null;
    this.onTimeSaved = null;
    this.recordedSkippedRanges = [];
    this.dismissedManualIds.clear();
    this.activeNotice = null;
    this.ui.destroy();
  }

  private getDuration(): number {
    if (this.media && Number.isFinite(this.media.duration) && this.media.duration > 0) {
      return this.media.duration;
    }
    return this.durationHint;
  }

  private notifyPlaybackMonitor(time: number, isSeek: boolean): void {
    if (this.destroyed || !this.playbackMonitor) return;
    if (!Number.isFinite(time) || time < 0) return;

    const now = Date.now();
    if (!isSeek && now - this.lastMonitorEmitAt < MONITOR_THROTTLE_MS) {
      return;
    }
    this.lastMonitorEmitAt = now;
    this.playbackMonitor(time, isSeek);
  }

  private refreshOverlays(): void {
    if (this.adSuspended) {
      this.ui.renderSegments([], 0, this.settings, []);
      return;
    }
    const duration = this.getDuration();
    this.ui.renderSegments(this.segments, duration, this.settings, this.scannedRanges);
  }

  private isEditableEventTarget(event: KeyboardEvent): boolean {
    const isEditableElement = (el: Element | null): boolean => {
      if (!el) return false;
      if (el instanceof HTMLElement && el.isContentEditable) return true;
      if (el.closest("input, textarea, select, [contenteditable=''], [contenteditable='true']")) {
        return true;
      }
      return false;
    };
    const target = event.target instanceof Element ? event.target : null;
    return isEditableElement(target) || isEditableElement(document.activeElement);
  }

  private isTimeInsideNoticeRange(time: number, notice: ActiveNoticeState): boolean {
    if (notice.segments.length === 0) return false;
    const minStart = Math.min(...notice.segments.map((s) => s.start));
    const maxEnd = Math.max(...notice.segments.map((s) => s.end));
    return time >= minStart && time < maxEnd;
  }

  private presentActiveNotice(): void {
    if (!this.activeNotice) return;
    this.ui.showSkipNotice({
      kind: this.activeNotice.kind,
      segments: this.activeNotice.segments,
      durationSec: this.settings.skipNoticeDurationSec,
      onAction: () => this.handleNoticePrimaryAction(),
      onClose: () => this.dismissActiveNotice(),
      onAutoClose: () => {
        this.activeNotice = null;
      },
    });
  }

  private handleNoticePrimaryAction(): void {
    if (this.destroyed || !this.media || !this.activeNotice) return;
    const notice = this.activeNotice;

    if (notice.kind === "pending" || notice.kind === "undone") {
      const fromTime = this.media.currentTime;
      const maxEnd = Math.max(...notice.segments.map((s) => s.end));
      const undoStartTime = Math.min(...notice.segments.map((s) => s.start));
      const target = clampSeekTarget(maxEnd, this.getDuration());

      this.recordSkippedSpan(fromTime, target);
      this.activeNotice = {
        kind: "skipped",
        segments: notice.segments,
        undoStartTime,
        targetTime: target,
      };
      this.performExtensionSeek(this.media, target);
      this.presentActiveNotice();
      this.scheduleNextTick();
      return;
    }

    this.state = markSegmentsUndone(this.state, notice.segments, this.segments);
    for (const seg of notice.segments) {
      this.dismissedManualIds.delete(seg.id);
    }

    const firstEnd = Math.min(...notice.segments.map((s) => s.end));
    const safeInsideOffset = Math.min(
      0.05,
      Math.max(0.01, (firstEnd - notice.undoStartTime) / 4)
    );
    const undoTarget = Math.max(0, notice.undoStartTime + safeInsideOffset);

    this.activeNotice = {
      kind: "undone",
      segments: notice.segments,
      undoStartTime: notice.undoStartTime,
      targetTime: notice.targetTime,
    };
    this.performExtensionSeek(this.media, undoTarget);
    this.presentActiveNotice();
    this.scheduleNextTick();
  }

  private dismissActiveNotice(): void {
    if (!this.activeNotice) return;
    if (this.activeNotice.kind === "pending" || this.activeNotice.kind === "undone") {
      for (const seg of this.activeNotice.segments) {
        this.dismissedManualIds.add(seg.id);
      }
    }
    this.clearActiveNotice();
  }

  private clearActiveNotice(): void {
    this.activeNotice = null;
    this.ui.clearNotices();
  }

  private isExtensionSeek(media: HTMLMediaElement): boolean {
    const record = this.extensionSeeks.get(media);
    if (!record) return false;
    return Math.abs(media.currentTime - record.time) < 0.25;
  }

  private performExtensionSeek(media: HTMLMediaElement, targetTime: number): void {
    this.extensionSeeks.set(media, { time: targetTime });
    this.pendingUserSeek = false;
    media.currentTime = targetTime;
  }

  private recordSkippedSpan(fromTime: number, targetTime: number): void {
    if (!Number.isFinite(fromTime) || !Number.isFinite(targetTime) || targetTime <= fromTime) {
      return;
    }
    const span: TimeRange = { start: Math.max(0, fromTime), end: targetTime };
    const uncovered = subtractCoveredRanges(span, this.recordedSkippedRanges, 0.5);
    const newlySaved = getTotalScannedSeconds(uncovered);
    if (newlySaved >= 0.5) {
      this.recordedSkippedRanges = mergeTimeRanges([...this.recordedSkippedRanges, ...uncovered]);
      this.onTimeSaved?.(Number(newlySaved.toFixed(2)));
    }
  }

  private pruneDismissedManualIds(time: number): void {
    if (this.dismissedManualIds.size === 0) return;
    const byId = new Map<string, SponsorSegment>();
    for (const seg of this.segments) {
      byId.set(seg.id, seg);
    }
    for (const id of Array.from(this.dismissedManualIds)) {
      const seg = byId.get(id);
      if (!seg || !isInsideHalfOpen(time, seg)) {
        this.dismissedManualIds.delete(id);
      }
    }
  }

  private evaluate(isUserSeek: boolean): void {
    if (this.destroyed || !this.media || this.adSuspended) return;
    const media = this.media;
    if (!isUserSeek && media.seeking && this.extensionSeeks.has(media)) {
      return;
    }
    const time = media.currentTime;
    if (!Number.isFinite(time)) return;

    this.pruneDismissedManualIds(time);

    if (
      this.activeNotice &&
      (this.activeNotice.kind === "pending" || this.activeNotice.kind === "undone") &&
      !this.isTimeInsideNoticeRange(time, this.activeNotice)
    ) {
      this.clearActiveNotice();
    }

    const duration = this.getDuration();
    const result = evaluateSkipStep({
      time,
      duration,
      paused: media.paused,
      waiting: this.waiting || media.seeking,
      isUserSeek,
      segments: this.segments,
      settings: this.settings,
      state: this.state,
    });

    this.state = result.nextState;

    switch (result.directive.kind) {
      case "auto_skip": {
        const { segments: skippedSegments, targetTime, undoStartTime } = result.directive;
        this.recordSkippedSpan(time, targetTime);
        this.activeNotice = {
          kind: "skipped",
          segments: skippedSegments,
          undoStartTime,
          targetTime,
        };
        this.performExtensionSeek(media, targetTime);
        this.presentActiveNotice();
        break;
      }

      case "manual_prompt": {
        const seg = result.directive.segment;
        if (this.dismissedManualIds.has(seg.id)) {
          if (
            this.activeNotice &&
            (this.activeNotice.kind === "pending" || this.activeNotice.kind === "undone") &&
            this.activeNotice.segments.some((s) => s.id === seg.id)
          ) {
            this.clearActiveNotice();
          }
          break;
        }
        if (
          !isUserSeek &&
          this.activeNotice?.kind === "skipped" &&
          this.activeNotice.segments.some((s) => s.id === seg.id)
        ) {
          break;
        }
        if (
          this.activeNotice?.kind === "undone" &&
          this.activeNotice.segments.some((s) => s.id === seg.id)
        ) {
          break;
        }
        if (
          this.activeNotice?.kind === "pending" &&
          this.activeNotice.segments.length === 1 &&
          this.activeNotice.segments[0].id === seg.id
        ) {
          break;
        }

        this.activeNotice = {
          kind: "pending",
          segments: [seg],
          undoStartTime: seg.start,
          targetTime: clampSeekTarget(seg.end, duration),
        };
        this.presentActiveNotice();
        break;
      }

      case "none": {
        if (
          this.activeNotice &&
          (this.activeNotice.kind === "pending" || this.activeNotice.kind === "undone")
        ) {
          const stillActionable = this.activeNotice.segments.some((s) => {
            const action = getSegmentAction(s, this.settings);
            return action === "auto" || action === "manual";
          });
          if (!stillActionable || !this.isTimeInsideNoticeRange(time, this.activeNotice)) {
            this.clearActiveNotice();
          }
        }
        break;
      }
    }
  }

  private scheduleNextTick(): void {
    this.clearTimer();
    if (
      this.destroyed ||
      !this.media ||
      this.adSuspended ||
      !this.settings.enabled ||
      this.segments.length === 0 ||
      this.media.paused ||
      this.waiting
    ) {
      return;
    }

    const delayMs = computeNextBoundaryDelayMs(
      this.media.currentTime,
      this.media.playbackRate,
      this.media.paused,
      this.waiting,
      this.segments
    );

    this.timerId = window.setTimeout(() => {
      this.timerId = null;
      this.evaluate(false);
      this.scheduleNextTick();
    }, delayMs);
  }

  private clearTimer(): void {
    if (this.timerId !== null) {
      window.clearTimeout(this.timerId);
      this.timerId = null;
    }
  }

  private attachMediaListeners(media: HTMLMediaElement): void {
    media.addEventListener("timeupdate", this.onTimeUpdate);
    media.addEventListener("seeking", this.onSeeking);
    media.addEventListener("seeked", this.onSeeked);
    media.addEventListener("playing", this.onPlaying);
    media.addEventListener("pause", this.onPause);
    media.addEventListener("waiting", this.onWaiting);
    media.addEventListener("ratechange", this.onRateChange);
    media.addEventListener("loadedmetadata", this.onLoadedMetadata);
  }

  private detachMediaListeners(): void {
    if (!this.media) return;
    this.media.removeEventListener("timeupdate", this.onTimeUpdate);
    this.media.removeEventListener("seeking", this.onSeeking);
    this.media.removeEventListener("seeked", this.onSeeked);
    this.media.removeEventListener("playing", this.onPlaying);
    this.media.removeEventListener("pause", this.onPause);
    this.media.removeEventListener("waiting", this.onWaiting);
    this.media.removeEventListener("ratechange", this.onRateChange);
    this.media.removeEventListener("loadedmetadata", this.onLoadedMetadata);
  }
}
