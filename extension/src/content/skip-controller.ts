import { UpcomingSkipDecision } from "../core/notice-model";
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
  findUpcomingAutoSkipCandidate,
  getSegmentAction,
  isInsideHalfOpen,
  markSegmentsUndone,
  type SkipEngineState,
} from "../core/skip-engine";
import type { ExtensionSettings, SponsorSegment, TimeRange } from "../shared/types";
import type { NoticeKind, PlayerUI } from "./player-ui";

const MONITOR_THROTTLE_MS = 1500;

interface ManagedNoticeState {
  id: string;
  kind: NoticeKind;
  segments: SponsorSegment[];
  undoStartTime: number;
  targetTime: number;
  upcomingStart?: number;
  playbackEnd?: number;
  createdBeforeStart?: boolean;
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
  private onHideNotices: (() => void) | null = null;
  private recordedSkippedRanges: TimeRange[] = [];
  private lastMonitorEmitAt = 0;

  private readonly extensionSeeks = new WeakMap<HTMLMediaElement, { time: number }>();
  private pendingUserSeek = false;
  private waiting = false;
  private timerId: number | null = null;
  private readonly dismissedManualIds = new Set<string>();
  private readonly dismissedUpcomingIds = new Set<string>();
  private readonly upcomingDecisions = new UpcomingSkipDecision();
  private readonly notices = new Map<string, ManagedNoticeState>();
  private noticeSeq = 0;
  private adSuspended = false;
  private navigationSuspended = false;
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
    if (this.destroyed || this.notices.size === 0) return;
    if (event.defaultPrevented || event.isComposing) return;
    if (event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
    if (this.isEditableEventTarget(event)) return;

    const target = this.getPrimaryActionableNotice();
    if (!target) return;

    if (event.key === "Enter") {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) {
        this.handleNoticePrimaryAction(target.id);
      }
      return;
    }

    if (event.key === "Backspace") {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) {
        this.dismissNoticeById(target.id);
      }
    }
  };

  constructor(
    ui: PlayerUI,
    initialSettings: ExtensionSettings,
    onTimeSaved?: (seconds: number) => void,
    onHideNotices?: () => void
  ) {
    this.ui = ui;
    this.settings = initialSettings;
    this.onTimeSaved = onTimeSaved ?? null;
    this.onHideNotices = onHideNotices ?? null;
    document.addEventListener("keydown", this.onKeyDown, { capture: true });
  }

  public setOnTimeSaved(cb: ((seconds: number) => void) | null): void {
    this.onTimeSaved = cb;
  }

  public setOnHideNotices(cb: (() => void) | null): void {
    this.onHideNotices = cb;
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
      this.dismissedUpcomingIds.clear();
      this.upcomingDecisions.clear();
      this.recordedSkippedRanges = [];
      this.pendingUserSeek = false;
      this.waiting = false;
      this.lastMonitorEmitAt = 0;
      this.clearAllNotices();
    }

    this.media = media;
    this.mediaKey = mediaKey;
    this.navigationSuspended = false;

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
            if (this.dismissedUpcomingIds.has(oldSeg.id)) {
              this.dismissedUpcomingIds.add(nextSeg.id);
            }
            if (this.upcomingDecisions.isCancelled(this.mediaKey, [oldSeg.id])) {
              this.upcomingDecisions.set(this.mediaKey, [nextSeg.id], false);
            }
            break;
          }
        }
      }
      if (visitsChanged) {
        this.state = { visits: nextVisits };
      }
    }

    const duration = this.getDuration();
    for (const notice of Array.from(this.notices.values())) {
      const mapped: SponsorSegment[] = [];
      const seenMappedIds = new Set<string>();
      let allMatched = true;
      for (const noticeSeg of notice.segments) {
        const match = this.findMatchingCurrentSegment(noticeSeg);
        if (!match) {
          allMatched = false;
          break;
        }
        if (!seenMappedIds.has(match.id)) {
          seenMappedIds.add(match.id);
          mapped.push(match);
        }
      }
      if (!allMatched || mapped.length === 0) {
        this.removeNoticeState(notice.id, false);
        continue;
      }

      mapped.sort((a, b) => a.start - b.start);
      const segmentsChanged =
        mapped.length !== notice.segments.length ||
        mapped.some((seg, idx) => {
          const prev = notice.segments[idx];
          return (
            !prev ||
            prev.id !== seg.id ||
            prev.start !== seg.start ||
            prev.end !== seg.end ||
            prev.confidence !== seg.confidence
          );
        });

      if (segmentsChanged) {
        const minStart = Math.min(...mapped.map((s) => s.start));
        const maxEnd = Math.max(...mapped.map((s) => s.end));
        const updated: ManagedNoticeState =
          notice.kind === "skipped"
            ? {
                ...notice,
                segments: mapped,
              }
            : {
                ...notice,
                segments: mapped,
                undoStartTime: minStart,
                targetTime: clampSeekTarget(maxEnd, duration),
                upcomingStart: notice.kind === "upcoming" ? minStart : undefined,
                playbackEnd:
                  notice.kind === "pending" || notice.kind === "undone" ? maxEnd : undefined,
              };
        if (this.isSuspended()) {
          this.notices.set(updated.id, updated);
        } else {
          this.presentNotice(updated);
        }
      }
    }

    this.refreshOverlays();
    this.evaluate(false);
    this.scheduleNextTick();
  }

  public setAdSuspended(suspended: boolean): void {
    if (this.destroyed || this.adSuspended === suspended) return;
    this.adSuspended = suspended;
    if (this.isSuspended()) {
      this.clearTimer();
      this.clearAllNotices();
      this.ui.renderSegments([], 0, this.settings, []);
    } else {
      this.refreshOverlays();
      this.evaluate(false);
      this.scheduleNextTick();
    }
  }

  public setNavigationSuspended(suspended: boolean): void {
    if (this.destroyed || this.navigationSuspended === suspended) return;
    this.navigationSuspended = suspended;
    if (this.isSuspended()) {
      this.clearTimer();
      this.clearAllNotices();
      this.ui.renderSegments([], 0, this.settings, []);
    } else {
      this.refreshOverlays();
      this.evaluate(false);
      this.scheduleNextTick();
    }
  }

  private isSuspended(): boolean {
    return this.adSuspended || this.navigationSuspended;
  }

  public setSettings(settings: ExtensionSettings): void {
    if (this.destroyed) return;
    const prevShow = this.settings.showSkipNotice;
    const prevAdvance = this.settings.advanceSkipNotice;
    const prevMode = this.settings.noticeVisibilityMode;
    const prevDur = this.settings.skipNoticeDurationSec;
    const prevLang = this.settings.uiLanguage;
    this.settings = settings;
    this.refreshOverlays();

    if (!settings.enabled) {
      this.clearTimer();
      this.clearAllNotices();
      return;
    }

    if (prevShow && !settings.showSkipNotice) {
      for (const notice of Array.from(this.notices.values())) {
        if (notice.kind === "skipped" || notice.kind === "upcoming") {
          this.removeNoticeState(notice.id, false);
        }
      }
    } else if (prevAdvance && !settings.advanceSkipNotice) {
      for (const notice of Array.from(this.notices.values())) {
        if (notice.kind === "upcoming") {
          this.removeNoticeState(notice.id, false);
        }
      }
    }

    if (
      prevMode !== settings.noticeVisibilityMode ||
      prevDur !== settings.skipNoticeDurationSec ||
      prevLang !== settings.uiLanguage
    ) {
      for (const notice of this.notices.values()) {
        this.presentNotice(notice);
      }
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
    this.navigationSuspended = false;
    this.segments = [];
    this.mediaKey = "";
    this.durationHint = 0;
    this.scannedRanges = [];
    this.lastMonitorEmitAt = 0;
    this.state = createInitialSkipState();
    this.dismissedManualIds.clear();
    this.dismissedUpcomingIds.clear();
    this.upcomingDecisions.clear();
    this.recordedSkippedRanges = [];
    this.pendingUserSeek = false;
    this.waiting = false;
    this.clearAllNotices();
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
    this.onHideNotices = null;
    this.recordedSkippedRanges = [];
    this.dismissedManualIds.clear();
    this.dismissedUpcomingIds.clear();
    this.upcomingDecisions.clear();
    this.notices.clear();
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
    if (this.isSuspended()) {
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

  private isTimeInsideNoticeRange(time: number, notice: ManagedNoticeState): boolean {
    if (notice.segments.length === 0) return false;
    const minStart = Math.min(...notice.segments.map((s) => s.start));
    const maxEnd = Math.max(...notice.segments.map((s) => s.end));
    return time >= minStart && time < maxEnd;
  }

  private segmentsOverlapSameCategory(a: SponsorSegment, b: SponsorSegment): boolean {
    if (a.category !== b.category) return false;
    const inter = Math.min(a.end, b.end) - Math.max(a.start, b.start);
    if (inter <= 0) return false;
    if (inter >= 1.0) return true;
    const minLen = Math.max(0.5, Math.min(a.end - a.start, b.end - b.start));
    return inter / minLen >= 0.5;
  }

  private findMatchingCurrentSegment(target: SponsorSegment): SponsorSegment | null {
    const exact = this.segments.find((cur) => cur.id === target.id);
    if (exact) return exact;
    let best: SponsorSegment | null = null;
    let bestOverlap = 0;
    for (const cur of this.segments) {
      if (!this.segmentsOverlapSameCategory(cur, target)) continue;
      const overlap = Math.min(cur.end, target.end) - Math.max(cur.start, target.start);
      if (overlap > bestOverlap) {
        bestOverlap = overlap;
        best = cur;
      }
    }
    return best;
  }

  private findNoticeCovering(segments: SponsorSegment[]): ManagedNoticeState | undefined {
    const ids = new Set(segments.map((s) => s.id));
    for (const notice of this.notices.values()) {
      if (
        notice.segments.some(
          (existing) =>
            ids.has(existing.id) ||
            segments.some((target) => this.segmentsOverlapSameCategory(existing, target))
        )
      ) {
        return notice;
      }
    }
    return undefined;
  }

  private allocateNoticeId(segments: SponsorSegment[]): string {
    const existing = this.findNoticeCovering(segments);
    if (existing) return existing.id;
    const primaryId = segments[0]?.id ?? "notice";
    if (!this.notices.has(primaryId)) return primaryId;
    return `${primaryId}-${++this.noticeSeq}`;
  }

  private getPrimaryActionableNotice(): ManagedNoticeState | null {
    const list = Array.from(this.notices.values());
    if (list.length === 0) return null;
    return list[list.length - 1];
  }

  private syncKeybindTarget(): void {
    const target = this.getPrimaryActionableNotice();
    this.ui.setNoticeKeybindTarget(target?.id ?? null);
  }

  private presentNotice(notice: ManagedNoticeState): void {
    this.notices.set(notice.id, notice);
    const keybindTarget = this.getPrimaryActionableNotice();
    this.ui.showSkipNotice({
      id: notice.id,
      kind: notice.kind,
      segments: notice.segments,
      durationSec: this.settings.skipNoticeDurationSec,
      visibilityMode: this.settings.noticeVisibilityMode,
      showKeybindHint: keybindTarget?.id === notice.id,
      media: this.media,
      upcomingStart: notice.upcomingStart,
      playbackEnd: notice.playbackEnd,
      onAction: () => this.handleNoticePrimaryAction(notice.id),
      onClose: () => this.handleNoticeClosedFromUi(notice.id),
      onAutoClose: () => {
        this.notices.delete(notice.id);
        this.syncKeybindTarget();
      },
      onHideForever: () => {
        this.notices.delete(notice.id);
        this.syncKeybindTarget();
        this.settings = { ...this.settings, showSkipNotice: false };
        for (const other of Array.from(this.notices.values())) {
          if (other.kind === "skipped" || other.kind === "upcoming") {
            this.removeNoticeState(other.id, false);
          }
        }
        this.onHideNotices?.();
      },
    });
    this.syncKeybindTarget();
  }

  private removeNoticeState(id: string, immediate: boolean): void {
    if (!this.notices.has(id)) return;
    this.notices.delete(id);
    this.ui.dismissSkipNotice(id, immediate);
    this.syncKeybindTarget();
  }

  private handleNoticeClosedFromUi(id: string): void {
    const notice = this.notices.get(id);
    if (!notice) return;
    if (notice.kind === "pending" || notice.kind === "undone") {
      for (const seg of notice.segments) {
        this.dismissedManualIds.add(seg.id);
      }
    } else if (notice.kind === "upcoming") {
      for (const seg of notice.segments) {
        this.dismissedUpcomingIds.add(seg.id);
      }
    }
    this.notices.delete(id);
    this.syncKeybindTarget();
  }

  private dismissNoticeById(id: string): void {
    const notice = this.notices.get(id);
    if (!notice) return;
    if (notice.kind === "pending" || notice.kind === "undone") {
      for (const seg of notice.segments) {
        this.dismissedManualIds.add(seg.id);
      }
    } else if (notice.kind === "upcoming") {
      for (const seg of notice.segments) {
        this.dismissedUpcomingIds.add(seg.id);
      }
    }
    this.removeNoticeState(id, false);
  }

  private clearAllNotices(): void {
    this.notices.clear();
    this.ui.clearNotices();
    this.ui.setNoticeKeybindTarget(null);
  }

  private handleNoticePrimaryAction(id: string): void {
    if (this.destroyed || !this.media) return;
    const notice = this.notices.get(id);
    if (!notice) return;

    if (notice.kind === "upcoming") {
      const segIds = notice.segments.map((s) => s.id);
      this.upcomingDecisions.set(this.mediaKey, segIds, false);
      const maxEnd = Math.max(...notice.segments.map((s) => s.end));
      const updated: ManagedNoticeState = {
        ...notice,
        kind: "undone",
        upcomingStart: undefined,
        playbackEnd: maxEnd,
        createdBeforeStart: true,
      };
      this.presentNotice(updated);
      this.scheduleNextTick();
      return;
    }

    if (notice.kind === "pending" || notice.kind === "undone") {
      const fromTime = this.media.currentTime;
      const maxEnd = Math.max(...notice.segments.map((s) => s.end));
      const undoStartTime = Math.min(...notice.segments.map((s) => s.start));
      const target = clampSeekTarget(maxEnd, this.getDuration());
      const segIds = notice.segments.map((s) => s.id);
      this.upcomingDecisions.set(this.mediaKey, segIds, true);

      this.recordSkippedSpan(Math.max(fromTime, undoStartTime), target);
      const updated: ManagedNoticeState = {
        id: notice.id,
        kind: "skipped",
        segments: notice.segments,
        undoStartTime,
        targetTime: target,
      };
      this.performExtensionSeek(this.media, target);
      this.presentNotice(updated);
      this.scheduleNextTick();
      return;
    }

    // Undo a completed skip
    this.state = markSegmentsUndone(this.state, notice.segments, this.segments);
    for (const seg of notice.segments) {
      this.dismissedManualIds.delete(seg.id);
    }

    const firstEnd = Math.min(...notice.segments.map((s) => s.end));
    const maxEnd = Math.max(...notice.segments.map((s) => s.end));
    const safeInsideOffset = Math.min(
      0.05,
      Math.max(0.01, (firstEnd - notice.undoStartTime) / 4)
    );
    const undoTarget = Math.max(0, notice.undoStartTime + safeInsideOffset);

    const updated: ManagedNoticeState = {
      id: notice.id,
      kind: "undone",
      segments: notice.segments,
      undoStartTime: notice.undoStartTime,
      targetTime: notice.targetTime,
      playbackEnd: maxEnd,
      createdBeforeStart: false,
    };
    this.performExtensionSeek(this.media, undoTarget);
    this.presentNotice(updated);
    this.scheduleNextTick();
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

  private pruneDismissedIds(time: number, leadWindowMediaSec: number): void {
    if (this.dismissedManualIds.size === 0 && this.dismissedUpcomingIds.size === 0) return;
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
    for (const id of Array.from(this.dismissedUpcomingIds)) {
      const seg = byId.get(id);
      if (!seg || time >= seg.start || time < seg.start - leadWindowMediaSec - 0.5) {
        this.dismissedUpcomingIds.delete(id);
      }
    }
  }

  private pruneOutOfRangeNotices(time: number, leadWindowMediaSec: number): void {
    for (const notice of Array.from(this.notices.values())) {
      if (notice.kind === "upcoming") {
        const start = notice.upcomingStart ?? notice.undoStartTime;
        if (time < start - leadWindowMediaSec - 0.5 || time >= notice.targetTime) {
          this.removeNoticeState(notice.id, false);
        }
      } else if (notice.kind === "pending") {
        if (!this.isTimeInsideNoticeRange(time, notice)) {
          this.removeNoticeState(notice.id, false);
        }
      } else if (notice.kind === "undone") {
        const minStart = Math.min(...notice.segments.map((s) => s.start));
        const maxEnd = Math.max(...notice.segments.map((s) => s.end));
        const lowerBound = notice.createdBeforeStart
          ? Math.max(0, minStart - leadWindowMediaSec - 0.5)
          : minStart;
        if (time < lowerBound || time >= maxEnd) {
          this.removeNoticeState(notice.id, false);
        } else if (notice.createdBeforeStart && time >= minStart) {
          notice.createdBeforeStart = false;
        }
      }
    }
  }

  private evaluate(isUserSeek: boolean): void {
    if (this.destroyed || !this.media || this.isSuspended()) return;
    const media = this.media;
    if (!isUserSeek && media.seeking && this.extensionSeeks.has(media)) {
      return;
    }
    const time = media.currentTime;
    if (!Number.isFinite(time)) return;

    const rate = Number.isFinite(media.playbackRate) && media.playbackRate > 0.01 ? media.playbackRate : 1;
    const leadSec =
      this.settings.showSkipNotice && this.settings.advanceSkipNotice
        ? Math.max(1, this.settings.skipNoticeDurationBeforeSec)
        : 0;
    const leadWindowMediaSec = leadSec * rate;

    this.pruneDismissedIds(time, leadWindowMediaSec);
    this.pruneOutOfRangeNotices(time, leadWindowMediaSec);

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
        const skippedIds = skippedSegments.map((s) => s.id);

        // If user clicked "Don't Skip" on the upcoming preview, honor it for this visit.
        if (this.upcomingDecisions.consume(this.mediaKey, skippedIds)) {
          this.state = markSegmentsUndone(this.state, skippedSegments, this.segments);
          const maxEnd = Math.max(...skippedSegments.map((s) => s.end));
          const noticeId = this.allocateNoticeId(skippedSegments);
          this.presentNotice({
            id: noticeId,
            kind: "undone",
            segments: skippedSegments,
            undoStartTime,
            targetTime,
            playbackEnd: maxEnd,
            createdBeforeStart: false,
          });
          break;
        }

        this.recordSkippedSpan(time, targetTime);
        const existingNotice = this.findNoticeCovering(skippedSegments);
        this.performExtensionSeek(media, targetTime);

        if (this.settings.showSkipNotice) {
          const noticeId = existingNotice?.id ?? this.allocateNoticeId(skippedSegments);
          this.presentNotice({
            id: noticeId,
            kind: "skipped",
            segments: skippedSegments,
            undoStartTime,
            targetTime,
          });
        } else if (existingNotice) {
          this.removeNoticeState(existingNotice.id, true);
        }
        break;
      }

      case "manual_prompt": {
        const seg = result.directive.segment;
        if (this.dismissedManualIds.has(seg.id)) {
          const existing = this.findNoticeCovering([seg]);
          if (existing && (existing.kind === "pending" || existing.kind === "undone")) {
            this.removeNoticeState(existing.id, false);
          }
          break;
        }

        const existing = this.findNoticeCovering([seg]);
        if (existing) {
          if (!isUserSeek && existing.kind === "skipped") {
            break;
          }
          if (existing.kind === "undone") {
            break;
          }
          if (
            existing.kind === "pending" &&
            existing.segments.length === 1 &&
            existing.segments[0].id === seg.id
          ) {
            break;
          }
        }

        const noticeId = this.allocateNoticeId([seg]);
        this.presentNotice({
          id: noticeId,
          kind: "pending",
          segments: [seg],
          undoStartTime: seg.start,
          targetTime: clampSeekTarget(seg.end, duration),
          playbackEnd: seg.end,
        });
        break;
      }

      case "none": {
        for (const notice of Array.from(this.notices.values())) {
          if (notice.kind === "pending" || (notice.kind === "undone" && !notice.createdBeforeStart)) {
            const stillActionable = notice.segments.some((s) => {
              const action = getSegmentAction(s, this.settings);
              return action === "auto" || action === "manual";
            });
            if (!stillActionable || !this.isTimeInsideNoticeRange(time, notice)) {
              this.removeNoticeState(notice.id, false);
            }
          }
        }
        break;
      }
    }

    // Check for upcoming advance skip preview (fires before auto-skip segments)
    if (leadSec > 0) {
      const upcoming = findUpcomingAutoSkipCandidate({
        time: media.currentTime,
        duration,
        playbackRate: rate,
        paused: media.paused,
        waiting: this.waiting || media.seeking,
        leadSec,
        segments: this.segments,
        settings: this.settings,
        state: this.state,
        isCancelled: (segs) =>
          this.upcomingDecisions.isCancelled(
            this.mediaKey,
            segs.map((s) => s.id)
          ),
      });

      if (upcoming) {
        const anyDismissed = upcoming.segments.some((s) => this.dismissedUpcomingIds.has(s.id));
        const existing = this.findNoticeCovering(upcoming.segments);
        if (!anyDismissed && !existing) {
          const noticeId = this.allocateNoticeId(upcoming.segments);
          this.presentNotice({
            id: noticeId,
            kind: "upcoming",
            segments: upcoming.segments,
            undoStartTime: upcoming.startTime,
            targetTime: upcoming.targetTime,
            upcomingStart: upcoming.startTime,
          });
        }
      }
    }
  }

  private scheduleNextTick(): void {
    this.clearTimer();
    if (
      this.destroyed ||
      !this.media ||
      this.isSuspended() ||
      !this.settings.enabled ||
      this.segments.length === 0 ||
      this.media.paused ||
      this.waiting
    ) {
      return;
    }

    const advanceLeadSec =
      this.settings.showSkipNotice && this.settings.advanceSkipNotice
        ? Math.max(0, this.settings.skipNoticeDurationBeforeSec)
        : 0;

    const delayMs = computeNextBoundaryDelayMs(
      this.media.currentTime,
      this.media.playbackRate,
      this.media.paused,
      this.waiting,
      this.segments,
      advanceLeadSec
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
