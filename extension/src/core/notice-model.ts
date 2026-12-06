import type { NoticeVisibilityMode } from "../shared/types";

export type NoticeKind = "upcoming" | "pending" | "skipped" | "undone";

export interface NoticePresentation {
  /** Whether the detail drawer starts collapsed until hovered/focused. */
  collapsed: boolean;
  /** Whether the card starts semi-transparent (opacity: 0.5) until hovered/focused. */
  faded: boolean;
}

type AppearanceScope = "never" | "handled" | "all";

interface NoticeAppearanceSpec {
  collapse: AppearanceScope;
  fade: AppearanceScope;
}

const APPEARANCE_SPECS: Record<NoticeVisibilityMode, Readonly<NoticeAppearanceSpec>> = {
  full: { collapse: "never", fade: "never" },
  "mini-auto": { collapse: "handled", fade: "never" },
  "mini-all": { collapse: "all", fade: "never" },
  "faded-auto": { collapse: "all", fade: "handled" },
  "faded-all": { collapse: "all", fade: "all" },
};

/**
 * Resolves default collapse/fade presentation for a notice kind:
 * only post-skip (`skipped`) cards count as "handled"; `upcoming`, `pending`,
 * and `undone` cards remain full opacity in `faded-auto` mode so the user
 * immediately notices actionable prompts before or during a segment.
 */
export function getNoticePresentation(
  mode: NoticeVisibilityMode,
  kind: NoticeKind
): NoticePresentation {
  const spec = APPEARANCE_SPECS[mode] ?? APPEARANCE_SPECS["faded-auto"];
  const isHandled = kind === "skipped";
  const applies = (scope: AppearanceScope): boolean =>
    scope === "all" || (scope === "handled" && isHandled);
  return {
    collapsed: applies(spec.collapse),
    faded: applies(spec.fade),
  };
}

/**
 * Display countdown timer independent of UI tick frequency.
 */
export class NoticeClock {
  private remainingMs: number;
  private sampledAt: number;
  private paused = false;

  constructor(
    milliseconds: number,
    private readonly now: () => number = () =>
      typeof performance !== "undefined" ? performance.now() : Date.now()
  ) {
    this.remainingMs = Math.max(0, milliseconds);
    this.sampledAt = this.now();
  }

  public reset(milliseconds: number): void {
    this.remainingMs = Math.max(0, milliseconds);
    this.sampledAt = this.now();
  }

  public read(limitMs = Infinity): number {
    const now = this.now();
    if (!this.paused) {
      const delta = Math.max(0, now - this.sampledAt);
      this.remainingMs = Math.max(0, Math.min(limitMs, this.remainingMs - delta));
    }
    this.sampledAt = now;
    return this.remainingMs;
  }

  public setPaused(paused: boolean): void {
    this.read();
    this.paused = paused;
  }

  public isPaused(): boolean {
    return this.paused;
  }
}

/**
 * Authoritative media-clock countdown in whole seconds (never extrapolates across pauses/seeks).
 */
export function secondsUntilTime(
  currentTime: number,
  playbackRate: number,
  targetTime: number
): number {
  const safeNow = Number.isFinite(currentTime) ? currentTime : 0;
  const safeTarget = Number.isFinite(targetTime) ? targetTime : 0;
  const rate = Number.isFinite(playbackRate) && playbackRate > 0.01 ? playbackRate : 1;
  return Math.max(0, Math.ceil(Math.max(0, safeTarget - safeNow) / rate));
}

/** Motion durations (ms) shared by CSS variables and JS unmount/settle timers. */
export const STACK_MOTION = {
  move: 320,
  exit: 160,
  settle: 480,
} as const;

export interface StackCardMeasurement {
  header: number;
  detailGap: number;
}

/**
 * Bottom-to-top offsets for stacked cards; an upper card's downward detail drawer
 * occupies the gap directly below it without shifting lower cards.
 */
export function stackOffsets(
  cards: readonly StackCardMeasurement[],
  bottomReserve: number,
  gap: number
): number[] {
  let offset = Math.max(0, bottomReserve);
  return cards.map((card, index) => {
    if (index > 0) {
      offset += cards[index - 1].header + gap + card.detailGap;
    }
    return offset;
  });
}

/**
 * Trim the stack's hit-testing/clipping viewport to occupied card bounds while
 * keeping bottom reserve math intact so the video outside cards stays uncovered.
 */
export function occupiedViewport(
  available: number,
  bounds: readonly { top: number; bottom: number }[],
  below = 0
): { top: number; bottom: number } {
  if (bounds.length === 0) return { top: 0, bottom: 0 };
  const topFromBottom = Math.max(0, ...bounds.map((b) => available - b.top));
  const bottomFromBottom = Math.min(available, ...bounds.map((b) => available - b.bottom));
  return {
    top: Math.max(0, available - Math.ceil(topFromBottom)),
    bottom: Math.floor(Math.max(-below, bottomFromBottom)),
  };
}

/**
 * One-shot per-media cancellation registry for upcoming auto-skip notices.
 */
export class UpcomingSkipDecision {
  private scope = "";
  private readonly cancelled = new Set<string>();

  private useScope(scope: string): void {
    if (scope !== this.scope) {
      this.scope = scope;
      this.cancelled.clear();
    }
  }

  public set(scope: string, ids: readonly string[], shouldSkip: boolean): void {
    this.useScope(scope);
    for (const id of ids) {
      if (shouldSkip) {
        this.cancelled.delete(id);
      } else {
        this.cancelled.add(id);
      }
    }
  }

  public isCancelled(scope: string, ids: readonly string[]): boolean {
    this.useScope(scope);
    return ids.some((id) => this.cancelled.has(id));
  }

  public consume(scope: string, ids: readonly string[]): boolean {
    this.useScope(scope);
    const wasCancelled = ids.some((id) => this.cancelled.has(id));
    for (const id of ids) {
      this.cancelled.delete(id);
    }
    return wasCancelled;
  }

  public clear(): void {
    this.scope = "";
    this.cancelled.clear();
  }
}
