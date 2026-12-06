export type UrlNavTrigger = "replaceState" | "poll" | "pushState";

export interface UrlChangeBurst<TSnapshot> {
  method: UrlNavTrigger;
  snapshot: TSnapshot;
  eventCount: number;
}

export interface UrlChangeDebouncerOptions<TSnapshot> {
  delayMs: number;
  captureSnapshot: () => TSnapshot;
  onSettled: (burst: UrlChangeBurst<TSnapshot>) => void;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}

const TRIGGER_PRIORITY: Record<UrlNavTrigger, number> = {
  poll: 0,
  replaceState: 1,
  pushState: 2,
};

export function mergeUrlNavTrigger(
  current: UrlNavTrigger,
  incoming: UrlNavTrigger
): UrlNavTrigger {
  return TRIGGER_PRIORITY[incoming] >= TRIGGER_PRIORITY[current] ? incoming : current;
}

/**
 * Coalesces rapid SPA URL transitions (e.g. `pushState` followed by `replaceState` query cleanup,
 * or redirect chains) into a single settled navigation callback while preserving the pre-burst
 * media snapshot taken before the first URL change.
 */
export class UrlChangeDebouncer<TSnapshot> {
  private readonly delayMs: number;
  private readonly captureSnapshot: () => TSnapshot;
  private readonly onSettled: (burst: UrlChangeBurst<TSnapshot>) => void;
  private readonly setTimer: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  private readonly clearTimer: (id: ReturnType<typeof setTimeout>) => void;

  private timerId: ReturnType<typeof setTimeout> | null = null;
  private pendingBurst: UrlChangeBurst<TSnapshot> | null = null;

  constructor(options: UrlChangeDebouncerOptions<TSnapshot>) {
    this.delayMs = Math.max(0, options.delayMs);
    this.captureSnapshot = options.captureSnapshot;
    this.onSettled = options.onSettled;
    this.setTimer = options.setTimer ?? ((fn, ms) => globalThis.setTimeout(fn, ms));
    this.clearTimer = options.clearTimer ?? ((id) => globalThis.clearTimeout(id));
  }

  public schedule(trigger: UrlNavTrigger): void {
    if (!this.pendingBurst) {
      this.pendingBurst = {
        method: trigger,
        snapshot: this.captureSnapshot(),
        eventCount: 1,
      };
    } else {
      this.pendingBurst.method = mergeUrlNavTrigger(this.pendingBurst.method, trigger);
      this.pendingBurst.eventCount += 1;
    }

    if (this.timerId !== null) {
      this.clearTimer(this.timerId);
    }

    this.timerId = this.setTimer(() => {
      const burst = this.pendingBurst;
      this.timerId = null;
      this.pendingBurst = null;
      if (burst) {
        this.onSettled(burst);
      }
    }, this.delayMs);
  }

  public hasPending(): boolean {
    return this.timerId !== null;
  }

  public cancel(): void {
    if (this.timerId !== null) {
      this.clearTimer(this.timerId);
      this.timerId = null;
    }
    this.pendingBurst = null;
  }
}
