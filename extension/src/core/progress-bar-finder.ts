/**
 * Generic Heuristic Progress-Bar & Media Player Discovery Engine
 *
 * Locates the primary HTML5 `<video>` or `<audio>` element and scores candidate
 * progress-bar elements inside its player container across ANY website — including
 * open ShadowDOM trees, custom ARIA sliders, `<input type="range">`, `<progress>`,
 * auto-hiding control bars (`visibility: hidden` / `opacity: 0`), and custom
 * div-based scrubbers with nested CSS `scaleX(...)` or width-% fills — without
 * any hardcoded site-specific selectors!
 *
 * Multi-signal scoring combines:
 *   1. ARIA slider semantics (`role="slider"`, `aria-valuemax` ~ duration, `aria-valuenow` ~ currentTime)
 *   2. Native HTML range/progress semantics (`<input type="range">`, `<progress>`)
 *   3. Layout geometry (horizontal bar >= 35% of media width, height <= 44px, bottom 28% band)
 *   4. Interactivity & track-structure signals (pointer cursor, semantic hints, fill-child presence)
 *   5. Two-tick temporal fill-width / `scaleX()` correlation across descendants
 *
 * Also discovers distinct secondary ambient/mini progress bars (e.g. thin 2-4px
 * bottom-edge tracks shown when main controls auto-hide) so segment markers remain
 * visible throughout playback. If no native bar meets the minimum confidence
 * threshold, reports `isFallback: true` so `PlayerUI` mounts a flush bottom-edge
 * timeline bar directly inside the `<video>` bounds.
 */

export type ProgressDiscoveryStrategy =
  | "aria-slider"
  | "semantic-input"
  | "temporal-correlation"
  | "geometry-heuristic"
  | "fallback-dock";

export interface RectLike {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

export interface DiscoveredProgressBar {
  /** Element to host the color-coded segment overlay (null when fallback dock should be used). */
  barElement: HTMLElement | null;
  /** Wider interactive wrapper for mousemove hover tooltips (may equal barElement). */
  interactiveContainer: HTMLElement | null;
  /** Resolved outer player container wrapping the media + controls. */
  playerContainer: HTMLElement;
  /** Confidence score (0..100). */
  score: number;
  strategy: ProgressDiscoveryStrategy;
  isFallback: boolean;
  /** Optional distinct secondary progress bars (e.g. auto-hide ambient bottom bar). */
  secondaryBars?: HTMLElement[];
}

export interface ProgressBarFinderOptions {
  /** Minimum heuristic score required to trust a native progress bar (default 35). */
  minScore?: number;
  /** Optional temporal correlation bonus map keyed by candidate element. */
  correlationBonuses?: WeakMap<HTMLElement, number>;
}

const PROGRESS_HINT_REGEX =
  /(progress|scrubber|seek|timeline|slider|timebar|playbar|track|rail|duration)/i;
const NEGATIVE_HINT_REGEX =
  /(volume|mute|sound|audio-level|brightness|speed|rate|caption|subtitle|tooltip|popup|preview|thumbnail|hotspot|marker|thumb|cursor|indicator|padding|load-progress|play-progress|hover-progress|buffer)/i;
const AMBIENT_BAR_HINT_REGEX = /(mini|ambient|slim|thin|idle|bottom)/i;

/**
 * Recursively collect elements matching `selector` across the document and all open ShadowRoots.
 */
export function querySelectorAllDeep<T extends Element = HTMLElement>(
  root: Document | ShadowRoot | Element,
  selector: string,
  maxDepth = 5
): T[] {
  const results: T[] = [];
  const visited = new Set<Node>();

  const walk = (node: Document | ShadowRoot | Element, depth: number): void => {
    if (depth > maxDepth || visited.has(node)) return;
    visited.add(node);

    try {
      const matched = node.querySelectorAll<T>(selector);
      for (const el of matched) {
        results.push(el);
      }
    } catch {
      // Ignore invalid selector or detached root
    }

    if (depth >= maxDepth) return;
    const allElements = node.querySelectorAll("*");
    for (const el of allElements) {
      if (el.shadowRoot) {
        walk(el.shadowRoot, depth + 1);
      }
    }
  };

  walk(root, 0);
  return results;
}

function getSafeRect(el: Element): RectLike {
  const r = el.getBoundingClientRect();
  return {
    left: r.left,
    top: r.top,
    right: r.right,
    bottom: r.bottom,
    width: r.width,
    height: r.height,
  };
}

function isOwnOverlayElement(el: Element): boolean {
  if (el instanceof HTMLElement || el instanceof SVGElement) {
    for (const cls of el.classList) {
      if (cls.startsWith("ssn-")) return true;
    }
  }
  return Boolean(el.closest("[data-ssn-owned='true']"));
}

/**
 * Find the active primary `<video>` or `<audio>` element on the page (including open ShadowDOM).
 * Prefers playing, visible, largest-area `<video>` elements, falling back to `<audio>`.
 */
export function findPrimaryMediaElement(
  root: Document | ShadowRoot | Element = document
): HTMLMediaElement | null {
  const videos = querySelectorAllDeep<HTMLVideoElement>(root, "video");
  let bestVideo: HTMLVideoElement | null = null;
  let bestVideoScore = -1;
  const vw = typeof window !== "undefined" ? window.innerWidth || 0 : 0;
  const vh = typeof window !== "undefined" ? window.innerHeight || 0 : 0;

  for (const v of videos) {
    if (!v.isConnected) continue;
    try {
      const cs = window.getComputedStyle(v);
      if (cs.display === "none" || cs.visibility === "hidden") continue;
    } catch {
      // Ignore computed style issues
    }
    const rect = getSafeRect(v);
    const area = Math.max(0, rect.width) * Math.max(0, rect.height);
    if (area < 160 * 90 && v.readyState === 0 && !v.currentSrc && !v.src) {
      continue;
    }

    let score = Math.min(area / 1000, 1500);
    if (!v.paused && !v.ended) score += 2000;
    if (Number.isFinite(v.duration) && v.duration >= 15) score += 600;
    if (v.readyState >= 2) score += 300;
    if (v.currentSrc || v.src) score += 150;
    if (rect.width >= 320 && rect.height >= 180) score += 400;

    // Heavily penalize off-screen videos (e.g. adjacent Shorts slides or hidden background players)
    if (
      vw > 0 &&
      vh > 0 &&
      rect.width > 0 &&
      rect.height > 0 &&
      (rect.bottom <= 0 || rect.top >= vh || rect.right <= 0 || rect.left >= vw)
    ) {
      score -= 1800;
    }

    if (score > bestVideoScore) {
      bestVideoScore = score;
      bestVideo = v;
    }
  }

  if (bestVideo) return bestVideo;

  const audios = querySelectorAllDeep<HTMLAudioElement>(root, "audio");
  let bestAudio: HTMLAudioElement | null = null;
  let bestAudioScore = -1;
  for (const a of audios) {
    if (!a.isConnected) continue;
    let score = 0;
    if (!a.paused && !a.ended) score += 1000;
    if (Number.isFinite(a.duration) && a.duration >= 10) score += 400;
    if (a.currentSrc || a.src) score += 200;
    if (a.readyState >= 1) score += 100;
    if (score > bestAudioScore) {
      bestAudioScore = score;
      bestAudio = a;
    }
  }
  return bestAudio;
}

function hasPlayerControlsOrTimeline(el: HTMLElement, media: HTMLMediaElement, mediaW: number): boolean {
  if (el.querySelector('[role="slider"], input[type="range"], progress')) {
    return true;
  }
  const descendants = el.querySelectorAll<HTMLElement>("*");
  let interactiveControls = 0;
  for (const child of descendants) {
    if (child === media || isOwnOverlayElement(child)) continue;
    const hint = getElementHintText(child);
    if (PROGRESS_HINT_REGEX.test(hint) && !NEGATIVE_HINT_REGEX.test(hint)) {
      const r = getSafeRect(child);
      if (r.width >= mediaW * 0.35 && r.height > 0 && r.height <= 44) {
        return true;
      }
    }
    const tag = child.tagName.toUpperCase();
    if (tag === "BUTTON" || child.getAttribute("role") === "button") {
      interactiveControls++;
    }
  }
  return interactiveControls >= 2;
}

/**
 * Walk upward from the media element to locate its tightest enclosing player container
 * (stopping as soon as an ancestor wraps the media element plus its controls/progress bar,
 * never climbing past the player root into outer page layout wrappers).
 */
export function resolvePlayerContainer(media: HTMLMediaElement): HTMLElement {
  const mediaRect = getSafeRect(media);
  const mediaW = Math.max(mediaRect.width, 320);
  const mediaH = Math.max(mediaRect.height, 120);
  const viewportW = typeof window !== "undefined" ? Math.max(window.innerWidth || 0, 1280) : 1920;
  const viewportH = typeof window !== "undefined" ? Math.max(window.innerHeight || 0, 720) : 1080;

  let tightestWrapper: HTMLElement | null = null;
  let bestWithSiblings: HTMLElement | null = null;
  let cur: HTMLElement | null = media.parentElement;
  let steps = 0;

  while (cur && cur !== document.body && cur !== document.documentElement && steps < 8) {
    const r = getSafeRect(cur);
    const fitsWidth = r.width > 0 && r.width <= mediaW * 1.45 + 80;
    const fitsHeight = r.height > 0 && r.height <= mediaH * 1.65 + 160;
    // Allow horizontal pillarboxing (e.g. portrait/4:3 video inside theater-mode or ultrawide fullscreen player)
    const isPillarboxedPlayer =
      r.height > 0 &&
      r.height <= mediaH * 1.45 + 120 &&
      r.width >= mediaW &&
      r.width <= Math.max(viewportW + 40, mediaW * 6);
    // Allow vertical letterboxing (e.g. ultrawide video inside fixed-aspect/fullscreen player)
    const isLetterboxedPlayer =
      r.width > 0 &&
      r.width <= mediaW * 1.45 + 80 &&
      r.height >= mediaH &&
      r.height <= Math.max(viewportH + 40, mediaH * 2.5);
    const containsMedia =
      mediaRect.width === 0 ||
      (r.left <= mediaRect.left + 8 &&
        r.right >= mediaRect.right - 8 &&
        r.top <= mediaRect.top + 8 &&
        r.bottom >= mediaRect.bottom - 8);

    if (containsMedia && (fitsWidth && fitsHeight)) {
      if (!tightestWrapper) {
        tightestWrapper = cur;
      }
      // Stop immediately once we reach the tightest ancestor wrapping the media + controls/timeline
      if (hasPlayerControlsOrTimeline(cur, media, mediaW)) {
        return cur;
      }
      // Track the tightest wrapper that holds non-media siblings (e.g. obfuscated custom controls)
      if (!bestWithSiblings && cur.children.length > 1) {
        bestWithSiblings = cur;
      }
    } else if (containsMedia && (isPillarboxedPlayer || isLetterboxedPlayer)) {
      // Only climb into pillarboxed/letterboxed theater or fullscreen roots if they actually own
      // player controls or a timeline (never climb into outer page layout containers).
      if (hasPlayerControlsOrTimeline(cur, media, Math.max(mediaW, r.width * 0.6))) {
        return cur;
      }
    } else if (
      r.height > Math.max(mediaH * 2.0 + 220, viewportH + 120) ||
      (r.width > Math.max(mediaW * 1.6 + 160, viewportW + 80) && r.height > mediaH * 1.65 + 160)
    ) {
      break;
    }

    // Handle ShadowDOM host jump if media sits inside an open ShadowRoot
    if (!cur.parentElement && cur.getRootNode() instanceof ShadowRoot) {
      const host = (cur.getRootNode() as ShadowRoot).host;
      cur = host instanceof HTMLElement ? host : null;
    } else {
      cur = cur.parentElement;
    }
    steps++;
  }

  return bestWithSiblings ?? tightestWrapper ?? media.parentElement ?? document.body;
}

function getElementHintText(el: HTMLElement): string {
  const cls = typeof el.className === "string" ? el.className : "";
  return [
    el.id,
    cls,
    el.getAttribute("aria-label") ?? "",
    el.getAttribute("title") ?? "",
    el.getAttribute("data-testid") ?? "",
    el.getAttribute("name") ?? "",
  ].join(" ");
}

function isHorizontalSliderOrientation(el: HTMLElement): boolean {
  const orient = el.getAttribute("aria-orientation");
  return !orient || orient.toLowerCase() !== "vertical";
}

function numberNear(actual: number, target: number, toleranceRatio = 0.15, absTol = 2.5): boolean {
  if (!Number.isFinite(actual) || !Number.isFinite(target)) return false;
  return Math.abs(actual - target) <= Math.max(absTol, Math.abs(target) * toleranceRatio);
}

function parseScaleX(transformStr: string): number | null {
  if (!transformStr || transformStr === "none") return null;
  const scaleMatch = /scaleX\(\s*([0-9.eE+-]+)\s*\)/i.exec(transformStr);
  if (scaleMatch) {
    const sx = Number.parseFloat(scaleMatch[1]);
    if (Number.isFinite(sx) && sx >= 0 && sx <= 1.05) return sx;
  }
  // Computed style resolves `scaleX(a)` to `matrix(a, 0, 0, d, tx, ty)`
  const matMatch = /^matrix\(\s*([0-9.eE+-]+)\s*,/i.exec(transformStr.trim());
  if (matMatch) {
    const a = Number.parseFloat(matMatch[1]);
    if (Number.isFinite(a) && a >= 0 && a <= 1.05) return a;
  }
  return null;
}

function hasDirectFillChild(barEl: HTMLElement, barWidth: number): boolean {
  if (barWidth <= 0) return false;
  for (const child of Array.from(barEl.children)) {
    if (!(child instanceof HTMLElement) || isOwnOverlayElement(child)) continue;
    const cr = getSafeRect(child);
    if (cr.height <= 0 || cr.height > 28) continue;
    const inlineSx = parseScaleX(child.style.transform || "");
    if (inlineSx !== null) return true;
    const widthRatio = cr.width / barWidth;
    if (widthRatio > 0 && widthRatio < 0.995) return true;
  }
  return false;
}

function hasVisibleTextContent(el: HTMLElement): boolean {
  for (const node of Array.from(el.childNodes)) {
    if (node.nodeType === Node.TEXT_NODE && (node.textContent ?? "").trim().length > 0) {
      return true;
    }
  }
  return false;
}

function containsInteractiveFormOrButtons(el: HTMLElement): boolean {
  const tag = el.tagName.toUpperCase();
  if (tag === "BUTTON" || tag === "TEXTAREA" || tag === "SELECT" || tag === "A") {
    return true;
  }
  if (tag === "INPUT" && (el as HTMLInputElement).type.toLowerCase() !== "range") {
    return true;
  }
  return Boolean(
    el.querySelector('button, textarea, select, input:not([type="range"]), [contenteditable="true"]')
  );
}

export interface ScoredCandidate {
  element: HTMLElement;
  score: number;
  rawScore: number;
  strategy: ProgressDiscoveryStrategy;
  rect: RectLike;
  isAmbientBar: boolean;
  isInteractive: boolean;
  hasProgressEvidence: boolean;
}

/**
 * Score a single candidate DOM element inside `container` as the media player's progress bar.
 */
export function scoreProgressBarCandidate(
  el: HTMLElement,
  media: HTMLMediaElement,
  containerRect: RectLike,
  mediaRect: RectLike,
  correlationBonus = 0
): ScoredCandidate | null {
  if (!el.isConnected || el === media || isOwnOverlayElement(el)) return null;
  if (hasVisibleTextContent(el) || containsInteractiveFormOrButtons(el)) return null;

  const rect = getSafeRect(el);
  if (rect.width <= 0 || rect.height <= 0) return null;

  const refWidth = Math.max(mediaRect.width, containerRect.width, 200);
  const refHeight = Math.max(mediaRect.height, containerRect.height, 80);
  const refTop = mediaRect.height > 0 ? mediaRect.top : containerRect.top;
  const refBottom = Math.max(mediaRect.bottom, containerRect.bottom);

  // Must be predominantly horizontal and thin enough to be a timeline track or scrubber wrapper
  if (rect.width < refWidth * 0.35) return null;
  if (rect.height > 44 || rect.width < rect.height * 4) return null;

  const hintText = getElementHintText(el);
  const hasProgressHint = PROGRESS_HINT_REGEX.test(hintText);
  const hasNegativeHint = NEGATIVE_HINT_REGEX.test(hintText);
  if (hasNegativeHint && !hasProgressHint) {
    return null;
  }

  // Reject elements that are themselves dynamically scaleX()-transformed fill bars (e.g. play/load progress fills)
  const ownInlineScaleX = parseScaleX(el.style.transform || "");
  if (ownInlineScaleX !== null && ownInlineScaleX < 0.999) {
    return null;
  }

  // Reject display:none elements, but DO NOT reject visibility:hidden or opacity:0
  // because auto-hiding custom video players commonly hide their main control bar
  // via visibility/opacity when the cursor is idle!
  let cursorIsPointer = false;
  let overflowIsHidden = false;
  let isCurrentlyVisible = true;
  try {
    const cs = window.getComputedStyle(el);
    if (cs.display === "none") {
      return null;
    }
    const compScaleX = parseScaleX(cs.transform || "");
    if (compScaleX !== null && compScaleX < 0.999) {
      return null;
    }
    if (cs.visibility === "hidden" || cs.opacity === "0") {
      isCurrentlyVisible = false;
    }
    cursorIsPointer = cs.cursor === "pointer";
    overflowIsHidden = cs.overflow === "hidden" || cs.overflowX === "hidden";
  } catch {
    // Ignore computed style issues in detached / test DOMs
  }

  let score = 0;
  let strategy: ProgressDiscoveryStrategy = "geometry-heuristic";
  let hasSemanticProgress = false;

  const duration = Number.isFinite(media.duration) && media.duration > 0 ? media.duration : 0;
  const currentTime = Number.isFinite(media.currentTime) && media.currentTime >= 0 ? media.currentTime : 0;
  const progressRatio = duration > 0 ? Math.max(0, Math.min(1, currentTime / duration)) : 0;

  // Signal 1: ARIA slider semantics
  const role = (el.getAttribute("role") ?? "").toLowerCase();
  if (role === "slider" || role === "progressbar") {
    if (!isHorizontalSliderOrientation(el)) return null;
    score += 36;
    strategy = "aria-slider";
    hasSemanticProgress = true;

    const maxAttr = Number.parseFloat(el.getAttribute("aria-valuemax") ?? "");
    const nowAttr = Number.parseFloat(el.getAttribute("aria-valuenow") ?? "");
    if (duration > 0 && Number.isFinite(maxAttr)) {
      if (numberNear(maxAttr, duration, 0.08, 2.0)) {
        score += 24;
        if (Number.isFinite(nowAttr) && numberNear(nowAttr, currentTime, 0.1, 3.0)) {
          score += 14;
        }
      } else if (numberNear(maxAttr, 100, 0.01, 0.5) && Number.isFinite(nowAttr)) {
        score += 10;
        if (numberNear(nowAttr / 100, progressRatio, 0.12, 0.06)) {
          score += 12;
        }
      }
    }
  }

  // Signal 2: Semantic HTML `<input type="range">` or `<progress>`
  const tag = el.tagName.toUpperCase();
  if (tag === "INPUT" && (el as HTMLInputElement).type.toLowerCase() === "range") {
    score += 38;
    strategy = "semantic-input";
    hasSemanticProgress = true;
    const inp = el as HTMLInputElement;
    const maxVal = Number.parseFloat(inp.max || "100");
    const curVal = Number.parseFloat(inp.value || "0");
    if (duration > 0 && numberNear(maxVal, duration, 0.08, 2.0)) {
      score += 22;
      if (numberNear(curVal, currentTime, 0.1, 3.0)) score += 12;
    } else if (maxVal > 0 && duration > 0 && numberNear(curVal / maxVal, progressRatio, 0.12, 0.06)) {
      score += 14;
    }
  } else if (tag === "PROGRESS") {
    score += 34;
    strategy = "semantic-input";
    hasSemanticProgress = true;
    const prog = el as HTMLProgressElement;
    const maxVal = prog.max > 0 ? prog.max : 1;
    if (duration > 0 && numberNear(maxVal, duration, 0.08, 2.0)) {
      score += 20;
    }
    if (duration > 0 && numberNear(prog.value / maxVal, progressRatio, 0.12, 0.06)) {
      score += 12;
    }
  }

  // Signal 3: Layout & Geometry signals
  const widthRatio = rect.width / refWidth;
  if (widthRatio >= 0.42 && widthRatio <= 1.05) {
    score += 16;
    if (widthRatio >= 0.65) score += 6;
  }

  if (rect.height >= 2 && rect.height <= 28) {
    score += 14;
    if (rect.height <= 14) score += 4;
  } else if (rect.height <= 44) {
    score += 6;
  }

  // Bottom 28% band of the player container (or directly below media element)
  const centerY = (rect.top + rect.bottom) * 0.5;
  const relY = refHeight > 0 ? (centerY - refTop) / refHeight : 1;
  const inBottomBand =
    relY >= 0.72 || (media.tagName.toUpperCase() === "AUDIO" && rect.bottom >= refBottom - 60);
  if (inBottomBand) {
    score += 14;
  } else if (relY < 0.5) {
    // Top half of video is almost never the playback progress bar
    score -= 22;
  }

  // Signal 4: Interactivity, semantic hints & track-container structure
  if (hasProgressHint) {
    score += 12;
  }
  if (hasNegativeHint) {
    // Element matched both progress and a sub-part keyword (e.g. `progress-marker` or `progress-thumb`)
    score -= 18;
  }
  if (cursorIsPointer) {
    score += 6;
  }

  const directFill = hasDirectFillChild(el, rect.width);
  if (directFill) {
    score += 10;
    if (overflowIsHidden) score += 4;
  }

  // Detect thin non-interactive ambient/mini bars at the very bottom edge
  const parentHint = el.parentElement ? getElementHintText(el.parentElement) : "";
  const grandParentHint = el.parentElement?.parentElement
    ? getElementHintText(el.parentElement.parentElement)
    : "";
  const isAmbientBar =
    (!cursorIsPointer && !hasSemanticProgress && rect.height <= 4 && relY >= 0.96) ||
    AMBIENT_BAR_HINT_REGEX.test(hintText) ||
    AMBIENT_BAR_HINT_REGEX.test(parentHint) ||
    AMBIENT_BAR_HINT_REGEX.test(grandParentHint);

  if (isAmbientBar) {
    // Keep passive ambient bottom strips clearly behind interactive scrubbers
    score -= 14;
  } else if (isCurrentlyVisible) {
    score += 2;
  }

  // Signal 5: Temporal child fill-width correlation bonus
  if (correlationBonus > 0) {
    score += correlationBonus;
    if (strategy === "geometry-heuristic" && correlationBonus >= 18) {
      strategy = "temporal-correlation";
    }
  }

  // Mild preference for tighter inner track bars over wide outer wrapper divs when scores tie
  if (rect.height <= 12) {
    score += 2;
  }

  const hasProgressEvidence =
    hasSemanticProgress ||
    hasProgressHint ||
    directFill ||
    correlationBonus >= 18;

  // Purely decorative horizontal divs with zero progress evidence should not hijack overlays
  if (!hasProgressEvidence) {
    score -= 24;
  }

  const rawScore = Math.max(0, Math.round(score));
  return {
    element: el,
    score: Math.min(100, rawScore),
    rawScore,
    strategy,
    rect,
    isAmbientBar,
    isInteractive: hasSemanticProgress || cursorIsPointer,
    hasProgressEvidence,
  };
}

/**
 * Tracks candidate progress-bar fill widths / CSS `scaleX()` across playback ticks
 * (including nested track descendants up to depth 3) and awards a high-confidence
 * correlation bonus when fill ratio tracks `currentTime / duration`.
 */
export class TimelineCorrelationTracker {
  private samples = new WeakMap<
    HTMLElement,
    Array<{ mediaRatio: number; fillRatio: number }>
  >();

  public sampleContainer(container: HTMLElement, media: HTMLMediaElement): WeakMap<HTMLElement, number> {
    const bonuses = new WeakMap<HTMLElement, number>();
    const duration = media.duration;
    if (!Number.isFinite(duration) || duration <= 2) return bonuses;
    const mediaRatio = Math.max(0, Math.min(1, media.currentTime / duration));
    const mediaRect = getSafeRect(media);
    const refWidth = Math.max(mediaRect.width, getSafeRect(container).width, 200);

    const candidates = querySelectorAllDeep<HTMLElement>(container, "*");
    for (const el of candidates) {
      if (el === media || isOwnOverlayElement(el)) continue;
      const r = getSafeRect(el);
      if (r.width < refWidth * 0.42 || r.height <= 0 || r.height > 28) continue;

      const fillRatio = this.measureBestDescendantFillRatio(el, r.width, mediaRatio, 3);
      if (fillRatio === null) continue;

      const history = this.samples.get(el) ?? [];
      const prev = history[history.length - 1];
      if (!prev || Math.abs(prev.mediaRatio - mediaRatio) >= 0.005) {
        history.push({ mediaRatio, fillRatio });
        if (history.length > 6) history.shift();
        this.samples.set(el, history);
      }

      const bonus = this.computeCorrelationBonus(history);
      if (bonus > 0) {
        bonuses.set(el, bonus);
      }
    }

    return bonuses;
  }

  private measureBestDescendantFillRatio(
    barEl: HTMLElement,
    barWidth: number,
    expectedRatio: number,
    maxDepth: number
  ): number | null {
    if (barWidth <= 0) return null;
    let bestDiff = Infinity;
    let bestRatio: number | null = null;

    const visit = (node: HTMLElement, depth: number): void => {
      if (depth > maxDepth) return;
      for (const child of Array.from(node.children)) {
        if (!(child instanceof HTMLElement) || isOwnOverlayElement(child)) continue;
        const cr = getSafeRect(child);
        if (cr.height > 0 && cr.height <= 32) {
          let ratio = cr.width / barWidth;
          const inlineSx = parseScaleX(child.style.transform || "");
          if (inlineSx !== null && (ratio > 0.95 || Math.abs(inlineSx - expectedRatio) < Math.abs(ratio - expectedRatio))) {
            ratio = inlineSx;
          } else if (ratio > 0.95) {
            try {
              const compSx = parseScaleX(window.getComputedStyle(child).transform || "");
              if (compSx !== null && compSx < 0.999) {
                ratio = compSx;
              }
            } catch {
              // Ignore computed style issues
            }
          }

          if (ratio >= 0 && ratio <= 1.05) {
            const diff = Math.abs(ratio - expectedRatio);
            if (diff < bestDiff) {
              bestDiff = diff;
              bestRatio = ratio;
            }
          }
        }
        if (depth < maxDepth && child.children.length > 0) {
          visit(child, depth + 1);
        }
      }
    };

    visit(barEl, 1);
    return bestDiff <= 0.12 ? bestRatio : null;
  }

  private computeCorrelationBonus(
    history: Array<{ mediaRatio: number; fillRatio: number }>
  ): number {
    if (history.length < 2) return 0;
    const first = history[0];
    const last = history[history.length - 1];
    const dMedia = last.mediaRatio - first.mediaRatio;
    const dFill = last.fillRatio - first.fillRatio;
    if (Math.abs(dMedia) < 0.01) return 0;

    // Both moved in the same direction and tracked within tight tolerance
    if (Math.sign(dMedia) !== Math.sign(dFill)) return 0;
    const maxErr = Math.max(
      ...history.map((h) => Math.abs(h.fillRatio - h.mediaRatio))
    );
    if (maxErr <= 0.04) return 32;
    if (maxErr <= 0.08) return 22;
    return 0;
  }
}

function isNestedWithin(a: HTMLElement, b: HTMLElement): boolean {
  return a === b || a.contains(b) || b.contains(a);
}

/**
 * Discover the best primary progress bar (plus any distinct secondary ambient/mini bars)
 * inside a media player's DOM/ShadowDOM subtree.
 * Returns `{ isFallback: true, barElement: null }` when no native bar can be reliably located.
 */
export function findProgressBar(
  media: HTMLMediaElement,
  options: ProgressBarFinderOptions = {}
): DiscoveredProgressBar {
  const minScore = options.minScore ?? 35;
  const playerContainer = resolvePlayerContainer(media);
  const containerRect = getSafeRect(playerContainer);
  const mediaRect = getSafeRect(media);

  const candidates = querySelectorAllDeep<HTMLElement>(playerContainer, "*");

  const scoredAll: ScoredCandidate[] = [];
  for (const el of candidates) {
    const bonus = options.correlationBonuses?.get(el) ?? 0;
    const scored = scoreProgressBarCandidate(el, media, containerRect, mediaRect, bonus);
    if (scored && scored.score >= minScore) {
      scoredAll.push(scored);
    }
  }

  if (scoredAll.length === 0) {
    return {
      barElement: null,
      interactiveContainer: null,
      playerContainer,
      score: 0,
      strategy: "fallback-dock",
      isFallback: true,
    };
  }

  scoredAll.sort((a, b) => {
    // Prefer a high-confidence non-ambient primary scrubber over a passive bottom ambient strip
    // so correlation bonuses cannot clamp both to 100 and flip primary onto a passive mini bar.
    if (a.isAmbientBar !== b.isAmbientBar) {
      const nonAmbient = a.isAmbientBar ? b : a;
      const ambient = a.isAmbientBar ? a : b;
      if (
        nonAmbient.hasProgressEvidence &&
        nonAmbient.rawScore >= 55 &&
        ambient.rawScore - nonAmbient.rawScore < 25
      ) {
        return a.isAmbientBar ? 1 : -1;
      }
    }
    if (b.rawScore !== a.rawScore) return b.rawScore - a.rawScore;
    if (a.isInteractive !== b.isInteractive) return a.isInteractive ? -1 : 1;
    // Tie-break: prefer deeper inner track container when nested
    if (a.element.contains(b.element)) return 1;
    if (b.element.contains(a.element)) return -1;
    // Tie-break: prefer thinner, tighter inner bar element
    if (a.rect.height !== b.rect.height) return a.rect.height - b.rect.height;
    return 0;
  });

  const best = scoredAll[0];

  // If the best bar is a replaced element (`<input>` or `<progress>`) that cannot host children,
  // mount the overlay on its parent wrapper while keeping the exact element for bounds alignment.
  const barTag = best.element.tagName.toUpperCase();
  let hostEl = best.element;
  let interactiveEl = best.element;
  if (barTag === "INPUT" || barTag === "PROGRESS") {
    hostEl = best.element.parentElement ?? playerContainer;
    interactiveEl = best.element;
  } else {
    // Walk up to 3 levels to find the clickable scrubber hitbox (<= 28px tall, vertically aligned,
    // and strictly free of unrelated toolbar buttons/text) so hover tooltips work seamlessly
    // without ever climbing into an enclosing control bar container.
    let probeParent = best.element.parentElement;
    const bestCenterY = (best.rect.top + best.rect.bottom) * 0.5;
    for (let up = 0; up < 3 && probeParent && probeParent !== playerContainer; up++) {
      if (
        containsInteractiveFormOrButtons(probeParent) ||
        hasVisibleTextContent(probeParent)
      ) {
        break;
      }
      const parentRect = getSafeRect(probeParent);
      const parentCenterY = (parentRect.top + parentRect.bottom) * 0.5;
      if (
        parentRect.width >= best.rect.width * 0.95 &&
        parentRect.width <= best.rect.width * 1.08 &&
        parentRect.height > 0 &&
        parentRect.height <= 28 &&
        Math.abs(parentCenterY - bestCenterY) <= 14
      ) {
        interactiveEl = probeParent;
        probeParent = probeParent.parentElement;
      } else {
        break;
      }
    }
  }

  // Discover distinct secondary progress bars (e.g. thin auto-hide bottom ambient bar)
  // that are NOT nested inside the primary bar, are genuinely thin progress tracks (<= 8px),
  // carry real progress evidence, and sit at a distinct vertical position.
  const secondaryBars: HTMLElement[] = [];
  const primaryCenterY = (best.rect.top + best.rect.bottom) * 0.5;
  const refW = Math.max(mediaRect.width, containerRect.width, 200);
  for (let i = 1; i < scoredAll.length && secondaryBars.length < 2; i++) {
    const cand = scoredAll[i];
    if (!cand.hasProgressEvidence) continue;
    if (cand.score < Math.max(minScore, 52)) continue;
    if (cand.rect.height > 8 || cand.rect.width < Math.max(refW * 0.72, best.rect.width * 0.85)) {
      continue;
    }
    const tag = cand.element.tagName.toUpperCase();
    if (tag === "INPUT" || tag === "PROGRESS") continue;
    if (isNestedWithin(hostEl, cand.element) || isNestedWithin(interactiveEl, cand.element)) {
      continue;
    }
    if (secondaryBars.some((existing) => isNestedWithin(existing, cand.element))) {
      continue;
    }
    const candCenterY = (cand.rect.top + cand.rect.bottom) * 0.5;
    if (Math.abs(candCenterY - primaryCenterY) < 8) continue;
    secondaryBars.push(cand.element);
  }

  return {
    barElement: hostEl,
    interactiveContainer: interactiveEl,
    playerContainer,
    score: best.score,
    strategy: best.strategy,
    isFallback: false,
    secondaryBars,
  };
}
