/**
 * 1:1 TypeScript port of SenseVoice 4.0 Hz / 1.0 Hz feature pooling (`training/src/extract_features.py`)
 * and SponsorSkipperNet V1/V2 position features & segment post-processor (`training/src/model.py`).
 */

import { MODEL_CATEGORIES } from "../shared/categories";
import type { SegmentCategory, SponsorSegment } from "../shared/types";

export const SENSEVOICE_CHUNK_SEC = 30.0;
export const SENSEVOICE_OVERLAP_SEC = 2.0;
export const SENSEVOICE_MIN_TAIL_SEC = 6.0;
export const SENSEVOICE_LFR_FRAME_SEC = 0.06;
export const SENSEVOICE_HIDDEN_DIM = 512;
export const POS_FEAT_DIM = 3;
export const SPONSOR_V2_HZ = 4;
export const SPONSOR_V2_STEP_SEC = 0.25;

export const DEFAULT_MIN_DURATION_SEC: Record<SegmentCategory, number> = {
  sponsor: 6.0,
  selfpromo: 5.0,
  interaction: 3.0,
  intro: 3.0,
  outro: 3.0,
};

export interface Pooled1HzResult {
  feats1Hz: Float32Array;
  numSeconds: number;
}

export interface ChunkEncoderOutput {
  encoderOut: Float32Array;
  numLfrFrames: number;
}

export interface AudioSubChunkPlan {
  padStartSample: number;
  padEndSample: number;
  padStartSec: number;
  keepStartSec: number;
  keepEndSec: number;
}

export function buildOverlappingSubChunkPlan(
  totalSamples: number,
  sampleRate: number,
  decodeStartSec: number,
  keepStartSec: number,
  keepEndSec: number,
  chunkSec = SENSEVOICE_CHUNK_SEC,
  overlapSec = SENSEVOICE_OVERLAP_SEC,
  minTailSec = SENSEVOICE_MIN_TAIL_SEC
): AudioSubChunkPlan[] {
  const batchDurSec = totalSamples / sampleRate;
  if (totalSamples < 400 || batchDurSec <= 0) {
    return [];
  }

  const decodeEndSec = decodeStartSec + batchDurSec;
  const effKeepStart = Math.max(decodeStartSec, keepStartSec);
  const effKeepEnd = Math.min(decodeEndSec, keepEndSec);
  if (effKeepEnd <= effKeepStart + 1e-4) {
    return [];
  }

  const coreEdges: Array<[number, number]> = [];
  let cur = effKeepStart;
  while (cur < effKeepEnd - 1e-4) {
    let nxt = Math.min(effKeepEnd, cur + chunkSec);
    const rem = effKeepEnd - nxt;
    if (rem > 1e-4 && rem < minTailSec) {
      nxt = effKeepEnd;
    }
    coreEdges.push([cur, nxt]);
    cur = nxt;
  }

  const plan: AudioSubChunkPlan[] = [];
  for (const [ks, ke] of coreEdges) {
    const padS = Math.max(decodeStartSec, ks - overlapSec);
    const padE = Math.min(decodeEndSec, ke + overlapSec);
    const s0 = Math.max(0, Math.round((padS - decodeStartSec) * sampleRate));
    const s1 = Math.min(totalSamples, Math.round((padE - decodeStartSec) * sampleRate));
    if (s1 - s0 < 400) continue;
    plan.push({
      padStartSample: s0,
      padEndSample: s1,
      padStartSec: decodeStartSec + s0 / sampleRate,
      keepStartSec: ks,
      keepEndSec: ke,
    });
  }
  return plan;
}

export function accumulateEncoderOutputToGrid(
  encoderOut: Float32Array,
  numLfrFrames: number,
  hiddenDim: number,
  padStartSec: number,
  keepStartSec: number,
  keepEndSec: number,
  outAccum: Float32Array,
  outCounts: Float32Array,
  totalBins: number,
  stepSec = SPONSOR_V2_STEP_SEC,
  binOffset = 0
): void {
  if (numLfrFrames <= 0 || hiddenDim <= 0 || totalBins <= 0) return;

  for (let f = 0; f < numLfrFrames; f++) {
    const frameTime = padStartSec + (f + 0.5) * SENSEVOICE_LFR_FRAME_SEC;
    if (frameTime < keepStartSec - 1e-6 || frameTime >= keepEndSec + 1e-6) {
      continue;
    }
    const localIdx = Math.floor(frameTime / stepSec) - binOffset;
    if (localIdx < 0 || localIdx >= totalBins) continue;

    const srcOffset = f * hiddenDim;
    const dstOffset = localIdx * hiddenDim;
    for (let d = 0; d < hiddenDim; d++) {
      outAccum[dstOffset + d] += encoderOut[srcOffset + d];
    }
    outCounts[localIdx] += 1.0;
  }
}

export function downsample4HzTo1Hz(
  feats4Hz: Float32Array,
  numBins4Hz: number,
  hiddenDim = SENSEVOICE_HIDDEN_DIM
): Pooled1HzResult {
  if (numBins4Hz <= 0 || hiddenDim <= 0) {
    return { feats1Hz: new Float32Array(0), numSeconds: 0 };
  }
  const numSeconds = Math.ceil(numBins4Hz / SPONSOR_V2_HZ);
  const out = new Float32Array(numSeconds * hiddenDim);

  for (let s = 0; s < numSeconds; s++) {
    const b0 = s * SPONSOR_V2_HZ;
    const b1 = Math.min(numBins4Hz, b0 + SPONSOR_V2_HZ);
    const cnt = b1 - b0;
    if (cnt <= 0) continue;
    const inv = 1.0 / cnt;
    const dstOff = s * hiddenDim;
    for (let b = b0; b < b1; b++) {
      const srcOff = b * hiddenDim;
      for (let d = 0; d < hiddenDim; d++) {
        out[dstOff + d] += feats4Hz[srcOff + d];
      }
    }
    for (let d = 0; d < hiddenDim; d++) {
      out[dstOff + d] *= inv;
    }
  }
  return { feats1Hz: out, numSeconds };
}

export function poolEncoderOutputTo1Hz(
  encoderOut: Float32Array,
  numLfrFrames: number,
  hiddenDim: number,
  chunkDurationSec: number
): Pooled1HzResult {
  const numSeconds = Math.ceil(chunkDurationSec);
  if (numSeconds <= 0 || numLfrFrames <= 0 || hiddenDim <= 0) {
    return { feats1Hz: new Float32Array(0), numSeconds: 0 };
  }

  const out = new Float32Array(numSeconds * hiddenDim);
  const counts = new Float32Array(numSeconds);

  accumulateEncoderOutputToGrid(
    encoderOut,
    numLfrFrames,
    hiddenDim,
    0.0,
    0.0,
    numSeconds,
    out,
    counts,
    numSeconds,
    1.0
  );

  for (let s = 0; s < numSeconds; s++) {
    const c = counts[s];
    if (c > 0) {
      const inv = 1.0 / c;
      const rowOffset = s * hiddenDim;
      for (let d = 0; d < hiddenDim; d++) {
        out[rowOffset + d] *= inv;
      }
    }
  }

  for (let s = 1; s < numSeconds; s++) {
    if (counts[s] === 0 && counts[s - 1] > 0) {
      const prevOffset = (s - 1) * hiddenDim;
      const curOffset = s * hiddenDim;
      out.set(out.subarray(prevOffset, prevOffset + hiddenDim), curOffset);
      counts[s] = 1.0;
    }
  }

  return { feats1Hz: out, numSeconds };
}

export function poolChunkOutputsTo1Hz(
  chunks: ChunkEncoderOutput[],
  hiddenDim: number,
  totalSec: number,
  chunkSec = SENSEVOICE_CHUNK_SEC
): Float32Array {
  if (totalSec <= 0 || chunks.length === 0 || hiddenDim <= 0) {
    return new Float32Array(0);
  }

  const out = new Float32Array(totalSec * hiddenDim);
  const counts = new Float32Array(totalSec);

  for (let cIdx = 0; cIdx < chunks.length; cIdx++) {
    const { encoderOut, numLfrFrames } = chunks[cIdx];
    const chunkStartSec = cIdx * chunkSec;
    accumulateEncoderOutputToGrid(
      encoderOut,
      numLfrFrames,
      hiddenDim,
      chunkStartSec,
      chunkStartSec,
      chunkStartSec + chunkSec,
      out,
      counts,
      totalSec,
      1.0
    );
  }

  for (let s = 0; s < totalSec; s++) {
    const c = counts[s];
    if (c > 0) {
      const inv = 1.0 / c;
      const rowOffset = s * hiddenDim;
      for (let d = 0; d < hiddenDim; d++) {
        out[rowOffset + d] *= inv;
      }
    }
  }

  for (let s = 1; s < totalSec; s++) {
    if (counts[s] === 0 && counts[s - 1] > 0) {
      const prevOffset = (s - 1) * hiddenDim;
      const curOffset = s * hiddenDim;
      out.set(out.subarray(prevOffset, prevOffset + hiddenDim), curOffset);
      counts[s] = 1.0;
    }
  }

  return out;
}

function clamp01(v: number): number {
  if (v <= 0.0) return 0.0;
  if (v >= 1.0) return 1.0;
  return v;
}

function clampRange(v: number, lo: number, hi: number): number {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

export function buildPositionFeatures(
  numSteps: number,
  offsetSec: number,
  totalDuration: number,
  stepSec = 1.0
): Float32Array {
  if (numSteps <= 0) {
    return new Float32Array(0);
  }

  const dur = Math.max(totalDuration, offsetSec + numSteps * stepSec, 1.0);
  const out = new Float32Array(numSteps * POS_FEAT_DIM);

  for (let i = 0; i < numSteps; i++) {
    const t = offsetSec + (i + 0.5) * stepSec;
    const base = i * POS_FEAT_DIM;
    out[base] = clamp01(t / dur);
    out[base + 1] = clamp01(t / 600.0);
    out[base + 2] = clamp01((dur - t) / 600.0);
  }

  return out;
}

function weightedMedian(values: number[], weights: number[]): number {
  const n = values.length;
  if (n === 0) return 0.0;
  if (n === 1) return values[0];
  const indices = new Array<number>(n);
  for (let i = 0; i < n; i++) indices[i] = i;
  indices.sort((a, b) => values[a] - values[b]);

  let totalW = 0.0;
  for (let i = 0; i < n; i++) {
    totalW += Math.max(weights[i], 1e-6);
  }
  const half = 0.5 * totalW;
  let acc = 0.0;
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    acc += Math.max(weights[idx], 1e-6);
    if (acc >= half) {
      return values[idx];
    }
  }
  return values[indices[n - 1]];
}

function centroidPeakTime(
  bCol: Float32Array,
  peakIdx: number,
  stepSec: number,
  offsetSec: number,
  floor = 0.12
): number {
  const tLen = bCol.length;
  const radius = Math.max(1, Math.round(0.5 / stepSec));
  const lo = Math.max(0, peakIdx - radius);
  const hi = Math.min(tLen, peakIdx + radius + 1);

  let wSum = 0.0;
  let weightedIdx = 0.0;
  for (let k = lo; k < hi; k++) {
    const w = Math.max(0.0, bCol[k] - floor);
    wSum += w;
    weightedIdx += k * w;
  }
  if (wSum <= 1e-6) {
    return offsetSec + (peakIdx + 0.5) * stepSec;
  }
  const centerIdx = weightedIdx / wSum;
  return offsetSec + (centerIdx + 0.5) * stepSec;
}

export interface DecodeSegmentsOptions {
  frameProbs: Float32Array;
  numSeconds: number;
  boundaryProbs?: Float32Array | null;
  offsetPreds?: Float32Array | null;
  videoProbs?: Float32Array | null;
  offsetSec?: number;
  totalDuration?: number;
  stepSec?: number;
  sponsorThreshold: number;
  otherThreshold: number;
  thresholds?: Partial<Record<SegmentCategory, number>>;
  minDurationSec?: Partial<Record<SegmentCategory, number>>;
  gapMergeSec?: number;
  videoGate?: number;
}

export function decodeSegmentsFromProbs(
  options: DecodeSegmentsOptions
): SponsorSegment[] {
  const {
    frameProbs,
    numSeconds: tLen,
    boundaryProbs = null,
    offsetPreds = null,
    videoProbs = null,
    offsetSec = 0.0,
    totalDuration = 0.0,
    stepSec = 1.0,
    sponsorThreshold,
    otherThreshold,
    thresholds,
    minDurationSec,
    gapMergeSec = 2.5,
    videoGate = 0.25,
  } = options;

  const numClasses = MODEL_CATEGORIES.length;
  if (tLen <= 0 || frameProbs.length < tLen * numClasses) {
    return [];
  }

  const isHighRes = stepSec <= 0.5 + 1e-6;
  const hasBoundary =
    boundaryProbs !== null && boundaryProbs.length >= tLen * numClasses * 2;
  const hasOffsets =
    offsetPreds !== null && offsetPreds.length >= tLen * numClasses * 2;
  const loRatioStart = isHighRes || hasOffsets ? 0.8 : 0.65;
  const loRatioEnd = isHighRes || hasOffsets ? 0.68 : 0.65;

  const winStartSec = offsetSec;
  const winEndSec = offsetSec + tLen * stepSec;

  const probsCol = new Float32Array(tLen);
  const smooth = new Float32Array(tLen);
  const bStartCol = hasBoundary ? new Float32Array(tLen) : null;
  const bEndCol = hasBoundary ? new Float32Array(tLen) : null;

  const results: SponsorSegment[] = [];
  const gapSteps = Math.round(gapMergeSec / stepSec);

  for (let cIdx = 0; cIdx < numClasses; cIdx++) {
    const cat = MODEL_CATEGORIES[cIdx];
    const baseTh = cat === "sponsor" ? sponsorThreshold : otherThreshold;
    const hiTh = thresholds?.[cat] ?? baseTh;
    const loThStart = hiTh * loRatioStart;
    const loThEnd = hiTh * loRatioEnd;
    const loTh = loThEnd;
    const minDur = minDurationSec?.[cat] ?? DEFAULT_MIN_DURATION_SEC[cat];

    const vidProb =
      videoProbs && videoProbs.length > cIdx ? videoProbs[cIdx] : null;
    if (vidProb !== null && vidProb < Math.min(videoGate, hiTh * 0.5)) {
      continue;
    }

    for (let t = 0; t < tLen; t++) {
      probsCol[t] = frameProbs[t * numClasses + cIdx];
      if (hasBoundary && boundaryProbs && bStartCol && bEndCol) {
        const bOff = (t * numClasses + cIdx) * 2;
        bStartCol[t] = boundaryProbs[bOff];
        bEndCol[t] = boundaryProbs[bOff + 1];
      }
    }

    if (tLen >= 3) {
      const wSide = isHighRes ? 0.2 : 0.25;
      const wMid = isHighRes ? 0.6 : 0.5;
      smooth[0] = wMid * probsCol[0] + wSide * probsCol[1];
      for (let t = 1; t < tLen - 1; t++) {
        smooth[t] =
          wSide * probsCol[t - 1] + wMid * probsCol[t] + wSide * probsCol[t + 1];
      }
      smooth[tLen - 1] = wSide * probsCol[tLen - 2] + wMid * probsCol[tLen - 1];
    } else {
      smooth.set(probsCol);
    }

    const rawSpans: Array<[number, number]> = [];
    let i = 0;
    while (i < tLen) {
      if (smooth[i] >= hiTh) {
        let s = i;
        while (s > 0 && smooth[s - 1] >= loThStart) {
          s--;
        }
        let e = i;
        while (e + 1 < tLen && smooth[e + 1] >= loThEnd) {
          e++;
        }
        if (rawSpans.length > 0 && s <= rawSpans[rawSpans.length - 1][1] + 1) {
          rawSpans[rawSpans.length - 1][1] = Math.max(
            rawSpans[rawSpans.length - 1][1],
            e
          );
        } else {
          rawSpans.push([s, e]);
        }
        i = e + 1;
      } else {
        i++;
      }
    }

    const splitSpans: Array<[number, number]> = [];
    const minSteps = Math.max(2, Math.round(minDur / stepSec));
    const pairGapSteps = Math.max(1, Math.round(3.0 / stepSec));

    for (const [s, e] of rawSpans) {
      if (bStartCol && bEndCol && e - s + 1 >= minSteps * 2 + 2) {
        let curS = s;
        let scan = s + minSteps;
        while (scan <= e - minSteps) {
          if (bEndCol[scan] >= 0.45) {
            const nb0 = Math.max(curS + 1, scan - 2);
            const nb1 = Math.min(e, scan + 3);
            let nbMax = bEndCol[nb0];
            for (let k = nb0 + 1; k < nb1; k++) {
              if (bEndCol[k] > nbMax) nbMax = bEndCol[k];
            }
            if (bEndCol[scan] >= nbMax - 1e-6) {
              const ks0 = scan + 1;
              const ks1 = Math.min(e - minSteps + 1, scan + pairGapSteps + 1);
              if (ks1 > ks0) {
                let kStart = ks0;
                let bestStartVal = bStartCol[ks0];
                for (let k = ks0 + 1; k < ks1; k++) {
                  if (bStartCol[k] > bestStartVal) {
                    bestStartVal = bStartCol[k];
                    kStart = k;
                  }
                }
                if (bestStartVal >= 0.45) {
                  let valley = smooth[scan];
                  for (let k = scan + 1; k <= kStart; k++) {
                    if (smooth[k] < valley) valley = smooth[k];
                  }
                  const strongPair = bEndCol[scan] >= 0.65 && bestStartVal >= 0.65;
                  if (valley < hiTh * 0.95 || strongPair) {
                    splitSpans.push([curS, scan]);
                    curS = kStart;
                    scan = curS + minSteps;
                    continue;
                  }
                }
              }
            }
          }
          scan++;
        }
        splitSpans.push([curS, e]);
      } else {
        splitSpans.push([s, e]);
      }
    }

    const mergedSpans: Array<[number, number]> = [];
    for (const [s, e] of splitSpans) {
      if (
        mergedSpans.length > 0 &&
        s - mergedSpans[mergedSpans.length - 1][1] - 1 <= gapSteps
      ) {
        const prevE = mergedSpans[mergedSpans.length - 1][1];
        let blocked = false;
        if (bStartCol && bEndCol) {
          let maxEnd = 0.0;
          const e0 = Math.max(0, prevE - 1);
          const e1 = Math.min(tLen, s + 1);
          for (let k = e0; k < e1; k++) {
            if (bEndCol[k] > maxEnd) maxEnd = bEndCol[k];
          }
          let maxStart = 0.0;
          const s0 = Math.max(0, prevE);
          const s1 = Math.min(tLen, s + 2);
          for (let k = s0; k < s1; k++) {
            if (bStartCol[k] > maxStart) maxStart = bStartCol[k];
          }
          blocked = maxEnd >= 0.5 && maxStart >= 0.5;
        }
        if (!blocked) {
          mergedSpans[mergedSpans.length - 1][1] = e;
          continue;
        }
      }
      mergedSpans.push([s, e]);
    }

    let prevCatResult: SponsorSegment | null = null;
    for (let spanIdx = 0; spanIdx < mergedSpans.length; spanIdx++) {
      const [s, e] = mergedSpans[spanIdx];
      const prevSpanEnd = spanIdx > 0 ? mergedSpans[spanIdx - 1][1] : -1;
      const nextSpanStart =
        spanIdx + 1 < mergedSpans.length ? mergedSpans[spanIdx + 1][0] : tLen;
      const rawStart = offsetSec + s * stepSec;
      const rawEnd = offsetSec + (e + 1) * stepSec;

      let tBStart: number | null = null;
      let peakSVal = 0.0;
      let tBEnd: number | null = null;
      let peakEVal = 0.0;

      if (bStartCol && bEndCol) {
        const sBack = Math.round(4.0 / stepSec);
        const sFwd = Math.round((isHighRes ? 10.0 : 6.0) / stepSec);
        const minGuard = Math.max(1, Math.round(2.0 / stepSec));
        const wS0 = Math.max(prevSpanEnd + 1, Math.max(0, s - sBack));
        const wS1 = Math.min(tLen, Math.min(e - minGuard + 1, s + sFwd + 1));
        if (wS1 > wS0) {
          let peakS = wS0;
          peakSVal = bStartCol[wS0];
          for (let t = wS0 + 1; t < wS1; t++) {
            if (bStartCol[t] > peakSVal) {
              peakSVal = bStartCol[t];
              peakS = t;
            }
          }
          if (peakSVal >= 0.25) {
            tBStart = centroidPeakTime(bStartCol, peakS, stepSec, offsetSec);
          }
        }

        const eBack = Math.round((isHighRes ? 8.0 : 5.0) / stepSec);
        const eFwd = Math.round(5.0 / stepSec);
        const wE0 = Math.max(0, Math.max(s + minGuard, e - eBack));
        const wE1 = Math.min(nextSpanStart, Math.min(tLen, e + eFwd + 1));
        if (wE1 > wE0) {
          let peakE = wE0;
          peakEVal = bEndCol[wE0];
          for (let t = wE0 + 1; t < wE1; t++) {
            if (bEndCol[t] > peakEVal) {
              peakEVal = bEndCol[t];
              peakE = t;
            }
          }
          if (peakEVal >= 0.25) {
            tBEnd = centroidPeakTime(bEndCol, peakE, stepSec, offsetSec);
          }
        }
      }

      let tOffStart: number | null = null;
      let tOffEnd: number | null = null;
      if (hasOffsets && offsetPreds) {
        const confTh = Math.max(loTh, hiTh * 0.85);
        const vStarts: number[] = [];
        const vEnds: number[] = [];
        const vWeights: number[] = [];

        for (let t = s; t <= e; t++) {
          if (probsCol[t] >= confTh) {
            const center = offsetSec + (t + 0.5) * stepSec;
            const oBase = (t * numClasses + cIdx) * 2;
            vStarts.push(center - offsetPreds[oBase]);
            vEnds.push(center + offsetPreds[oBase + 1]);
            vWeights.push(probsCol[t]);
          }
        }
        if (vStarts.length === 0) {
          for (let t = s; t <= e; t++) {
            const center = offsetSec + (t + 0.5) * stepSec;
            const oBase = (t * numClasses + cIdx) * 2;
            vStarts.push(center - offsetPreds[oBase]);
            vEnds.push(center + offsetPreds[oBase + 1]);
            vWeights.push(probsCol[t]);
          }
        }
        if (vStarts.length > 0) {
          tOffStart = weightedMedian(vStarts, vWeights);
          tOffEnd = weightedMedian(vEnds, vWeights);
        }
      }

      let startSec: number;
      if (tBStart !== null) {
        if (peakSVal >= 0.45) {
          startSec =
            tOffStart !== null && Math.abs(tBStart - tOffStart) <= 6.0
              ? 0.7 * tBStart + 0.3 * tOffStart
              : tBStart;
        } else {
          startSec =
            tOffStart !== null && Math.abs(tBStart - tOffStart) <= 10.0
              ? 0.55 * tBStart + 0.45 * tOffStart
              : tBStart;
        }
      } else if (tOffStart !== null) {
        const clampedOff = clampRange(tOffStart, rawStart - 5.0, rawEnd - minDur);
        startSec = 0.65 * clampedOff + 0.35 * rawStart;
      } else {
        startSec = rawStart;
      }

      let endSec: number;
      if (tBEnd !== null) {
        if (peakEVal >= 0.45) {
          endSec =
            tOffEnd !== null && Math.abs(tBEnd - tOffEnd) <= 6.0
              ? 0.7 * tBEnd + 0.3 * tOffEnd
              : tBEnd;
        } else {
          endSec =
            tOffEnd !== null && Math.abs(tBEnd - tOffEnd) <= 10.0
              ? 0.55 * tBEnd + 0.45 * tOffEnd
              : tBEnd;
        }
      } else if (tOffEnd !== null) {
        const clampedOff = clampRange(tOffEnd, startSec + minDur, rawEnd + 5.0);
        endSec = 0.65 * clampedOff + 0.35 * rawEnd;
      } else {
        endSec = rawEnd;
      }

      startSec = clampRange(startSec, winStartSec, winEndSec);
      if (prevCatResult !== null && startSec < prevCatResult.end) {
        startSec = prevCatResult.end;
      }
      endSec = clampRange(endSec, startSec, winEndSec);
      if (totalDuration > 0 && endSec > totalDuration) {
        endSec = totalDuration;
      }

      if (endSec - startSec < minDur) {
        continue;
      }

      const sliceS = Math.max(0, Math.floor((startSec - offsetSec) / stepSec));
      const sliceE = Math.min(
        tLen,
        Math.max(sliceS + 1, Math.ceil((endSec - offsetSec) / stepSec))
      );
      let sumProb = 0.0;
      for (let t = sliceS; t < sliceE; t++) {
        sumProb += probsCol[t];
      }
      let conf = sumProb / Math.max(1, sliceE - sliceS);
      if (vidProb !== null) {
        conf = 0.75 * conf + 0.25 * vidProb;
      }

      const roundedStart = Math.round(startSec * 100) / 100;
      const roundedEnd = Math.round(endSec * 100) / 100;
      const roundedConf = Math.round(conf * 10000) / 10000;

      const emitted: SponsorSegment = {
        id: `${cat}-${Math.round(roundedStart * 10)}-${Math.round(roundedEnd * 10)}`,
        category: cat,
        start: roundedStart,
        end: roundedEnd,
        confidence: roundedConf,
        reason: `Local AI confidence ${Math.round(roundedConf * 100)}%`,
        source: "local-onnx",
      };
      results.push(emitted);
      prevCatResult = emitted;
    }
  }

  results.sort((a, b) => a.start - b.start || a.end - b.end);
  return results;
}
