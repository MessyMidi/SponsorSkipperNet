import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  accumulateEncoderOutputToGrid,
  buildOverlappingSubChunkPlan,
  buildPositionFeatures,
  decodeSegmentsFromProbs,
  downsample4HzTo1Hz,
  poolChunkOutputsTo1Hz,
  poolEncoderOutputTo1Hz,
  POS_FEAT_DIM,
  SENSEVOICE_LFR_FRAME_SEC,
} from "../src/core/sponsor-decoder";

describe("sponsor-decoder (pooling, position features, segment decoding)", () => {
  it("pools 60ms LFR encoder output into exact 1Hz bins and forward-fills empty tail seconds", () => {
    const hiddenDim = 4;
    const numLfrFrames = 500;
    const encoderOut = new Float32Array(numLfrFrames * hiddenDim);

    for (let f = 0; f < numLfrFrames; f++) {
      const sec = Math.floor((f + 0.5) * SENSEVOICE_LFR_FRAME_SEC);
      for (let d = 0; d < hiddenDim; d++) {
        encoderOut[f * hiddenDim + d] = sec * 10 + d;
      }
    }

    const pooled = poolEncoderOutputTo1Hz(encoderOut, numLfrFrames, hiddenDim, 30.0);
    expect(pooled.numSeconds).toBe(30);
    expect(pooled.feats1Hz.length).toBe(30 * hiddenDim);
    for (let s = 0; s < 30; s++) {
      for (let d = 0; d < hiddenDim; d++) {
        expect(pooled.feats1Hz[s * hiddenDim + d]).toBeCloseTo(s * 10 + d, 5);
      }
    }

    const shortEnc = new Float32Array(20 * 2);
    for (let f = 0; f < 20; f++) {
      const sec = Math.floor((f + 0.5) * SENSEVOICE_LFR_FRAME_SEC);
      shortEnc[f * 2] = sec === 0 ? 1.0 : 5.0;
      shortEnc[f * 2 + 1] = sec === 0 ? 2.0 : 6.0;
    }
    const shortPooled = poolEncoderOutputTo1Hz(shortEnc, 20, 2, 2.4);
    expect(shortPooled.numSeconds).toBe(3);
    expect(Array.from(shortPooled.feats1Hz)).toEqual([1, 2, 5, 6, 5, 6]);
  });

  it("pools multi-chunk encoder outputs identically to single-chunk concatenation", () => {
    const dim = 2;
    const chunk0 = new Float32Array(500 * dim).fill(1.5);
    const chunk1 = new Float32Array(100 * dim).fill(3.5);

    const pooled = poolChunkOutputsTo1Hz(
      [
        { encoderOut: chunk0, numLfrFrames: 500 },
        { encoderOut: chunk1, numLfrFrames: 100 },
      ],
      dim,
      37
    );
    expect(pooled.length).toBe(37 * dim);
    expect(pooled[0]).toBeCloseTo(1.5, 5);
    expect(pooled[29 * dim]).toBeCloseTo(1.5, 5);
    expect(pooled[30 * dim]).toBeCloseTo(3.5, 5);
    expect(pooled[36 * dim]).toBeCloseTo(3.5, 5);
  });

  it("builds exact 3-channel normalized position features at start, mid, and end", () => {
    const startPos = buildPositionFeatures(3, 0, 1200);
    expect(startPos.length).toBe(3 * POS_FEAT_DIM);
    expect(startPos[0]).toBeCloseTo(0.5 / 1200, 6);
    expect(startPos[1]).toBeCloseTo(0.5 / 600, 6);
    expect(startPos[2]).toBeCloseTo(1.0, 6);

    const midPos = buildPositionFeatures(2, 600, 1200);
    expect(midPos[0]).toBeCloseTo(600.5 / 1200, 6);
    expect(midPos[1]).toBeCloseTo(1.0, 6);
    expect(midPos[2]).toBeCloseTo(599.5 / 600, 6);

    const endPos = buildPositionFeatures(2, 1198, 1200);
    expect(endPos[3]).toBeCloseTo(1199.5 / 1200, 6);
    expect(endPos[4]).toBeCloseTo(1.0, 6);
    expect(endPos[5]).toBeCloseTo(0.5 / 600, 6);
  });

  it("decodes segments with hysteresis, gap bridging, min-duration filtering, and offset shifting", () => {
    const numSec = 60;
    const frameProbs = new Float32Array(numSec * 5);

    for (let t = 10; t <= 17; t++) frameProbs[t * 5 + 0] = 0.92;
    for (let t = 20; t <= 25; t++) frameProbs[t * 5 + 0] = 0.9;
    for (let t = 40; t <= 42; t++) frameProbs[t * 5 + 0] = 0.95;
    for (let t = 48; t <= 51; t++) frameProbs[t * 5 + 2] = 0.72;

    const segments = decodeSegmentsFromProbs({
      frameProbs,
      numSeconds: numSec,
      offsetSec: 100,
      totalDuration: 300,
      sponsorThreshold: 0.85,
      otherThreshold: 0.65,
    });

    expect(segments.length).toBe(2);

    const sponsorSeg = segments[0];
    expect(sponsorSeg.category).toBe("sponsor");
    expect(sponsorSeg.source).toBe("local-onnx");
    expect(sponsorSeg.start).toBe(110);
    expect(sponsorSeg.end).toBe(126);
    expect(sponsorSeg.id).toBe("sponsor-1100-1260");
    expect(sponsorSeg.confidence).toBeGreaterThan(0.7);
    expect(sponsorSeg.reason).toContain("Local AI confidence");

    const interactionSeg = segments[1];
    expect(interactionSeg.category).toBe("interaction");
    expect(interactionSeg.start).toBe(148);
    expect(interactionSeg.end).toBe(152);
  });

  it("does not bridge gaps larger than gapMergeSec and applies videoProbs gating + boundary refinement", () => {
    const numSec = 50;
    const frameProbs = new Float32Array(numSec * 5);
    const boundaryProbs = new Float32Array(numSec * 5 * 2);

    for (let t = 5; t <= 12; t++) frameProbs[t * 5 + 0] = 0.92;
    for (let t = 18; t <= 26; t++) frameProbs[t * 5 + 0] = 0.92;

    boundaryProbs[(6 * 5 + 0) * 2 + 0] = 0.8;
    boundaryProbs[(12 * 5 + 0) * 2 + 1] = 0.8;

    for (let t = 42; t <= 47; t++) frameProbs[t * 5 + 4] = 0.85;

    const videoProbs = new Float32Array([0.9, 0.0, 0.0, 0.0, 0.1]);

    const segments = decodeSegmentsFromProbs({
      frameProbs,
      numSeconds: numSec,
      boundaryProbs,
      videoProbs,
      offsetSec: 0,
      totalDuration: 50,
      stepSec: 1.0,
      sponsorThreshold: 0.85,
      otherThreshold: 0.65,
    });

    expect(segments.length).toBe(2);
    expect(segments[0].category).toBe("sponsor");
    expect(segments[0].start).toBe(6.5);
    expect(segments[0].end).toBe(12.5);
    expect(segments[1].category).toBe("sponsor");
    expect(segments[1].start).toBe(18);
    expect(segments[1].end).toBe(27);
  });

  it("matches Python V2 4Hz decoder (2-ad split + creep pull-in + offset consensus) on v2_parity.json", () => {
    const fixturePath = path.resolve(__dirname, "fixtures/v2_parity.json");
    const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf-8")) as {
      decoder_expected: Array<{
        category: string;
        start: number;
        end: number;
        confidence: number;
      }>;
    };

    const T = 400;
    const fp = new Float32Array(T * 5);
    const bp = new Float32Array(T * 5 * 2);
    const op = new Float32Array(T * 5 * 2);
    const vp = new Float32Array([0.95, 0, 0, 0, 0]);

    for (let t = 52; t < 183; t++) fp[t * 5] = 0.65;
    for (let t = 81; t < 183; t++) fp[t * 5] = 0.92;
    for (let t = 183; t < 189; t++) fp[t * 5] = 0.68;
    for (let t = 189; t < 282; t++) fp[t * 5] = 0.93;

    for (let t = 0; t < T; t++) {
      const c = (t + 0.5) * 0.25;
      const bs1 = Math.exp(-0.5 * ((c - 20.3) / 0.5) ** 2) * 0.85;
      const bs2 = Math.exp(-0.5 * ((c - 47.2) / 0.5) ** 2) * 0.85;
      const be1 = Math.exp(-0.5 * ((c - 45.6) / 0.5) ** 2) * 0.85;
      const be2 = Math.exp(-0.5 * ((c - 70.4) / 0.5) ** 2) * 0.85;
      bp[(t * 5 + 0) * 2 + 0] = Math.max(bs1, bs2);
      bp[(t * 5 + 0) * 2 + 1] = Math.max(be1, be2);

      if (t >= 81 && t < 183) {
        op[(t * 5 + 0) * 2 + 0] = Math.max(0.1, c - 20.3);
        op[(t * 5 + 0) * 2 + 1] = Math.max(0.1, 45.6 - c);
      } else if (t >= 189 && t < 282) {
        op[(t * 5 + 0) * 2 + 0] = Math.max(0.1, c - 47.2);
        op[(t * 5 + 0) * 2 + 1] = Math.max(0.1, 70.4 - c);
      }
    }

    const decoded = decodeSegmentsFromProbs({
      frameProbs: fp,
      numSeconds: T,
      boundaryProbs: bp,
      offsetPreds: op,
      videoProbs: vp,
      stepSec: 0.25,
      offsetSec: 0,
      totalDuration: 100,
      sponsorThreshold: 0.75,
      otherThreshold: 0.65,
    });

    expect(decoded.length).toBe(fixture.decoder_expected.length);
    for (let i = 0; i < decoded.length; i++) {
      expect(decoded[i].category).toBe(fixture.decoder_expected[i].category);
      expect(decoded[i].start).toBeCloseTo(fixture.decoder_expected[i].start, 2);
      expect(decoded[i].end).toBeCloseTo(fixture.decoder_expected[i].end, 2);
      expect(decoded[i].confidence).toBeCloseTo(fixture.decoder_expected[i].confidence, 3);
    }
  });

  it("builds seam-free overlapping sub-chunk plans (absorbing <6s tails) and downsamples 4Hz to 1Hz", () => {
    const plan = buildOverlappingSubChunkPlan(
      Math.round(63.2 * 16000),
      16000,
      0.0,
      0.0,
      63.2
    );
    expect(plan.length).toBe(2);
    expect(plan[0].keepStartSec).toBe(0);
    expect(plan[0].keepEndSec).toBe(30);
    expect(plan[1].padStartSec).toBeCloseTo(28.0, 3);
    expect(plan[1].keepStartSec).toBe(30);
    expect(plan[1].keepEndSec).toBeCloseTo(63.2, 3);

    const dim = 2;
    const feats4Hz = new Float32Array([
      1, 2, 3, 4, 5, 6, 7, 8,
      10, 20, 30, 40,
    ]);
    const pooled = downsample4HzTo1Hz(feats4Hz, 6, dim);
    expect(pooled.numSeconds).toBe(2);
    expect(Array.from(pooled.feats1Hz)).toEqual([4, 5, 20, 30]);

    const acc = new Float32Array(4 * 2);
    const cnt = new Float32Array(4);
    const enc = new Float32Array(50 * 2).fill(3.0);
    accumulateEncoderOutputToGrid(enc, 50, 2, 10.0, 10.0, 11.0, acc, cnt, 4, 0.25, 40);
    expect(Array.from(cnt)).toEqual([4, 4, 4, 5]);
  });

  it("never lets boundary refinement pull adjacent split spans of the same category into overlapping segments", () => {
    const T = 360; // 90s at 4Hz
    const fp = new Float32Array(T * 5);
    const bp = new Float32Array(T * 5 * 2);
    const vp = new Float32Array([0, 0, 0, 0.95, 0]);

    // Continuous intro probability across 0..84s (bins 0..335) with a split pair right at 3.5s
    for (let t = 0; t < 336; t++) {
      fp[t * 5 + 3] = 0.85;
    }
    // Strong start peak at t=0 (0.0s), plus a split end/start pair around bin 13-14 (3.25s-3.5s)
    bp[(0 * 5 + 3) * 2 + 0] = 0.95;
    bp[(13 * 5 + 3) * 2 + 1] = 0.72;
    bp[(14 * 5 + 3) * 2 + 0] = 0.70;
    bp[(335 * 5 + 3) * 2 + 1] = 0.85;

    const decoded = decodeSegmentsFromProbs({
      frameProbs: fp,
      numSeconds: T,
      boundaryProbs: bp,
      videoProbs: vp,
      stepSec: 0.25,
      offsetSec: 0,
      totalDuration: 90,
      sponsorThreshold: 0.85,
      otherThreshold: 0.65,
    });

    const intros = decoded.filter((s) => s.category === "intro");
    expect(intros.length).toBeGreaterThanOrEqual(1);
    for (let i = 1; i < intros.length; i++) {
      expect(intros[i].start).toBeGreaterThanOrEqual(intros[i - 1].end);
    }
  });
});
