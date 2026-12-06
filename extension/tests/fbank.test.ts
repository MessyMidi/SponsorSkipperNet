import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  ACOUSTIC_FEAT_DIM,
  applyCmvn,
  applyLfr,
  computeAcousticBoundaryFeaturesSlice,
  computeKaldiFbank,
  extractSenseVoiceFrontend,
  FBANK_FRAME_LENGTH_SAMPLES,
  FBANK_LFR_FEAT_DIM,
  FBANK_NUM_MELS,
  parseCmvnJson,
} from "../src/core/fbank";

interface FbankParityFixture {
  description: string;
  config: Record<string, unknown>;
  waveform: number[];
  cmvn: [number[], number[]];
  fbank_shape: [number, number];
  fbank: number[][];
  expected_shape: [number, number];
  expected: number[][];
}

describe("fbank (FunASR WavFrontend pure-TS parity)", () => {
  it("parses both `{ cmvn: [means, vars] }` and `{ means, vars }` JSON formats", () => {
    const a = parseCmvnJson({ cmvn: [[-1, -2], [0.5, 0.25]] });
    expect(Array.from(a.means)).toEqual([-1, -2]);
    expect(Array.from(a.vars)).toEqual([0.5, 0.25]);

    const b = parseCmvnJson({ means: [1, 2, 3], vars: [4, 5, 6] });
    expect(Array.from(b.means)).toEqual([1, 2, 3]);
    expect(Array.from(b.vars)).toEqual([4, 5, 6]);

    expect(() => parseCmvnJson(null)).toThrow();
    expect(() => parseCmvnJson({ means: [1], vars: [1, 2] })).toThrow();
  });

  it("handles empty, short (<400 samples), exact-frame, and silent waveforms cleanly", () => {
    const empty = computeKaldiFbank(new Float32Array(0));
    expect(empty.numFrames).toBe(0);
    expect(empty.numMels).toBe(FBANK_NUM_MELS);
    expect(empty.data.length).toBe(0);

    const tooShort = computeKaldiFbank(new Float32Array(FBANK_FRAME_LENGTH_SAMPLES - 1));
    expect(tooShort.numFrames).toBe(0);

    const exactOne = computeKaldiFbank(new Float32Array(FBANK_FRAME_LENGTH_SAMPLES));
    expect(exactOne.numFrames).toBe(1);
    expect(exactOne.data.length).toBe(FBANK_NUM_MELS);
    for (let i = 0; i < exactOne.data.length; i++) {
      expect(Number.isFinite(exactOne.data[i])).toBe(true);
      expect(exactOne.data[i]).toBeCloseTo(Math.log(1.1920928955078125e-7), 3);
    }

    const twoFrames = computeKaldiFbank(new Float32Array(400 + 160));
    expect(twoFrames.numFrames).toBe(2);
  });

  it("applies LFR stacking with exact FunASR left/right padding and ceil(T/6) frame count", () => {
    const emptyLfr = applyLfr(new Float32Array(0), 0);
    expect(emptyLfr.numFrames).toBe(0);
    expect(emptyLfr.featDim).toBe(FBANK_LFR_FEAT_DIM);

    const numFrames = 7;
    const numMels = 2;
    const fbank = new Float32Array(numFrames * numMels);
    for (let t = 0; t < numFrames; t++) {
      fbank[t * 2] = t;
      fbank[t * 2 + 1] = t + 0.5;
    }

    const lfr = applyLfr(fbank, numFrames, numMels, 7, 6);
    expect(lfr.numFrames).toBe(2);
    expect(lfr.featDim).toBe(14);
    expect(Array.from(lfr.data.subarray(0, 14))).toEqual([
      0, 0.5, 0, 0.5, 0, 0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5,
    ]);
    expect(Array.from(lfr.data.subarray(14, 28))).toEqual([
      3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 6, 6.5, 6, 6.5, 6, 6.5,
    ]);

    const single = applyLfr(new Float32Array([42, -7]), 1, 2, 7, 6);
    expect(single.numFrames).toBe(1);
    expect(Array.from(single.data)).toEqual([
      42, -7, 42, -7, 42, -7, 42, -7, 42, -7, 42, -7, 42, -7,
    ]);
  });

  it("applies CMVN `(x + means) * vars` without mutating input", () => {
    const input = new Float32Array([10, 20, 30, 40]);
    const snapshot = new Float32Array(input);
    const cmvn = {
      means: new Float32Array([-2, -5]),
      vars: new Float32Array([0.5, 2.0]),
    };

    const out = applyCmvn(input, 2, 2, cmvn);
    expect(Array.from(out)).toEqual([4, 30, 14, 70]);
    expect(Array.from(input)).toEqual(Array.from(snapshot));
  });

  it("matches FunASR WavFrontend numerically on tests/fixtures/fbank_parity.json", () => {
    const fixturePath = path.resolve(__dirname, "fixtures/fbank_parity.json");
    expect(fs.existsSync(fixturePath)).toBe(true);

    const fixture = JSON.parse(
      fs.readFileSync(fixturePath, "utf-8")
    ) as FbankParityFixture;

    const waveform = Float32Array.from(fixture.waveform);
    const cmvn = parseCmvnJson({ cmvn: fixture.cmvn });

    const fbankRes = computeKaldiFbank(waveform);
    expect([fbankRes.numFrames, fbankRes.numMels]).toEqual(fixture.fbank_shape);

    let maxFbankDiff = 0;
    for (let t = 0; t < fbankRes.numFrames; t++) {
      for (let m = 0; m < fbankRes.numMels; m++) {
        const diff = Math.abs(
          fbankRes.data[t * fbankRes.numMels + m] - fixture.fbank[t][m]
        );
        if (diff > maxFbankDiff) maxFbankDiff = diff;
      }
    }
    expect(maxFbankDiff).toBeLessThan(1e-3);

    const frontendRes = extractSenseVoiceFrontend(waveform, cmvn);
    expect([frontendRes.numFrames, frontendRes.featDim]).toEqual(
      fixture.expected_shape
    );

    let maxFrontendDiff = 0;
    for (let t = 0; t < frontendRes.numFrames; t++) {
      for (let d = 0; d < frontendRes.featDim; d++) {
        const diff = Math.abs(
          frontendRes.feats[t * frontendRes.featDim + d] - fixture.expected[t][d]
        );
        if (diff > maxFrontendDiff) maxFrontendDiff = diff;
      }
    }
    expect(maxFrontendDiff).toBeLessThan(1e-3);
  });

  it("matches Python 4Hz 8-dim acoustic boundary features on tests/fixtures/v2_parity.json", () => {
    const fixturePath = path.resolve(__dirname, "fixtures/v2_parity.json");
    expect(fs.existsSync(fixturePath)).toBe(true);
    const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf-8")) as {
      waveform: number[];
      acoustic_4hz: number[][];
    };

    const wav = Float32Array.from(fixture.waveform);
    const fb = computeKaldiFbank(wav);
    const totalBins = fixture.acoustic_4hz.length;
    const outAc = new Float32Array(totalBins * ACOUSTIC_FEAT_DIM);
    const outCnt = new Float32Array(totalBins);

    computeAcousticBoundaryFeaturesSlice(
      wav,
      fb.data,
      fb.numFrames,
      0.0,
      0.0,
      1.0,
      outAc,
      outCnt,
      totalBins,
      0.25,
      0
    );

    let maxDiff = 0;
    for (let b = 0; b < totalBins; b++) {
      expect(outCnt[b]).toBe(1.0);
      for (let d = 0; d < ACOUSTIC_FEAT_DIM; d++) {
        const diff = Math.abs(outAc[b * ACOUSTIC_FEAT_DIM + d] - fixture.acoustic_4hz[b][d]);
        if (diff > maxDiff) maxDiff = diff;
      }
    }
    expect(maxDiff).toBeLessThan(1e-4);
  });
});
