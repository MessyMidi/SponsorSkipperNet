/**
 * Pure-TypeScript reproduction of FunASR's `WavFrontend` for SenseVoice-Small:
 *   1. Upscale float32 waveform [-1, 1] by 32768.0 (`upsacle_samples = True`)
 *   2. 80-bin Kaldi Fbank (`torchaudio.compliance.kaldi.fbank` parity):
 *      - fs = 16000, frame_length = 25ms (400), frame_shift = 10ms (160)
 *      - snip_edges = true, dither = 0.0, remove_dc_offset = true
 *      - preemphasis = 0.97, window = hamming (periodic=False), padded_fft = 512
 *      - use_power = true, low_freq = 20, high_freq = 8000, log(max(E, float32_eps))
 *   3. Low Frame Rate (LFR) stacking (`lfr_m = 7, lfr_n = 6`, left-pad 3 copies of frame 0,
 *      right-pad copies of last frame, output dim = 560, `T_lfr = ceil(T / 6)`)
 *   4. CMVN normalization (`(x + means) * vars`, matching FunASR `apply_cmvn`)
 */

export const FBANK_SAMPLE_RATE = 16000;
export const FBANK_NUM_MELS = 80;
export const FBANK_FRAME_LENGTH_SAMPLES = 400; // 25 ms @ 16 kHz
export const FBANK_FRAME_SHIFT_SAMPLES = 160; // 10 ms @ 16 kHz
export const FBANK_FFT_SIZE = 512; // next power of 2 >= 400
export const FBANK_LFR_M = 7;
export const FBANK_LFR_N = 6;
export const FBANK_LFR_FEAT_DIM = FBANK_NUM_MELS * FBANK_LFR_M; // 560
export const ACOUSTIC_FEAT_DIM = 8;

const FBANK_SHIFT_SEC = 0.01;
const FBANK_CENTER_OFFSET_SEC = 0.0125; // 25ms frame center

const UPSCALE_FACTOR = 32768.0; // 1 << 15 (FunASR upsacle_samples=True)
const PREEMPH_COEFF = 0.97;
const LOW_FREQ_HZ = 20.0;
const HIGH_FREQ_HZ = 8000.0; // Kaldi high_freq=0.0 -> Nyquist = fs/2
const FLOAT32_EPSILON = 1.1920928955078125e-7; // torch.finfo(torch.float32).eps

export interface CmvnStats {
  means: Float32Array;
  vars: Float32Array;
}

export interface FbankResult {
  data: Float32Array;
  numFrames: number;
  numMels: number;
}

export interface LfrResult {
  data: Float32Array;
  numFrames: number;
  featDim: number;
}

export interface SenseVoiceFrontendResult {
  feats: Float32Array;
  numFrames: number;
  featDim: number;
}

export interface SenseVoiceFrontendWithFbankResult extends SenseVoiceFrontendResult {
  fbankData: Float32Array;
  numFbankFrames: number;
}

/**
 * Parse `sensevoice_cmvn.json` exported by `training/src/export_onnx.py`
 * (`{ cmvn: [means[560], vars[560]] }`), also accepting `{ means: [...], vars: [...] }`.
 */
export function parseCmvnJson(raw: unknown): CmvnStats {
  if (!raw || typeof raw !== "object") {
    throw new Error("Invalid CMVN JSON: expected an object");
  }

  const obj = raw as Record<string, unknown>;
  let rawMeans: unknown;
  let rawVars: unknown;

  if (Array.isArray(obj.cmvn) && obj.cmvn.length >= 2) {
    rawMeans = obj.cmvn[0];
    rawVars = obj.cmvn[1];
  } else if (Array.isArray(obj.means) && Array.isArray(obj.vars)) {
    rawMeans = obj.means;
    rawVars = obj.vars;
  } else {
    throw new Error(
      "Invalid CMVN JSON: expected `cmvn: [means, vars]` or `{ means, vars }`"
    );
  }

  if (!Array.isArray(rawMeans) || !Array.isArray(rawVars)) {
    throw new Error("Invalid CMVN JSON: means and vars must be numeric arrays");
  }
  if (rawMeans.length === 0 || rawMeans.length !== rawVars.length) {
    throw new Error(
      `Invalid CMVN JSON: mismatched lengths (means=${rawMeans.length}, vars=${rawVars.length})`
    );
  }

  const dim = rawMeans.length;
  const means = new Float32Array(dim);
  const vars = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    const m = Number(rawMeans[i]);
    const v = Number(rawVars[i]);
    if (!Number.isFinite(m) || !Number.isFinite(v)) {
      throw new Error(`Invalid CMVN JSON: non-finite value at index ${i}`);
    }
    means[i] = m;
    vars[i] = v;
  }

  return { means, vars };
}

// --- Precomputed DSP Tables (lazy singleton) ---

interface SparseMelFilter {
  startBin: number;
  endBin: number; // exclusive
  weights: Float64Array;
}

interface FbankDspTables {
  hammingWindow: Float64Array;
  bitReverse: Uint16Array;
  stageCos: Float64Array[];
  stageSin: Float64Array[];
  melFilters: SparseMelFilter[];
}

let cachedTables: FbankDspTables | null = null;

function melScale(freqHz: number): number {
  return 1127.0 * Math.log(1.0 + freqHz / 700.0);
}

function getDspTables(): FbankDspTables {
  if (cachedTables) return cachedTables;

  // 1. Symmetric Hamming window (matches torch.hamming_window(400, periodic=False, alpha=0.54, beta=0.46))
  const hammingWindow = new Float64Array(FBANK_FRAME_LENGTH_SAMPLES);
  const denom = FBANK_FRAME_LENGTH_SAMPLES - 1;
  for (let n = 0; n < FBANK_FRAME_LENGTH_SAMPLES; n++) {
    hammingWindow[n] = 0.54 - 0.46 * Math.cos((2.0 * Math.PI * n) / denom);
  }

  // 2. Radix-2 DIT FFT tables for N = 512 (log2(512) = 9)
  const n = FBANK_FFT_SIZE;
  const bits = 9;
  const bitReverse = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let rev = 0;
    for (let b = 0; b < bits; b++) {
      rev = (rev << 1) | (x & 1);
      x >>= 1;
    }
    bitReverse[i] = rev;
  }

  const stageCos: Float64Array[] = [];
  const stageSin: Float64Array[] = [];
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const cosArr = new Float64Array(half);
    const sinArr = new Float64Array(half);
    const angleStep = (-2.0 * Math.PI) / len;
    for (let k = 0; k < half; k++) {
      const angle = angleStep * k;
      cosArr[k] = Math.cos(angle);
      sinArr[k] = Math.sin(angle);
    }
    stageCos.push(cosArr);
    stageSin.push(sinArr);
  }

  // 3. Kaldi triangular Mel filterbank (matches torchaudio.compliance.kaldi.get_mel_banks)
  // Note: Kaldi evaluates weights on bins k = 0 .. (FFT_SIZE / 2 - 1) = 0 .. 255; Nyquist bin 256 has weight 0.
  const numFftBins = FBANK_FFT_SIZE >> 1; // 256
  const fftBinWidth = FBANK_SAMPLE_RATE / FBANK_FFT_SIZE; // 31.25 Hz
  const melLow = melScale(LOW_FREQ_HZ);
  const melHigh = melScale(HIGH_FREQ_HZ);
  const melDelta = (melHigh - melLow) / (FBANK_NUM_MELS + 1);

  const fftMel = new Float64Array(numFftBins);
  for (let k = 0; k < numFftBins; k++) {
    fftMel[k] = melScale(k * fftBinWidth);
  }

  const melFilters: SparseMelFilter[] = new Array(FBANK_NUM_MELS);
  for (let b = 0; b < FBANK_NUM_MELS; b++) {
    const leftMel = melLow + b * melDelta;
    const centerMel = melLow + (b + 1) * melDelta;
    const rightMel = melLow + (b + 2) * melDelta;
    const upDenom = centerMel - leftMel;
    const downDenom = rightMel - centerMel;

    let startBin = numFftBins;
    let endBin = 0;
    const dense = new Float64Array(numFftBins);

    for (let k = 0; k < numFftBins; k++) {
      const m = fftMel[k];
      const upSlope = (m - leftMel) / upDenom;
      const downSlope = (rightMel - m) / downDenom;
      const w = Math.max(0.0, Math.min(upSlope, downSlope));
      if (w > 0.0) {
        dense[k] = w;
        if (k < startBin) startBin = k;
        if (k + 1 > endBin) endBin = k + 1;
      }
    }

    if (startBin >= endBin) {
      melFilters[b] = { startBin: 0, endBin: 0, weights: new Float64Array(0) };
    } else {
      melFilters[b] = {
        startBin,
        endBin,
        weights: dense.slice(startBin, endBin),
      };
    }
  }

  cachedTables = {
    hammingWindow,
    bitReverse,
    stageCos,
    stageSin,
    melFilters,
  };
  return cachedTables;
}

/**
 * In-place Radix-2 Cooley-Tukey forward FFT of length 512.
 */
function fft512InPlace(
  re: Float64Array,
  im: Float64Array,
  tables: FbankDspTables
): void {
  const n = FBANK_FFT_SIZE;
  const bitRev = tables.bitReverse;

  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (i < j) {
      const tmpRe = re[i];
      re[i] = re[j];
      re[j] = tmpRe;
      const tmpIm = im[i];
      im[i] = im[j];
      im[j] = tmpIm;
    }
  }

  let stageIdx = 0;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const cosArr = tables.stageCos[stageIdx];
    const sinArr = tables.stageSin[stageIdx];
    stageIdx++;

    for (let i = 0; i < n; i += len) {
      for (let j = 0; j < half; j++) {
        const idxA = i + j;
        const idxB = idxA + half;
        const wRe = cosArr[j];
        const wIm = sinArr[j];
        const bRe = re[idxB];
        const bIm = im[idxB];

        const tRe = wRe * bRe - wIm * bIm;
        const tIm = wRe * bIm + wIm * bRe;

        const aRe = re[idxA];
        const aIm = im[idxA];
        re[idxA] = aRe + tRe;
        im[idxA] = aIm + tIm;
        re[idxB] = aRe - tRe;
        im[idxB] = aIm - tIm;
      }
    }
  }
}

/**
 * Compute 80-bin Kaldi log Mel filterbank features matching FunASR `WavFrontend`
 * (`fs=16000, frame_length=25ms, frame_shift=10ms, hamming, dither=0, snip_edges=True, upsacle_samples=True`).
 *
 * Returns `numFrames = 0` when `waveform.length < 400`.
 */
export function computeKaldiFbank(waveform: Float32Array): FbankResult {
  const numSamples = waveform.length;
  if (numSamples < FBANK_FRAME_LENGTH_SAMPLES) {
    return {
      data: new Float32Array(0),
      numFrames: 0,
      numMels: FBANK_NUM_MELS,
    };
  }

  const tables = getDspTables();
  const numFrames =
    1 + Math.floor((numSamples - FBANK_FRAME_LENGTH_SAMPLES) / FBANK_FRAME_SHIFT_SAMPLES);
  const out = new Float32Array(numFrames * FBANK_NUM_MELS);

  const frameBuf = new Float64Array(FBANK_FRAME_LENGTH_SAMPLES);
  const fftRe = new Float64Array(FBANK_FFT_SIZE);
  const fftIm = new Float64Array(FBANK_FFT_SIZE);
  const powerSpec = new Float64Array(FBANK_FFT_SIZE >> 1); // k = 0 .. 255
  const hamming = tables.hammingWindow;
  const melFilters = tables.melFilters;

  for (let f = 0; f < numFrames; f++) {
    const startSample = f * FBANK_FRAME_SHIFT_SAMPLES;

    // 1. Copy & upscale by 32768.0, accumulate mean for remove_dc_offset
    let sum = 0.0;
    for (let i = 0; i < FBANK_FRAME_LENGTH_SAMPLES; i++) {
      const v = waveform[startSample + i] * UPSCALE_FACTOR;
      frameBuf[i] = v;
      sum += v;
    }
    const mean = sum / FBANK_FRAME_LENGTH_SAMPLES;

    // 2. Subtract DC offset
    for (let i = 0; i < FBANK_FRAME_LENGTH_SAMPLES; i++) {
      frameBuf[i] -= mean;
    }

    // 3. Pre-emphasis (in reverse order so frameBuf[i-1] is the un-preemphasized sample)
    for (let i = FBANK_FRAME_LENGTH_SAMPLES - 1; i >= 1; i--) {
      frameBuf[i] -= PREEMPH_COEFF * frameBuf[i - 1];
    }
    frameBuf[0] -= PREEMPH_COEFF * frameBuf[0];

    // 4. Apply Hamming window & zero-pad to 512
    for (let i = 0; i < FBANK_FRAME_LENGTH_SAMPLES; i++) {
      fftRe[i] = frameBuf[i] * hamming[i];
    }
    fftRe.fill(0.0, FBANK_FRAME_LENGTH_SAMPLES);
    fftIm.fill(0.0);

    // 5. 512-point real FFT & power spectrum (bins 0..255)
    fft512InPlace(fftRe, fftIm, tables);
    for (let k = 0; k < 256; k++) {
      const re = fftRe[k];
      const im = fftIm[k];
      powerSpec[k] = re * re + im * im;
    }

    // 6. Sparse triangular Mel filterbank projection + natural log floor
    const rowOffset = f * FBANK_NUM_MELS;
    for (let b = 0; b < FBANK_NUM_MELS; b++) {
      const filter = melFilters[b];
      const weights = filter.weights;
      const startBin = filter.startBin;
      const len = weights.length;
      let energy = 0.0;
      for (let j = 0; j < len; j++) {
        energy += powerSpec[startBin + j] * weights[j];
      }
      out[rowOffset + b] = Math.log(energy > FLOAT32_EPSILON ? energy : FLOAT32_EPSILON);
    }
  }

  return {
    data: out,
    numFrames,
    numMels: FBANK_NUM_MELS,
  };
}

/**
 * Apply FunASR Low Frame Rate (LFR) stacking (`apply_lfr` in `wav_frontend.py`).
 *
 * Left-pads `(lfrM - 1) // 2` copies of frame 0 and right-pads copies of the final frame
 * as needed so every one of the `T_lfr = ceil(numFrames / lfrN)` output frames has `lfrM` stacked frames.
 */
export function applyLfr(
  fbank: Float32Array,
  numFrames: number,
  numMels = FBANK_NUM_MELS,
  lfrM = FBANK_LFR_M,
  lfrN = FBANK_LFR_N
): LfrResult {
  const featDim = numMels * lfrM;
  if (numFrames <= 0 || fbank.length === 0) {
    return {
      data: new Float32Array(0),
      numFrames: 0,
      featDim,
    };
  }

  const outFrames = Math.ceil(numFrames / lfrN);
  const leftPad = Math.floor((lfrM - 1) / 2);
  const out = new Float32Array(outFrames * featDim);

  for (let t = 0; t < outFrames; t++) {
    const baseSrc = t * lfrN - leftPad;
    const dstFrameOffset = t * featDim;
    for (let m = 0; m < lfrM; m++) {
      let srcIdx = baseSrc + m;
      if (srcIdx < 0) srcIdx = 0;
      else if (srcIdx >= numFrames) srcIdx = numFrames - 1;

      const srcOffset = srcIdx * numMels;
      const dstOffset = dstFrameOffset + m * numMels;
      out.set(fbank.subarray(srcOffset, srcOffset + numMels), dstOffset);
    }
  }

  return {
    data: out,
    numFrames: outFrames,
    featDim,
  };
}

/**
 * Apply FunASR CMVN normalization: `out[t, d] = (lfr[t, d] + means[d]) * vars[d]`.
 * Pure function (does not mutate input `lfr`).
 */
export function applyCmvn(
  lfr: Float32Array,
  numFrames: number,
  featDim: number,
  cmvn: CmvnStats
): Float32Array {
  if (numFrames <= 0 || featDim <= 0) {
    return new Float32Array(0);
  }
  if (cmvn.means.length < featDim || cmvn.vars.length < featDim) {
    throw new Error(
      `CMVN dimension (${cmvn.means.length}) is smaller than feature dimension (${featDim})`
    );
  }

  const out = new Float32Array(numFrames * featDim);
  const means = cmvn.means;
  const vars = cmvn.vars;

  for (let t = 0; t < numFrames; t++) {
    const rowOffset = t * featDim;
    for (let d = 0; d < featDim; d++) {
      out[rowOffset + d] = (lfr[rowOffset + d] + means[d]) * vars[d];
    }
  }

  return out;
}

/**
 * Full SenseVoice `WavFrontend` pipeline returning both CMVN-normalized LFR features
 * AND the raw 80-mel Kaldi Fbank so acoustic boundary features incur zero extra FFTs.
 */
export function extractSenseVoiceFrontendWithFbank(
  waveform16k: Float32Array,
  cmvn: CmvnStats
): SenseVoiceFrontendWithFbankResult {
  const fbank = computeKaldiFbank(waveform16k);
  if (fbank.numFrames === 0) {
    return {
      feats: new Float32Array(0),
      numFrames: 0,
      featDim: FBANK_LFR_FEAT_DIM,
      fbankData: new Float32Array(0),
      numFbankFrames: 0,
    };
  }

  const lfr = applyLfr(
    fbank.data,
    fbank.numFrames,
    fbank.numMels,
    FBANK_LFR_M,
    FBANK_LFR_N
  );
  const feats = applyCmvn(lfr.data, lfr.numFrames, lfr.featDim, cmvn);

  return {
    feats,
    numFrames: lfr.numFrames,
    featDim: lfr.featDim,
    fbankData: fbank.data,
    numFbankFrames: fbank.numFrames,
  };
}

/**
 * Full SenseVoice `WavFrontend` pipeline on a 16kHz mono float32 waveform `[-1, 1]`:
 * Kaldi 80-mel Fbank -> LFR (m=7, n=6 -> 560-dim) -> CMVN.
 */
export function extractSenseVoiceFrontend(
  waveform16k: Float32Array,
  cmvn: CmvnStats
): SenseVoiceFrontendResult {
  const res = extractSenseVoiceFrontendWithFbank(waveform16k, cmvn);
  return {
    feats: res.feats,
    numFrames: res.numFrames,
    featDim: res.featDim,
  };
}

function clipRange(v: number, lo: number, hi: number): number {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

/**
 * 1:1 TypeScript port of `compute_acoustic_boundary_features_slice` in
 * `training/src/extract_features.py`. Computes 8 strictly local acoustic boundary
 * cues per `stepSec` bin (default 0.25s = 4.0 Hz) into `outAcoustic` (`[totalBins, 8]`).
 */
export function computeAcousticBoundaryFeaturesSlice(
  wavChunk: Float32Array,
  fbankChunk: Float32Array,
  numFbankFrames: number,
  chunkStartSec: number,
  keepStartSec: number,
  keepEndSec: number,
  outAcoustic: Float32Array,
  outCounts: Float32Array,
  totalBins: number,
  stepSec = 0.25,
  binOffset = 0
): void {
  if (totalBins <= 0 || wavChunk.length === 0) return;

  const bStart = Math.max(binOffset, Math.floor(keepStartSec / stepSec));
  const bEnd = Math.min(binOffset + totalBins, Math.ceil(keepEndSec / stepSec));
  const nSamples = wavChunk.length;
  const subRms = new Float64Array(10);
  const subLog = new Float64Array(10);
  const melMean = new Float64Array(FBANK_NUM_MELS);

  for (let b = bStart; b < bEnd; b++) {
    const localIdx = b - binOffset;
    if (localIdx < 0 || localIdx >= totalBins) continue;
    const binT0 = b * stepSec;
    const binT1 = (b + 1) * stepSec;
    const binMid = 0.5 * (binT0 + binT1);
    if (binMid < keepStartSec - 1e-6 || binMid >= keepEndSec + 1e-6) {
      continue;
    }

    const s0 = Math.max(0, Math.round((binT0 - chunkStartSec) * FBANK_SAMPLE_RATE));
    const s1 = Math.min(nSamples, Math.round((binT1 - chunkStartSec) * FBANK_SAMPLE_RATE));
    const winLen = s1 - s0;
    if (winLen <= 0) continue;

    // 1. RMS energy & ZCR
    let sumSqAll = 0.0;
    let zcCount = 0;
    let prevNonNeg = wavChunk[s0] >= 0.0;
    for (let i = s0; i < s1; i++) {
      const sample = wavChunk[i];
      sumSqAll += sample * sample;
      if (i > s0) {
        const curNonNeg = sample >= 0.0;
        if (curNonNeg !== prevNonNeg) {
          zcCount++;
        }
        prevNonNeg = curNonNeg;
      }
    }
    const rmsAll = Math.sqrt(sumSqAll / winLen);
    const ch0 = clipRange((Math.log10(rmsAll + 1e-5) + 2.5) / 2.0, -2.0, 2.0);

    // 2. 10 sub-frames for silence fraction & syllabic log-RMS std
    const subN = 10;
    const subLen = Math.max(1, Math.floor(winLen / subN));
    let actualSubs = 0;
    let silentSubs = 0;
    let sumSubLog = 0.0;
    for (let k = 0; k < subN; k++) {
      const a = k * subLen;
      if (a >= winLen) break;
      const bIdx = k === subN - 1 ? winLen : Math.min(winLen, a + subLen);
      let sSq = 0.0;
      for (let i = s0 + a; i < s0 + bIdx; i++) {
        const v = wavChunk[i];
        sSq += v * v;
      }
      const r = Math.sqrt(sSq / Math.max(1, bIdx - a));
      const lr = Math.log10(r + 1e-5);
      subRms[actualSubs] = r;
      subLog[actualSubs] = lr;
      if (r < 0.008) silentSubs++;
      sumSubLog += lr;
      actualSubs++;
    }
    const ch1 = actualSubs > 0 ? silentSubs / actualSubs : 1.0;
    let ch2 = 0.0;
    if (actualSubs > 1) {
      const meanLog = sumSubLog / actualSubs;
      let varLog = 0.0;
      for (let k = 0; k < actualSubs; k++) {
        const d = subLog[k] - meanLog;
        varLog += d * d;
      }
      ch2 = clipRange(Math.sqrt(varLog / actualSubs), 0.0, 2.0);
    }
    const zcr = winLen >= 2 ? zcCount / (winLen - 1) : 0.0;
    const ch3 = clipRange(zcr * 4.0, 0.0, 2.0);

    // 3. Raw 80-mel Kaldi Fbank cues inside [binT0, binT1)
    let ch4 = 0.0;
    let ch5 = 0.0;
    let ch6 = 0.0;
    let ch7 = 0.0;
    if (numFbankFrames > 0) {
      const relT0 = binT0 - chunkStartSec;
      const relT1 = binT1 - chunkStartSec;
      const f0 = Math.max(
        0,
        Math.ceil((relT0 - FBANK_CENTER_OFFSET_SEC - 1e-9) / FBANK_SHIFT_SEC)
      );
      const f1 = Math.min(
        numFbankFrames,
        Math.ceil((relT1 - FBANK_CENTER_OFFSET_SEC - 1e-9) / FBANK_SHIFT_SEC)
      );
      const nf = f1 - f0;
      if (nf > 0) {
        melMean.fill(0.0);
        for (let f = f0; f < f1; f++) {
          const off = f * FBANK_NUM_MELS;
          for (let m = 0; m < FBANK_NUM_MELS; m++) {
            melMean[m] += fbankChunk[off + m];
          }
        }
        const invNf = 1.0 / nf;
        let overall = 0.0;
        let lowSum = 0.0;
        let highSum = 0.0;
        for (let m = 0; m < FBANK_NUM_MELS; m++) {
          const v = melMean[m] * invNf;
          melMean[m] = v;
          overall += v;
          if (m < 20) lowSum += v;
          if (m >= 55) highSum += v;
        }
        overall /= FBANK_NUM_MELS;
        ch4 = clipRange((lowSum / 20.0 - overall) / 10.0, -2.0, 2.0);
        ch5 = clipRange((highSum / 25.0 - overall) / 10.0, -2.0, 2.0);

        if (nf >= 2) {
          let fluxSum = 0.0;
          for (let f = f0 + 1; f < f1; f++) {
            const curOff = f * FBANK_NUM_MELS;
            const prevOff = (f - 1) * FBANK_NUM_MELS;
            let dSq = 0.0;
            for (let m = 0; m < FBANK_NUM_MELS; m++) {
              const d = fbankChunk[curOff + m] - fbankChunk[prevOff + m];
              dSq += d * d;
            }
            fluxSum += Math.sqrt(dSq);
          }
          ch6 = clipRange(fluxSum / (nf - 1) / 30.0, 0.0, 2.5);
        }

        let melVar = 0.0;
        for (let m = 0; m < FBANK_NUM_MELS; m++) {
          const d = melMean[m] - overall;
          melVar += d * d;
        }
        ch7 = clipRange(Math.sqrt(melVar / FBANK_NUM_MELS) / 5.0, 0.0, 2.5);
      }
    }

    const dst = localIdx * ACOUSTIC_FEAT_DIM;
    outAcoustic[dst] = ch0;
    outAcoustic[dst + 1] = ch1;
    outAcoustic[dst + 2] = ch2;
    outAcoustic[dst + 3] = ch3;
    outAcoustic[dst + 4] = ch4;
    outAcoustic[dst + 5] = ch5;
    outAcoustic[dst + 6] = ch6;
    outAcoustic[dst + 7] = ch7;
    outCounts[localIdx] = 1.0;
  }
}
