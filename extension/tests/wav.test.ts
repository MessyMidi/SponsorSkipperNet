import { describe, expect, it } from "vitest";
import {
  ASR_SAMPLE_RATE,
  base64ToFloat32Array,
  base64ToUint8Array,
  downmixToMono,
  encodeMonoWav16,
  findVadChunkBoundaries,
  float32ArrayToBase64,
  sliceFmp4ForDecoding,
  uint8ArrayToBase64,
} from "../src/core/wav";

describe("wav & VAD audio utilities", () => {
  it("encodes valid 16kHz 16-bit mono RIFF WAVE headers and payload", () => {
    const pcm = new Float32Array(ASR_SAMPLE_RATE);
    pcm[0] = 0.5;
    pcm[1] = -0.5;
    const wav = encodeMonoWav16(pcm, ASR_SAMPLE_RATE);

    expect(wav.byteLength).toBe(44 + ASR_SAMPLE_RATE * 2);
    const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
    expect(String.fromCharCode(wav[0], wav[1], wav[2], wav[3])).toBe("RIFF");
    expect(String.fromCharCode(wav[8], wav[9], wav[10], wav[11])).toBe("WAVE");
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getInt16(44, true)).toBeCloseTo(16384, -1);
    expect(view.getInt16(46, true)).toBeCloseTo(-16384, -1);
  });

  it("downmixes stereo channels cleanly", () => {
    const left = new Float32Array([1, 0, -1]);
    const right = new Float32Array([0, 1, -1]);
    const mono = downmixToMono([left, right]);
    expect(Array.from(mono)).toEqual([0.5, 0.5, -1]);
  });

  it("splits audio at silence valley near target duration and stays under 110s cap", () => {
    const sampleRate = 1000;
    const totalSec = 50;
    const pcm = new Float32Array(totalSec * sampleRate);

    for (let i = 0; i < pcm.length; i++) {
      const sec = i / sampleRate;
      const inGap = (sec >= 18 && sec < 19) || (sec >= 36 && sec < 37);
      pcm[i] = inGap ? 0 : 0.25 * Math.sin((2 * Math.PI * 220 * i) / sampleRate);
    }

    const chunks = findVadChunkBoundaries(pcm, sampleRate, {
      targetSec: 20,
      minSec: 12,
      maxSec: 28,
    });

    expect(chunks.length).toBeGreaterThanOrEqual(2);
    expect(chunks[0].endSec).toBeGreaterThanOrEqual(17.9);
    expect(chunks[0].endSec).toBeLessThanOrEqual(19.2);
    expect(chunks[chunks.length - 1].endSec).toBe(totalSec);
    for (const c of chunks) {
      expect(c.endSec - c.startSec).toBeLessThanOrEqual(110);
      expect(c.isSilent).toBe(false);
    }
  });

  it("round-trips Base64 binary and Float32Array PCM encoding", () => {
    const bytes = new Uint8Array([0, 1, 2, 127, 128, 254, 255]);
    const b64 = uint8ArrayToBase64(bytes);
    expect(Array.from(base64ToUint8Array(b64))).toEqual(Array.from(bytes));

    const pcm = new Float32Array([-0.75, -0.125, 0, 0.25, 0.999]);
    const pcmB64 = float32ArrayToBase64(pcm);
    const decoded = base64ToFloat32Array(pcmB64);
    expect(decoded.length).toBe(pcm.length);
    for (let i = 0; i < pcm.length; i++) {
      expect(decoded[i]).toBeCloseTo(pcm[i], 6);
    }
  });

  it("slices synthetic fMP4 with 1-fragment overlap context while preserving exact keep bounds", () => {
    function makeBox(type: string, payload: Uint8Array): Uint8Array {
      const out = new Uint8Array(8 + payload.length);
      const view = new DataView(out.buffer);
      view.setUint32(0, out.length, false);
      for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
      out.set(payload, 8);
      return out;
    }
    const mdhdPayload = new Uint8Array(24);
    new DataView(mdhdPayload.buffer).setUint32(12, 1000, false);
    const moov = makeBox("moov", makeBox("trak", makeBox("mdia", makeBox("mdhd", mdhdPayload))));
    const ftyp = makeBox("ftyp", new Uint8Array(8));

    const parts: Uint8Array[] = [ftyp, moov];
    for (const sec of [0, 35, 70, 105]) {
      const tfdtPayload = new Uint8Array(8);
      new DataView(tfdtPayload.buffer).setUint32(4, sec * 1000, false);
      parts.push(makeBox("moof", makeBox("traf", makeBox("tfdt", tfdtPayload))));
      parts.push(makeBox("mdat", new Uint8Array(16)));
    }
    const total = parts.reduce((acc, p) => acc + p.length, 0);
    const buf = new Uint8Array(total);
    let pos = 0;
    for (const p of parts) {
      buf.set(p, pos);
      pos += p.length;
    }

    const batches = sliceFmp4ForDecoding(buf.buffer, 60, 1);
    expect(batches.length).toBe(2);
    expect(batches[0].decodeStartSec).toBe(0);
    expect(batches[0].keepStartSec).toBe(0);
    expect(batches[0].keepEndSec).toBe(70);
    expect(batches[1].decodeStartSec).toBe(35);
    expect(batches[1].keepStartSec).toBe(70);
    expect(batches[1].keepEndSec).toBe(Infinity);
  });
});
