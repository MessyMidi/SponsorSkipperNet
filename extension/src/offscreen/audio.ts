import { FBANK_SAMPLE_RATE } from "../core/fbank";
import { base64ToUint8Array, downmixToMono } from "../core/wav";

export function resampleLinear(
  input: Float32Array,
  fromRate: number,
  toRate: number
): Float32Array {
  if (input.length === 0 || fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const outLength = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLength);
  const maxIdx = input.length - 1;

  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio;
    const idx0 = Math.floor(srcPos);
    const idx1 = idx0 < maxIdx ? idx0 + 1 : maxIdx;
    const frac = srcPos - idx0;
    out[i] = input[idx0] * (1.0 - frac) + input[idx1] * frac;
  }
  return out;
}

export async function decodeEncodedAudioToMono16k(audioBase64: string): Promise<Float32Array> {
  const bytes = base64ToUint8Array(audioBase64);
  const arrayBuffer = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(arrayBuffer).set(bytes);

  const audioCtx = new OfflineAudioContext(1, 1, FBANK_SAMPLE_RATE);
  const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);

  const channels: Float32Array[] = [];
  for (let c = 0; c < audioBuffer.numberOfChannels; c++) {
    channels.push(audioBuffer.getChannelData(c));
  }
  let mono = downmixToMono(channels);

  if (audioBuffer.sampleRate !== FBANK_SAMPLE_RATE) {
    mono = resampleLinear(mono, audioBuffer.sampleRate, FBANK_SAMPLE_RATE);
  }
  return mono;
}
