/**
 * Strategy C: Live HTML5 `<video>` / `<audio>` Non-Destructive Audio Capture Fallback.
 *
 * When a media stream is opaque, DRM-protected against range prefetching, or delivered over
 * an unparseable transport, this module taps the playing `HTMLMediaElement` via a transparent
 * `AudioContext.createMediaElementSource` -> `audioCtx.destination` graph so user playback is
 * completely unaffected, while downsampling live mono audio to 16 kHz Float32 PCM windows
 * for the local ONNX pipeline.
 */

export const LIVE_TARGET_SAMPLE_RATE = 16000;

export interface LivePcmWindow {
  pcm16k: Float32Array;
  startSec: number;
  endSec: number;
  sampleRate: number;
}

export interface LiveAudioCaptureOptions {
  /** Emit a PCM batch every `emitWindowSec` seconds of captured audio (default 12s). */
  emitWindowSec?: number;
  /** Retain `overlapSec` seconds of preceding PCM context at batch start (default 2s). */
  overlapSec?: number;
  onPcmWindow: (window: LivePcmWindow) => void;
  onError?: (err: Error) => void;
}

interface AttachedMediaGraph {
  ctx: AudioContext;
  source: MediaElementAudioSourceNode;
}

// Each HTMLMediaElement can only be bound to createMediaElementSource() once in its lifetime.
const attachedGraphs = new WeakMap<HTMLMediaElement, AttachedMediaGraph>();

const INLINE_WORKLET_CODE = `
class SponsorSkipperNetPcmTapProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch0 = input[0];
    if (!ch0 || ch0.length === 0) return true;
    const len = ch0.length;
    const mono = new Float32Array(len);
    if (input.length === 1) {
      mono.set(ch0);
    } else {
      const scale = 1 / input.length;
      for (let i = 0; i < len; i++) {
        let sum = 0;
        for (let c = 0; c < input.length; c++) {
          sum += input[c][i] || 0;
        }
        mono[i] = sum * scale;
      }
    }
    this.port.postMessage(mono, [mono.buffer]);
    return true;
  }
}
registerProcessor("sponsor-skipper-net-pcm-tap", SponsorSkipperNetPcmTapProcessor);
`;

/**
 * Linearly resample a mono Float32 PCM block from `fromRate` Hz to `toRate` Hz.
 */
export function resampleMonoLinear(
  input: Float32Array,
  fromRate: number,
  toRate = LIVE_TARGET_SAMPLE_RATE
): Float32Array {
  if (input.length === 0 || fromRate === toRate || fromRate <= 0 || toRate <= 0) {
    return input;
  }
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

/**
 * Accumulates live 16 kHz mono PCM blocks and flushes contiguous timestamped windows
 * (automatically resetting on user seeks/discontinuities).
 */
export class LivePcmAccumulator {
  private readonly emitSamples: number;
  private readonly overlapSamples: number;
  private chunks: Float32Array[] = [];
  private bufferedSamples = 0;
  private windowStartSec: number | null = null;
  private lastEndSec: number | null = null;
  private tailOverlap: Float32Array = new Float32Array(0);
  private tailOverlapStartSec = 0;

  constructor(emitWindowSec = 12, overlapSec = 2, sampleRate = LIVE_TARGET_SAMPLE_RATE) {
    this.emitSamples = Math.max(sampleRate * 4, Math.round(emitWindowSec * sampleRate));
    this.overlapSamples = Math.max(0, Math.round(overlapSec * sampleRate));
  }

  public reset(): void {
    this.chunks = [];
    this.bufferedSamples = 0;
    this.windowStartSec = null;
    this.lastEndSec = null;
    this.tailOverlap = new Float32Array(0);
    this.tailOverlapStartSec = 0;
  }

  public push(
    pcm16k: Float32Array,
    mediaCurrentTimeSec: number
  ): LivePcmWindow | null {
    if (pcm16k.length === 0 || !Number.isFinite(mediaCurrentTimeSec)) return null;
    const blockDurSec = pcm16k.length / LIVE_TARGET_SAMPLE_RATE;
    const blockStartSec = Math.max(0, mediaCurrentTimeSec - blockDurSec);

    // Detect seek/jump discontinuity (> 1.5s gap or rewind)
    if (
      this.lastEndSec !== null &&
      Math.abs(blockStartSec - this.lastEndSec) > 1.5
    ) {
      this.reset();
    }

    if (this.windowStartSec === null) {
      this.windowStartSec = blockStartSec;
    }

    this.chunks.push(pcm16k);
    this.bufferedSamples += pcm16k.length;
    this.lastEndSec = blockStartSec + blockDurSec;

    if (this.bufferedSamples < this.emitSamples) {
      return null;
    }

    return this.flush();
  }

  public flush(): LivePcmWindow | null {
    if (this.bufferedSamples <= 0 || this.windowStartSec === null) return null;

    const useOverlap =
      this.tailOverlap.length > 0 &&
      Math.abs(
        this.tailOverlapStartSec +
          this.tailOverlap.length / LIVE_TARGET_SAMPLE_RATE -
          this.windowStartSec
      ) < 0.5;

    const prefixLen = useOverlap ? this.tailOverlap.length : 0;
    const merged = new Float32Array(prefixLen + this.bufferedSamples);
    if (useOverlap) {
      merged.set(this.tailOverlap, 0);
    }

    let pos = prefixLen;
    for (const c of this.chunks) {
      merged.set(c, pos);
      pos += c.length;
    }

    const startSec = useOverlap ? this.tailOverlapStartSec : this.windowStartSec;
    const endSec = startSec + merged.length / LIVE_TARGET_SAMPLE_RATE;

    // Save trailing overlap for seamless next window
    if (this.overlapSamples > 0 && merged.length > this.overlapSamples) {
      this.tailOverlap = merged.slice(merged.length - this.overlapSamples);
      this.tailOverlapStartSec = endSec - this.overlapSamples / LIVE_TARGET_SAMPLE_RATE;
    } else {
      this.tailOverlap = new Float32Array(0);
    }

    this.chunks = [];
    this.bufferedSamples = 0;
    this.windowStartSec = endSec;

    return {
      pcm16k: merged,
      startSec,
      endSec,
      sampleRate: LIVE_TARGET_SAMPLE_RATE,
    };
  }
}

export class LiveAudioCaptureSession {
  private readonly media: HTMLMediaElement;
  private readonly options: LiveAudioCaptureOptions;
  private readonly accumulator: LivePcmAccumulator;
  private graph: AttachedMediaGraph | null = null;
  private tapNode: AudioNode | null = null;
  private silentSink: GainNode | null = null;
  private workletBlobUrl: string | null = null;
  private stopped = false;

  private readonly onPlay = (): void => {
    if (this.graph && this.graph.ctx.state === "suspended") {
      void this.graph.ctx.resume().catch(() => undefined);
    }
  };

  private readonly onSeeked = (): void => {
    this.accumulator.reset();
  };

  constructor(media: HTMLMediaElement, options: LiveAudioCaptureOptions) {
    this.media = media;
    this.options = options;
    this.accumulator = new LivePcmAccumulator(
      options.emitWindowSec ?? 12,
      options.overlapSec ?? 2
    );
  }

  public async start(): Promise<void> {
    if (this.stopped) return;
    const AudioCtxCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtxCtor) {
      throw new Error("Web Audio API is unavailable in this browser context");
    }

    let graph = attachedGraphs.get(this.media);
    if (!graph) {
      const ctx = new AudioCtxCtor();
      const source = ctx.createMediaElementSource(this.media);
      // Always connect directly to speakers so audio playback is 100% preserved
      source.connect(ctx.destination);
      graph = { ctx, source };
      attachedGraphs.set(this.media, graph);
    }
    this.graph = graph;

    this.media.addEventListener("play", this.onPlay);
    this.media.addEventListener("seeked", this.onSeeked);
    if (!this.media.paused && graph.ctx.state === "suspended") {
      void graph.ctx.resume().catch(() => undefined);
    }

    const sampleRate = graph.ctx.sampleRate || 48000;

    // Prefer AudioWorkletNode; cleanly fall back to ScriptProcessorNode if CSP blocks blob worklets
    if (graph.ctx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
      try {
        const blob = new Blob([INLINE_WORKLET_CODE], { type: "application/javascript" });
        this.workletBlobUrl = URL.createObjectURL(blob);
        await graph.ctx.audioWorklet.addModule(this.workletBlobUrl);
        if (this.stopped) return;

        const workletNode = new AudioWorkletNode(graph.ctx, "sponsor-skipper-net-pcm-tap");
        workletNode.port.onmessage = (ev: MessageEvent<Float32Array>) => {
          this.handleMonoBlock(ev.data, sampleRate);
        };
        const muteGain = graph.ctx.createGain();
        muteGain.gain.value = 0;
        graph.source.connect(workletNode);
        workletNode.connect(muteGain);
        muteGain.connect(graph.ctx.destination);

        this.tapNode = workletNode;
        this.silentSink = muteGain;
        return;
      } catch {
        this.cleanupBlobUrl();
      }
    }

    // Fallback: ScriptProcessorNode (deprecated in spec but universally supported when blob CSP blocks worklets)
    if (typeof graph.ctx.createScriptProcessor === "function") {
      const proc = graph.ctx.createScriptProcessor(4096, 2, 1);
      proc.onaudioprocess = (ev: AudioProcessingEvent) => {
        if (this.stopped) return;
        const nCh = ev.inputBuffer.numberOfChannels;
        const len = ev.inputBuffer.length;
        const mono = new Float32Array(len);
        if (nCh === 1) {
          mono.set(ev.inputBuffer.getChannelData(0));
        } else if (nCh > 1) {
          const c0 = ev.inputBuffer.getChannelData(0);
          const c1 = ev.inputBuffer.getChannelData(1);
          for (let i = 0; i < len; i++) mono[i] = 0.5 * (c0[i] + c1[i]);
        }
        this.handleMonoBlock(mono, sampleRate);
      };
      const muteGain = graph.ctx.createGain();
      muteGain.gain.value = 0;
      graph.source.connect(proc);
      proc.connect(muteGain);
      muteGain.connect(graph.ctx.destination);

      this.tapNode = proc;
      this.silentSink = muteGain;
    } else {
      throw new Error("Neither AudioWorklet nor ScriptProcessorNode is available");
    }
  }

  public stop(): void {
    this.stopped = true;
    this.media.removeEventListener("play", this.onPlay);
    this.media.removeEventListener("seeked", this.onSeeked);
    if (this.tapNode) {
      try {
        this.graph?.source.disconnect(this.tapNode);
      } catch {
        // Ignore already disconnected
      }
      try {
        this.tapNode.disconnect();
      } catch {
        // Ignore
      }
      this.tapNode = null;
    }
    if (this.silentSink) {
      try {
        this.silentSink.disconnect();
      } catch {
        // Ignore
      }
      this.silentSink = null;
    }
    this.cleanupBlobUrl();
    this.accumulator.reset();
  }

  private cleanupBlobUrl(): void {
    if (this.workletBlobUrl) {
      URL.revokeObjectURL(this.workletBlobUrl);
      this.workletBlobUrl = null;
    }
  }

  private handleMonoBlock(mono: Float32Array, sourceRate: number): void {
    if (this.stopped || this.media.paused || this.media.seeking) return;
    // Skip purely silent frames (e.g. CORS-tainted zeroed media output)
    let energy = 0;
    for (let i = 0; i < mono.length; i += 16) {
      energy += mono[i] * mono[i];
    }
    if (energy < 1e-12) return;

    const pcm16k = resampleMonoLinear(mono, sourceRate, LIVE_TARGET_SAMPLE_RATE);
    const readyWindow = this.accumulator.push(pcm16k, this.media.currentTime);
    if (readyWindow) {
      try {
        this.options.onPcmWindow(readyWindow);
      } catch (err) {
        this.options.onError?.(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }
}
