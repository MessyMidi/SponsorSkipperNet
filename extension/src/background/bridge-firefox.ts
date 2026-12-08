import { setBatteryPause, setBatteryPauseNotifier } from "../offscreen/battery-pause";
import { decodeEncodedAudioToMono16k } from "../offscreen/audio";
import type { DecodeResult, WorkerInput, WorkerOutput } from "../offscreen/worker-messages";
import type { OffscreenMessage } from "../offscreen/engine";
import type { RuntimeRequest } from "../shared/messages";
import type { InferenceBridge } from "./inference-bridge";

/** Firefox Event Page hosts audio decoding; inference runs in a dedicated Worker. */
export function createFirefoxInlineBridge(): InferenceBridge {
  let worker: Worker | null = null;
  let active = false;
  let pausedOnBattery = false;
  let nextId = 0;
  let onBatteryPause: ((paused: boolean) => void) | undefined;
  const pending = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>();

  setBatteryPauseNotifier(async (paused) => {
    pausedOnBattery = paused;
    worker?.postMessage({ kind: "battery", paused } satisfies WorkerInput);
    onBatteryPause?.(paused);
    return { ok: true };
  });

  async function decodeAudio(audioBase64: string, port: MessagePort): Promise<void> {
    try {
      const audio = await decodeEncodedAudioToMono16k(audioBase64);
      port.postMessage({ audio } satisfies DecodeResult, [audio.buffer as ArrayBuffer]);
    } catch (error) {
      port.postMessage({ error: error instanceof Error ? error.message : String(error) } satisfies DecodeResult);
    } finally {
      port.close();
    }
  }

  function ensureWorker(): Worker {
    if (worker) return worker;
    const next = new Worker(chrome.runtime.getURL("inference-worker.js"), { type: "module" });
    next.addEventListener("message", ({ data }: MessageEvent<WorkerOutput>) => {
      if (data.kind === "decode-audio") {
        void decodeAudio(data.audioBase64, data.port);
        return;
      }
      const request = pending.get(data.id);
      if (!request) return;
      pending.delete(data.id);
      if ("error" in data) request.reject(new Error(data.error));
      else request.resolve(data.value);
    });
    const fail = (error: Error): void => {
      next.terminate();
      if (worker !== next) return;
      worker = null;
      for (const request of pending.values()) request.reject(error);
      pending.clear();
    };
    next.addEventListener("error", (event) => fail(new Error(event.message || "Inference Worker failed")));
    next.addEventListener("messageerror", () => fail(new Error("Invalid inference Worker message")));
    next.postMessage({ kind: "battery", paused: pausedOnBattery } satisfies WorkerInput);
    worker = next;
    return next;
  }

  function send(message: Omit<Extract<WorkerInput, { kind: "run" }>, "id"> | { kind: "reset" }): Promise<unknown> {
    const host = ensureWorker();
    const id = ++nextId;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      try { host.postMessage({ ...message, id } satisfies WorkerInput); }
      catch (error) { pending.delete(id); reject(error); }
    });
  }

  return {
    async hasActiveHost(): Promise<boolean> { return active; },
    async forward<T>(message: RuntimeRequest): Promise<T> {
      active = true;
      if (message.type === "SET_BATTERY_PAUSE") return (await setBatteryPause(message.enabled)) as T;
      return (await send({ kind: "run", message: message as OffscreenMessage })) as T;
    },
    async recycleForPowerPreference(): Promise<void> {
      if (worker) await send({ kind: "reset" });
    },
    isBatteryPauseSender(): boolean { return false; },
    setBatteryPauseCallback(cb): void { onBatteryPause = cb; },
  };
}
