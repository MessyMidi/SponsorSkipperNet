/** Chrome MV3 offscreen document. The Worker owns inference and its caches. */
import { decodeEncodedAudioToMono16k } from "./audio";
import { setBatteryPause, setBatteryPauseNotifier } from "./battery-pause";
import type { OffscreenMessage } from "./engine";
import type { DecodeResult, WorkerInput, WorkerOutput } from "./worker-messages";

const pending = new Map<number, {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
}>();
let worker: Worker | null = null;
let nextId = 0;
let pausedOnBattery = false;

setBatteryPauseNotifier((paused) => {
  pausedOnBattery = paused;
  worker?.postMessage({ kind: "battery", paused } satisfies WorkerInput);
  return chrome.runtime.sendMessage({ type: "BATTERY_PAUSE_CHANGED", paused });
});

async function decodeWorkerAudio(audioBase64: string, port: MessagePort): Promise<void> {
  try {
    const audio = await decodeEncodedAudioToMono16k(audioBase64);
    port.postMessage({ audio } satisfies DecodeResult, [audio.buffer as ArrayBuffer]);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    port.postMessage({ error: message } satisfies DecodeResult);
  } finally {
    port.close();
  }
}

function ensureWorker(): Worker {
  if (worker) return worker;

  const next = new Worker(chrome.runtime.getURL("inference-worker.js"), { type: "module" });
  next.addEventListener("message", ({ data }: MessageEvent<WorkerOutput>) => {
    if (data.kind === "decode-audio") {
      void decodeWorkerAudio(data.audioBase64, data.port);
      return;
    }
    const request = pending.get(data.id);
    if (!request) return;
    pending.delete(data.id);
    if ("error" in data) request.reject(new Error(data.error));
    else request.resolve(data.value);
  });

  function handleWorkerFailure(error: Error): void {
    next.terminate();
    if (worker !== next) return;
    worker = null;
    for (const request of pending.values()) request.reject(error);
    pending.clear();
  }
  next.addEventListener("error", (event) => handleWorkerFailure(new Error(event.message || "Inference Worker failed")));
  next.addEventListener("messageerror", () => handleWorkerFailure(new Error("Invalid inference Worker message")));
  next.postMessage({ kind: "battery", paused: pausedOnBattery } satisfies WorkerInput);
  worker = next;
  return next;
}

async function dispatch(message: OffscreenMessage): Promise<unknown> {
  if (message.type === "SET_BATTERY_PAUSE") return setBatteryPause(message.enabled);
  const host = ensureWorker();
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    try {
      host.postMessage({ kind: "run", id, message } satisfies WorkerInput);
    } catch (error) {
      pending.delete(id);
      reject(error);
    }
  });
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message !== "object" || (message as { target?: unknown }).target !== "offscreen") {
    return false;
  }

  dispatch(message as OffscreenMessage)
    .then((response) => sendResponse(response))
    .catch((error: unknown) => {
      const errorMsg = error instanceof Error ? error.message : String(error);
      sendResponse({ ok: false, error: errorMsg });
    });

  return true;
});
