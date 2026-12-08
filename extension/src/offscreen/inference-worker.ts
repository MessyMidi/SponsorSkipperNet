import { setWorkerBatteryPause } from "./battery-pause";
import { dispatchInferenceMessage, resetInferenceForPowerPreference, setInferenceAudioDecoder } from "./engine";
import type { DecodeResult, WorkerInput, WorkerOutput } from "./worker-messages";

const scope = self as unknown as Pick<Worker, "addEventListener" | "postMessage">;

// OfflineAudioContext is only available in the offscreen document.
setInferenceAudioDecoder((audioBase64) => new Promise((resolve, reject) => {
  const { port1, port2 } = new MessageChannel();
  port1.onmessage = ({ data }: MessageEvent<DecodeResult>) => {
    port1.close();
    if ("error" in data) reject(new Error(data.error));
    else resolve(data.audio);
  };
  port1.onmessageerror = () => {
    port1.close();
    reject(new Error("Invalid audio response from offscreen document"));
  };
  scope.postMessage({ kind: "decode-audio", audioBase64, port: port2 } satisfies WorkerOutput, [port2]);
}));

scope.addEventListener("message", ({ data }: MessageEvent<WorkerInput>) => {
  if (data.kind === "battery") {
    setWorkerBatteryPause(data.paused);
    return;
  }

  const { id } = data;
  const operation = data.kind === "reset"
    ? resetInferenceForPowerPreference()
    : dispatchInferenceMessage(data.message);
  operation
    .then((value) => scope.postMessage({ kind: "result", id, value } satisfies WorkerOutput))
    .catch((error: unknown) => {
      const message = error instanceof Error ? error.message : String(error);
      scope.postMessage({ kind: "result", id, error: message } satisfies WorkerOutput);
    });
});
