import { setBatteryPauseNotifier } from "../offscreen/battery-pause";
import {
  dispatchInferenceMessage,
  type OffscreenMessage,
  resetInferenceForPowerPreference,
} from "../offscreen/engine";
import type { RuntimeRequest } from "../shared/messages";
import type { InferenceBridge } from "./inference-bridge";

/**
 * Firefox MV3 Event Page bridge.
 *
 * Unlike Chrome MV3 Service Workers, Firefox MV3 background scripts run in a
 * DOM-capable Event Page with full OfflineAudioContext / WebGPU / WASM access,
 * so local ONNX inference executes directly in-process without chrome.offscreen.
 */
export function createFirefoxInlineBridge(): InferenceBridge {
  let active = false;

  return {
    async hasActiveHost(): Promise<boolean> {
      return active;
    },

    async forward<T>(message: RuntimeRequest): Promise<T> {
      active = true;
      return (await dispatchInferenceMessage(message as OffscreenMessage)) as T;
    },

    async recycleForPowerPreference(): Promise<void> {
      if (!active) return;
      await resetInferenceForPowerPreference();
    },

    isBatteryPauseSender(): boolean {
      return false;
    },

    setBatteryPauseCallback(cb: (paused: boolean) => void): void {
      setBatteryPauseNotifier((paused) => {
        cb(paused);
        return Promise.resolve({ ok: true });
      });
    },
  };
}
