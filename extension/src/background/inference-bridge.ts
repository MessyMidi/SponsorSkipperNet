import type { RuntimeRequest } from "../shared/messages";

export interface InferenceBridge {
  forward<T>(message: RuntimeRequest): Promise<T>;
  hasActiveHost(): Promise<boolean>;
  recycleForPowerPreference(): Promise<void>;
  isBatteryPauseSender(sender: chrome.runtime.MessageSender): boolean;
  setBatteryPauseCallback?(cb: (paused: boolean) => void): void;
}
