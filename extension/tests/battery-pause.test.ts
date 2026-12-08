import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BATTERY_PAUSE_MESSAGE } from "../src/shared/messages";

class MockBattery extends EventTarget {
  charging = true;

  setCharging(charging: boolean): void {
    this.charging = charging;
    this.dispatchEvent(new Event("chargingchange"));
  }
}

describe("the offscreen battery monitor", () => {
  const sendMessage = vi.fn(async () => ({ ok: true }));

  beforeEach(() => {
    vi.resetModules();
    sendMessage.mockClear();
    vi.stubGlobal("chrome", { runtime: { sendMessage } });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("does not read battery status when the setting is off", async () => {
    const getBattery = vi.fn(async () => new MockBattery());
    vi.stubGlobal("navigator", { getBattery });
    const { getBatteryWorkSignal, setBatteryPause } = await import("../src/offscreen/battery-pause");

    await setBatteryPause(false);

    expect(getBattery).not.toHaveBeenCalled();
    expect(getBatteryWorkSignal().aborted).toBe(false);
  });

  it("pauses immediately if enabled while already on battery power", async () => {
    const battery = new MockBattery();
    battery.setCharging(false);
    vi.stubGlobal("navigator", { getBattery: async () => battery });
    const { getBatteryWorkSignal, setBatteryPause } = await import("../src/offscreen/battery-pause");
    const runningWork = getBatteryWorkSignal();

    await setBatteryPause(true);
    expect(runningWork.aborted).toBe(true);
    expect(sendMessage).toHaveBeenLastCalledWith({ type: "BATTERY_PAUSE_CHANGED", paused: true });

    await setBatteryPause(false);
    expect(getBatteryWorkSignal().aborted).toBe(false);
    sendMessage.mockClear();
    battery.setCharging(true);
    expect(sendMessage).not.toHaveBeenCalled();
  });

  it("aborts queued work on unplug and leaves it cancelled after reconnecting", async () => {
    const battery = new MockBattery();
    vi.stubGlobal("navigator", { getBattery: async () => battery });
    const { checkBatteryPause, getBatteryWorkSignal, setBatteryPause } = await import(
      "../src/offscreen/battery-pause"
    );
    await setBatteryPause(true);
    const runningWork = getBatteryWorkSignal();
    const checkpoint = checkBatteryPause(runningWork);

    battery.setCharging(false);
    battery.setCharging(true);

    await expect(checkpoint).rejects.toThrow(BATTERY_PAUSE_MESSAGE);
    await expect(checkBatteryPause(getBatteryWorkSignal())).resolves.toBeUndefined();
    expect(sendMessage).toHaveBeenLastCalledWith({ type: "BATTERY_PAUSE_CHANGED", paused: false });
  });

  it("keeps work cancelled after the worker receives a pause and resume", async () => {
    const { checkBatteryPause, getBatteryWorkSignal, setWorkerBatteryPause } = await import(
      "../src/offscreen/battery-pause"
    );
    setWorkerBatteryPause(false);
    const runningWork = getBatteryWorkSignal();
    const checkpoint = checkBatteryPause(runningWork);
    setWorkerBatteryPause(true);
    setWorkerBatteryPause(false);

    await expect(checkpoint).rejects.toThrow(BATTERY_PAUSE_MESSAGE);
    await expect(checkBatteryPause(getBatteryWorkSignal())).resolves.toBeUndefined();
    expect(sendMessage).not.toHaveBeenCalled();
  });

  it.each([
    {},
    { getBattery: () => Promise.reject(new Error("Battery API unavailable")) },
  ])("keeps scanning if battery state is unavailable", async (batteryNavigator) => {
    vi.stubGlobal("navigator", batteryNavigator);
    const { getBatteryWorkSignal, setBatteryPause } = await import("../src/offscreen/battery-pause");

    await setBatteryPause(true);

    expect(getBatteryWorkSignal().aborted).toBe(false);
    expect(sendMessage).toHaveBeenLastCalledWith({ type: "BATTERY_PAUSE_CHANGED", paused: false });
  });
});
