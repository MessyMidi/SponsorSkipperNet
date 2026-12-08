import { afterEach, expect, it, vi } from "vitest";

vi.mock("../src/offscreen/engine", () => ({
  dispatchInferenceMessage: vi.fn(async () => ({ ok: true, source: "inline" })),
  resetInferenceForPowerPreference: vi.fn(),
}));

it("routes Firefox inference through a worker and relays the result", async () => {
  vi.resetModules();
  const listeners = new Map<string, (event: any) => void>();
  const postMessage = vi.fn((message: any) => {
    if (message.kind === "run" || message.kind === "reset") {
      queueMicrotask(() => listeners.get("message")?.({ data: { kind: "result", id: message.id, value: { ok: true, source: "worker" } } }));
    }
  });
  class FakeWorker {
    postMessage = postMessage;
    addEventListener(type: string, callback: (event: any) => void) { listeners.set(type, callback); }
    terminate() {}
  }
  vi.stubGlobal("Worker", FakeWorker);
  vi.stubGlobal("chrome", { runtime: { getURL: (path: string) => `moz-extension://test/${path}` } });
  const { createFirefoxInlineBridge } = await import("../src/background/bridge-firefox");
  const bridge = createFirefoxInlineBridge();
  await expect(bridge.forward({ type: "GET_MODEL_INFO" })).resolves.toEqual({ ok: true, source: "worker" });
  expect(postMessage).toHaveBeenCalledWith(expect.objectContaining({ kind: "run", message: { type: "GET_MODEL_INFO" } }));
  await bridge.recycleForPowerPreference();
  expect(postMessage).toHaveBeenCalledWith(expect.objectContaining({ kind: "reset" }));
});

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });
