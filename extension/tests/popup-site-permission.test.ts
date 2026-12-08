// @vitest-environment happy-dom
import { readFileSync } from "node:fs";
import { afterEach, expect, it, vi } from "vitest";
import { DEFAULT_SETTINGS } from "../src/shared/categories";

const storage = vi.hoisted(() => ({
  loadSettings: vi.fn(),
  saveSettings: vi.fn(),
}));

vi.mock("../src/shared/storage", async (importOriginal) => ({
  ...await importOriginal<typeof import("../src/shared/storage")>(),
  ...storage,
}));

const markup = readFileSync("public/popup.html", "utf8").replace(/<script[^>]*>[^<]*<\/script>/gi, "");

async function openSiteConfirmation(extensionScheme: string, alreadyGranted: boolean) {
  vi.resetModules();
  storage.loadSettings.mockResolvedValue(DEFAULT_SETTINGS);
  storage.saveSettings.mockResolvedValue({ ...DEFAULT_SETTINGS, enabledSites: ["video.example.net"] });

  const contains = vi.fn(async () => alreadyGranted);
  let resolvePermission!: (allowed: boolean) => void;
  const request = vi.fn(() => new Promise<boolean>((resolve) => {
    resolvePermission = resolve;
  }));
  const close = vi.spyOn(window, "close").mockImplementation(() => {});
  vi.stubGlobal("chrome", {
    runtime: {
      getURL: (path: string) => extensionScheme + "://test/" + path,
      sendMessage: vi.fn((_message, respond: (result: null) => void) => respond(null)),
    },
    tabs: {
      query: vi.fn(async () => [{ id: 1, url: "https://video.example.net/watch" }]),
      sendMessage: vi.fn((_tabId, _message, respond: () => void) => respond()),
    },
    permissions: { request, contains },
  });
  document.body.innerHTML = markup.match(/<body[^>]*>([\s\S]*)<\/body>/i)![1];

  await import("../src/popup/index");
  const enableSite = document.querySelector<HTMLButtonElement>("#btn-enable-site")!;
  await vi.waitFor(() => {
    expect(document.querySelector("#site-disabled-card")?.classList.contains("hidden")).toBe(false);
  });
  enableSite.click();
  const modal = document.querySelector("#site-confirm-modal")!;
  await vi.waitFor(() => expect(modal.classList.contains("hidden")).toBe(false));

  document.querySelector<HTMLButtonElement>("#btn-confirm-enable")!.click();
  return { contains, request, resolvePermission, close, modal };
}

afterEach(() => {
  window.dispatchEvent(new Event("unload"));
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  storage.saveSettings.mockClear();
  document.body.replaceChildren();
});

it("requests permission during the click and closes the Firefox popup while the decision is pending", async () => {
  const { request, resolvePermission, close, modal } = await openSiteConfirmation("moz-extension", false);

  expect(request).toHaveBeenCalledExactlyOnceWith({
    origins: ["http://video.example.net/*", "https://video.example.net/*"],
  });
  await vi.waitFor(() => expect(close).toHaveBeenCalledOnce());
  expect(modal.classList.contains("hidden")).toBe(false);
  expect(storage.saveSettings).not.toHaveBeenCalled();

  resolvePermission(false);
  await vi.waitFor(() => {
    expect(document.querySelector<HTMLButtonElement>("#btn-enable-site")?.disabled).toBe(false);
  });
  expect(modal.classList.contains("hidden")).toBe(true);
  expect(storage.saveSettings).not.toHaveBeenCalled();
});

it.each([
  ["moz-extension", true],
  ["chrome-extension", false],
])("keeps the %s popup open when Firefox has no permission prompt to uncover", async (scheme, alreadyGranted) => {
  const { resolvePermission, close } = await openSiteConfirmation(scheme, alreadyGranted);
  resolvePermission(true);
  await vi.waitFor(() => expect(storage.saveSettings).toHaveBeenCalledExactlyOnceWith({
    enabledSites: ["video.example.net"],
  }));
  expect(close).not.toHaveBeenCalled();
});
