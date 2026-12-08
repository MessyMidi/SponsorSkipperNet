/**
 * Chrome MV3 Offscreen Document entry point.
 *
 * Delegates all ONNX audio encoding / SponsorSkipperNet head prediction messages
 * to the shared local inference engine (`./engine`).
 */

import { dispatchInferenceMessage, type OffscreenMessage } from "./engine";

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (
    !message ||
    typeof message !== "object" ||
    (message as { target?: unknown }).target !== "offscreen"
  ) {
    return false;
  }

  dispatchInferenceMessage(message as OffscreenMessage)
    .then((response) => sendResponse(response))
    .catch((err) => {
      const errorMsg = err instanceof Error ? err.message : String(err);
      sendResponse({ ok: false, error: errorMsg });
    });

  return true;
});
