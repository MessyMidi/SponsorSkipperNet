# Privacy Policy — SponsorSkipperNet

**Effective Date:** December 6, 2026  
**Repository:** https://github.com/std-microblock/SponsorSkipperNet  
**Contact / Issues:** https://github.com/std-microblock/SponsorSkipperNet/issues

## Summary

SponsorSkipperNet is a **100% local, offline-inference** browser extension. All audio analysis and sponsor segment detection happen entirely on your device using bundled ONNX models (WebGPU / WebAssembly).

**We do not collect, transmit, store on external servers, or sell any personal data, browsing history, audio, or video content.**

---

## 1. Data We Do Not Collect

SponsorSkipperNet does **not** collect, log, or send to any developer-controlled or third-party server:

- Personally identifiable information (name, email, account IDs, IP addresses)
- Browsing history, visited URLs, or watch history
- Audio, video frames, transcripts, or detected sponsor segments
- Analytics, telemetry, crash reports, or advertising identifiers

There is no backend API, no crowdsourced database lookup, and no tracking SDK in this extension.

---

## 2. Local Data Stored in Your Browser

To function smoothly, SponsorSkipperNet stores the following data **strictly locally** inside your browser profile:

| Storage Area | What Is Stored | Purpose |
| :--- | :--- | :--- |
| `chrome.storage.sync` | User preferences (skip rules per category, confidence thresholds, inference backend preference, custom enabled hostnames) | Persist your settings across sessions (and across signed-in browser profiles if browser sync is enabled) |
| `chrome.storage.local` | Per-video detected segment cache (keyed by media identifier, with configurable TTL) and aggregate local skip statistics (videos scanned, segments found, time saved) | Avoid re-scanning the same video and display local stats in the popup |
| `IndexedDB` | Optional user-imported local `.onnx` detection head weights (only if you manually import a custom model file from your disk) | Load your locally selected ONNX head in the offscreen inference engine |

You can clear the segment cache, reset statistics, remove custom sites, or reset any imported `.onnx` model at any time from the extension's **Settings** tab, or remove all data by uninstalling the extension.

---

## 3. Network Access Explanation

SponsorSkipperNet never phones home to any developer server. When enabled on a video page (YouTube by default, or other sites you explicitly opt into), the extension may fetch audio segments directly from the **same media stream URLs already served to your browser by that website** (e.g., `googlevideo.com` on YouTube) solely to decode audio locally ahead of playback. Those audio bytes are processed in memory on your device and immediately discarded after feature extraction.

---

## 4. Permissions

- **`storage`**: Persist settings, local segment cache, and local usage statistics.
- **`activeTab`**: Read the active tab's hostname and status when you open the popup.
- **`offscreen`**: Run local ONNX Runtime (WebGPU / WebAssembly) inference in an offscreen document.
- **`scripting`**: Dynamically register and inject content scripts only for additional websites you explicitly enable.
- **`host_permissions` (`*://*.youtube.com/*`, `*://*.googlevideo.com/*`)**: Detect players, overlay segment markers on the YouTube progress bar, and prefetch audio streams locally on YouTube.
- **`optional_host_permissions` (`http://*/*`, `https://*/*`)**: Requested on demand only when you explicitly choose to enable SponsorSkipperNet on another website.

---

## 5. Open Source & Transparency

SponsorSkipperNet is open-source software licensed under the [MIT License](LICENSE). You can inspect the complete source code and build instructions in the repository above.

---

## 6. Changes to This Policy

If this privacy policy changes in a future release, the updated version will be published in this file with a revised effective date.

---

## 隐私政策摘要（简体中文）

SponsorSkipperNet 是一款**纯本地离线推理**的浏览器扩展。所有音频识别与赞助片段检测均在你的设备本地通过内置 ONNX 模型（WebGPU / WASM）完成：

- **零数据收集**：不收集、不上传任何音频、视频内容、浏览记录、个人信息或遥测统计。
- **仅本地存储**：你的偏好设置、手动启用的网站白名单、视频片段缓存、跳过统计和可选导入的本地 `.onnx` 模型均仅保存在浏览器本地，可随时在“设置”中一键清除。
- **无外部服务器**：除本地预取当前正在播放视频的音频流用于离线推理外，不向任何开发者或第三方服务器发送网络请求。
