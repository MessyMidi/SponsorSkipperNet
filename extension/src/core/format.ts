export function formatTimeMMSS(seconds: number): string {
  const s = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(sec).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

export function formatElapsedDuration(ms: number): string {
  const safe = Math.max(0, Number.isFinite(ms) ? ms : 0);
  if (safe < 1000) return `${Math.round(safe)}ms`;
  const totalSec = safe / 1000;
  if (totalSec < 60) {
    return `${totalSec.toFixed(1).replace(/\.0$/, "")}s`;
  }
  const wholeSec = Math.round(totalSec);
  const hours = Math.floor(wholeSec / 3600);
  const mins = Math.floor((wholeSec % 3600) / 60);
  const secs = wholeSec % 60;
  if (hours > 0) {
    return mins > 0 ? `${hours}h ${mins}m` : `${hours}h`;
  }
  return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
}

export function formatAudioDuration(totalSec: number): string {
  const s = Math.max(0, Number.isFinite(totalSec) ? totalSec : 0);
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${(s / 60).toFixed(1).replace(/\.0$/, "")}m`;
  return `${(s / 3600).toFixed(1).replace(/\.0$/, "")}h`;
}
