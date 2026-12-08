import type { OffscreenMessage } from "./engine";

export type WorkerInput =
  | { kind: "run"; id: number; message: OffscreenMessage }
  | { kind: "battery"; paused: boolean }
  | { kind: "reset"; id: number };

export type WorkerOutput =
  | ({ kind: "result"; id: number } & ({ value: unknown } | { error: string }))
  | { kind: "decode-audio"; audioBase64: string; port: MessagePort };

export type DecodeResult = { audio: Float32Array } | { error: string };
