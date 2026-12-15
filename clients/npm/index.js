// Tiny client for a self-hosted speech-to-text server. No dependencies.

const DEFAULT_BASE = "http://localhost:8000";

export class SttClient {
  constructor({ baseUrl = DEFAULT_BASE, model = "whisper-1" } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.model = model;
  }

  // audio: Blob | Buffer | Uint8Array | ArrayBuffer
  async transcribe(audio, {
    filename = "audio.wav",
    language,
    responseFormat = "json",
    timestampGranularities = [],
    prompt,
  } = {}) {
    const form = new FormData();
    form.append("file", audio instanceof Blob ? audio : new Blob([audio]), filename);
    form.append("model", this.model);
    form.append("response_format", responseFormat);
    if (language) form.append("language", language);
    if (prompt) form.append("prompt", prompt);
    for (const granularity of timestampGranularities) {
      form.append("timestamp_granularities[]", granularity);
    }

    const response = await fetch(`${this.baseUrl}/v1/audio/transcriptions`, {
      method: "POST",
      body: form,
    });
    if (!response.ok) {
      let message = `${response.status} ${response.statusText}`;
      try {
        const body = await response.json();
        message = body?.error?.message ?? body?.detail ?? message;
      } catch {
        // body was not JSON
      }
      throw new Error(`transcribe failed: ${message}`);
    }
    const isJson = (response.headers.get("content-type") ?? "").includes("json");
    return isJson ? response.json() : response.text();
  }

  async transcribeFile(path, options = {}) {
    const { readFile } = await import("node:fs/promises");
    return this.transcribe(await readFile(path), { filename: path, ...options });
  }
}

export const transcribeFile = async (path, { baseUrl, model, ...options } = {}) =>
  new SttClient({ baseUrl, model }).transcribeFile(path, options);

// Stream audio chunks (webm) and get partial + final text.
export function streamTranscribe({
  baseUrl = DEFAULT_BASE,
  language,
  model,
  encoding = "webm",
  onReady,
  onPartial,
  onFinal,
  onError,
  onDone,
  WebSocketImpl = globalThis.WebSocket,
} = {}) {
  if (!WebSocketImpl) throw new Error("no WebSocket here; pass WebSocketImpl (Node 22+ or the ws package)");
  const url = `${baseUrl.replace(/^http/, "ws").replace(/\/$/, "")}/ws/transcribe?encoding=${encoding}${language ? `&language=${encodeURIComponent(language)}` : ""}${model ? `&model=${encodeURIComponent(model)}` : ""}`;
  const socket = new WebSocketImpl(url);
  socket.binaryType = "arraybuffer";
  // Chunks sent before the socket opens are queued and flushed in order.
  const pending = [];
  const send = (data) => {
    if (socket.readyState === WebSocketImpl.OPEN) socket.send(data);
    else if (socket.readyState === WebSocketImpl.CONNECTING) pending.push(data);
  };
  socket.onopen = () => {
    while (pending.length && socket.readyState === WebSocketImpl.OPEN) socket.send(pending.shift());
  };
  socket.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.type === "ready") onReady?.(message);
    else if (message.type === "partial") onPartial?.(message);
    else if (message.type === "final") onFinal?.(message);
    else if (message.type === "error") onError?.(new Error(message.message));
    else if (message.type === "done") { onDone?.(message); socket.close(); }
  };
  socket.onerror = () => onError?.(new Error("stream socket error"));
  return {
    send,
    stop: () => send(JSON.stringify({ type: "stop" })),
    close: () => socket.close(),
  };
}
