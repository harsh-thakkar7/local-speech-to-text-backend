export type ResponseFormat = "json" | "text" | "srt" | "vtt" | "verbose_json";
export type TimestampGranularity = "word" | "segment";

export interface TranscribeOptions {
  filename?: string;
  language?: string;
  responseFormat?: ResponseFormat;
  timestampGranularities?: TimestampGranularity[];
  prompt?: string;
}

export interface Segment {
  start: number;
  end: number;
  text: string;
}

export interface Transcription {
  text: string;
  segments: Segment[];
  language: string | null;
  duration: number;
  words?: { word: string; start: number; end: number }[];
}

export interface StreamEvent {
  type: "partial" | "final";
  text: string;
  start: number;
  end: number;
  segments?: Segment[];
  language?: string;
}

export class SttClient {
  constructor(options?: { baseUrl?: string; model?: string });
  baseUrl: string;
  model: string;
  transcribe(
    audio: Blob | Uint8Array | ArrayBuffer,
    options?: TranscribeOptions
  ): Promise<Transcription | string>;
  transcribeFile(path: string, options?: TranscribeOptions): Promise<Transcription | string>;
}

export function transcribeFile(
  path: string,
  options?: TranscribeOptions & { baseUrl?: string; model?: string }
): Promise<Transcription | string>;

export function streamTranscribe(options?: {
  baseUrl?: string;
  language?: string;
  model?: string;
  encoding?: "webm" | "pcm";
  onReady?: (event: unknown) => void;
  onPartial?: (event: StreamEvent) => void;
  onFinal?: (event: StreamEvent) => void;
  onError?: (error: Error) => void;
  onDone?: (event: { text: string }) => void;
  WebSocketImpl?: typeof WebSocket;
}): { send: (chunk: Blob | ArrayBuffer | Uint8Array) => void; stop: () => void; close: () => void };
