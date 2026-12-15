# local-stt-client

Tiny client for a self-hosted, OpenAI-compatible speech-to-text server.
No dependencies. Node 18+ (`transcribeFile`) and Node 22+ or a browser for streaming.

```bash
npm install /path/to/local-stt/clients/npm
```

```js
import { transcribeFile, SttClient, streamTranscribe } from "local-stt-client";

const result = await transcribeFile("meeting.m4a", {
  baseUrl: "http://localhost:8000",
  language: "en",
});
console.log(result.text, result.segments);

const client = new SttClient({ baseUrl: "http://localhost:8000" });
const srt = await client.transcribe(blob, { filename: "clip.webm", responseFormat: "srt" });

const stream = streamTranscribe({
  baseUrl: "http://localhost:8000",
  onPartial: ({ text }) => console.log("partial:", text),
  onFinal: ({ text, start, end }) => console.log("final:", start, end, text),
});
stream.send(webmChunk);   // Blob | ArrayBuffer | Uint8Array
stream.stop();
```

`transcribe` takes a `Blob`, `Buffer`, `Uint8Array` or `ArrayBuffer`. `transcribeFile`
reads a path with `node:fs/promises`. Streaming accepts webm/ogg chunks (`encoding:
"webm"`) or raw 16-bit PCM (`encoding: "pcm"`).
