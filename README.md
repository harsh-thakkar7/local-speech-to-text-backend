# Local STT

Speech-to-text on your own machine. No account, no API key, no cloud.
The server speaks the same API as OpenAI (`/v1/audio/transcriptions`), so an
existing client works by changing only the base URL. It also streams word
by word over a WebSocket, and ships a simple test page in the browser.
After the first download the models stay on your disk and it runs offline.

This is the **P2 test backend attachable** service: one stable local HTTP URL
that a test harness can attach to for dictation, accuracy, and streaming checks.
[Attach a P2 test backend](#attach-a-p2-test-backend) below has the contract,
the readiness check, and the browser-proxy pattern.

## Default model

`small` (faster-whisper) is the default. Measured on the same 1,000
LibriSpeech "clean/test" clips (first 1,000 rows, lower case, punctuation
removed, numbers expanded):

| Model | Word error rate | Clips failed | Run time for 1,000 clips |
|---|---|---|---|
| small (default) | 4.10% | 0 | 2746 s |
| Canary 180M Flash, as first shipped | 7.50% | 0 | 1867 s |
| Canary 180M Flash, with repeat-loop fixes | 10.16% | 0 | 2391 s |

small wins. Canary stays in the box as an option:
`STT_BACKEND=canary STT_MODEL=nvidia/canary-180m-flash`.

## 60-second quickstart (Docker)

```bash
docker compose up --build
# then open http://localhost:8000
```

The first transcription downloads each model into the `stt-models`
volume. Progress is printed in the container log: `docker compose logs -f stt`.

Prove it works without a browser:

```bash
curl http://localhost:8000/health
curl -F file=@tests/fixtures/hello.wav -F model=whisper-1 \
  -F response_format=srt http://localhost:8000/v1/audio/transcriptions
```

**Apple Silicon:** the image builds natively for arm64, no flags needed. All
dependencies ship arm64 wheels. Docker on macOS cannot use Metal, so it runs on CPU
inside the container. For GPU on a Mac, build whisper.cpp natively (see
[whisper.cpp](#whispercpp-optional)).

**GPU (NVIDIA):**

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

**Run without Docker, macOS with Python 3.11:**

```bash
./install-mac.sh        # makes .venv and installs requirements.txt
source .venv/bin/activate
uvicorn app.server:app --host 127.0.0.1 --port 8000   # order 1: the server
# in a second terminal:
cd test-project && node server.mjs                    # order 2: the test page
```

Then open the test page at http://localhost:3000 (which proxies to the
server) or the built-in demo at http://localhost:8000. The first request
downloads the `small` model (~480 MB) into `./models` and prints progress
in the server log. Needs Python 3.11 (`brew install python@3.11` on macOS)
and Node 18+ for the test page. No ffmpeg install is needed: audio is
decoded by PyAV, which ships with faster-whisper.

Quick check without a browser:

```bash
curl http://127.0.0.1:8000/health
curl -F file=@tests/fixtures/hello.wav -F model=whisper-1 \
  http://127.0.0.1:8000/v1/audio/transcriptions
```

## What is in the box

| Part | Where |
|---|---|
| OpenAI-compatible API (`/v1/audio/transcriptions`, `/v1/models`, `/health`) | `app/server.py` |
| Streaming WebSocket with Silero VAD (`/ws/transcribe`) | `app/streaming.py` |
| Pluggable backends: faster-whisper (default `small`), Canary 180M Flash (option), whisper.cpp | `app/backends/` |
| Browser demo (no build step) | `web/index.html`, served at `/` |
| Python client (standard library only) | `clients/python/stt_client.py` |
| npm client (`transcribeFile`, `streamTranscribe`) | `clients/npm/` |
| Docker: CPU + GPU override | `Dockerfile`, `docker-compose*.yml` |
| Tests: contract, formats, streaming, real recordings | `tests/`, `scripts/check_real_audio.py` |
| Separate test UI project (record, upload, accuracy score) | `test-project/` (older copy: `examples/voice-notes/`) |

## Attach a P2 test backend

Your P2 harness only needs a base URL. There is no API key to configure and no
account to create.

| What the harness needs | Where |
|---|---|
| Base URL | `http://127.0.0.1:8000` (Docker maps `8000:8000`) |
| Readiness | `GET /health` → `{"status":"ok",...}` |
| Transcription | `POST /v1/audio/transcriptions` (multipart `file`) |
| Model list | `GET /v1/models` (includes the `whisper-1` alias) |
| Streaming | `ws://127.0.0.1:8000/ws/transcribe` |
| Errors | OpenAI-shaped `{"error":{"message","type","param","code"}}` |

1. **Start the backend.** `docker compose up --build`, or uvicorn as shown in
   the quickstart. Wait for `/health` before attaching.
2. **Attach a client.** Point the OpenAI SDK or one of this repo's clients at the
   base URL. Hosted model names such as `whisper-1` work unchanged; they map to
   the configured local model. See [Snippets](#snippets) for copy-paste code.
3. **Make the test deterministic.** `/health` never loads a model, so the first
   transcription (or first WebSocket connection) may download and load one.
   Pin `STT_MODEL`, pre-warm with one request, and use `STT_OFFLINE=1` with a
   populated `STT_MODEL_DIR` when the test must run without network.
4. **Attach a browser from another origin.** The backend has **no CORS headers
   and no authentication**. Call it from your server, or use the same-origin
   proxy in `test-project/server.mjs`: it listens on `:3000`, forwards `/stt/*`
   HTTP to the backend's `/v1/*`, proxies `/stt/ws/*` with WebSocket upgrade,
   and rewrites paths so the browser only talks to its own origin. Point a
   browser client at `new URL("/stt", location.href)`.
5. **Keep it local.** Do not expose port 8000 to the public internet. Put an
   auth layer or reverse proxy in front of it if a test network is not trusted.

Useful limits when writing assertions: uploads over `STT_MAX_UPLOAD_MB`
(default 100 MB) return 413, undecodable audio returns 400, and a model that
cannot load returns 503. The Python client uses a 600 s timeout because the
first request can download a model. Streaming query parameters are
`encoding=pcm|webm`, `language`, `model`, and `sample_rate`; the socket sends
`status`, `ready`, `partial`, `final`, `error`, and `done` events.

## API

### `POST /v1/audio/transcriptions`

Multipart form. A hosted-API client only changes its base URL.

| Field | Required | Notes |
|---|---|---|
| `file` | yes | wav, mp3, m4a, webm, ogg, flac — anything PyAV decodes |
| `model` | no | `whisper-1` or any hosted name is accepted and mapped to the local model. A local size (`tiny`…`large-v3`, `distil-large-v3`) is used as-is. |
| `language` | no | `en`, `de`, … Empty or `auto` = automatic detection |
| `response_format` | no | `json` (default), `text`, `srt`, `vtt`, `verbose_json` |
| `timestamp_granularities[]` | no | `word` and/or `segment` (also accepted without `[]`) |
| `prompt` | no | initial prompt for the model (names, jargon) |

`json` returns `{"text", "segments": [{id, start, end, text}], "language", "duration"}`.
`verbose_json` adds `task` and, when requested, `words`. Extra keys do not break
OpenAI-style clients, which read `text`.

Errors use OpenAI's shape: `{"error": {"message": "...", "type": "...", ...}}`.
Bad audio → 400, unknown format → 400, model cannot load → 503, too large → 413.

### `GET /health` and `GET /v1/models`

Health does not download or load a model. `/v1/models` lists the configured model
and the `whisper-1` alias.

## Snippets

### curl

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@meeting.m4a \
  -F model=whisper-1 \
  -F language=en \
  -F response_format=verbose_json
```

### Python (this repo's client, no dependencies)

```python
import sys
sys.path.insert(0, "clients/python")
from stt_client import STTClient

client = STTClient("http://localhost:8000")
print(client.transcribe_file("meeting.m4a")["text"])
print(client.transcribe_file("meeting.m4a", response_format="srt"))
```

### Python with the `openai` package (only the base URL changes)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
with open("meeting.m4a", "rb") as audio:
    result = client.audio.transcriptions.create(model="whisper-1", file=audio)
print(result.text)
```

### Node (this repo's npm client)

```js
import { transcribeFile } from "./clients/npm/index.js";

const result = await transcribeFile("meeting.m4a", {
  baseUrl: "http://localhost:8000",
  language: "en",
});
console.log(result.text);
```

### Next.js route handler

```ts
// app/api/transcribe/route.ts
export const runtime = "nodejs";

export async function POST(request: Request) {
  const incoming = await request.formData();
  const file = incoming.get("file");
  if (!(file instanceof File)) {
    return Response.json({ error: "file field is required" }, { status: 400 });
  }
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("model", "whisper-1");
  form.append("response_format", "json");

  const response = await fetch(
    `${process.env.STT_URL ?? "http://localhost:8000"}/v1/audio/transcriptions`,
    { method: "POST", body: form }
  );
  return new Response(await response.text(), {
    status: response.status,
    headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
  });
}
```

### Plain browser fetch

```html
<input type="file" id="audio" accept="audio/*" />
<pre id="out"></pre>
<script>
document.getElementById("audio").addEventListener("change", async (event) => {
  const form = new FormData();
  form.append("file", event.target.files[0]);
  form.append("model", "whisper-1");
  form.append("response_format", "verbose_json");
  const response = await fetch("http://localhost:8000/v1/audio/transcriptions", {
    method: "POST",
    body: form,
  });
  const data = await response.json();
  document.getElementById("out").textContent = data.text;
});
</script>
```

## Streaming: `/ws/transcribe`

The browser demo at `/` uses this endpoint. Audio goes in, partial and final text
come out. VAD (Silero v5) cuts the stream into utterances, so silence and background
noise do not become text.

Connect: `ws://localhost:8000/ws/transcribe?encoding=webm&language=auto`

| Query | Values | Default |
|---|---|---|
| `encoding` | `pcm` (16-bit mono little-endian) or `webm` (any container PyAV decodes) | `pcm` |
| `sample_rate` | PCM rate; resampled to 16 kHz | `16000` |
| `language` | language code, or `auto` | `STT_LANGUAGE` or auto |
| `model` | optional model name | configured model |

Messages:

```text
client → server  binary audio chunks
client → server  {"type": "stop"}            end of audio
server → client  {"type": "status", "state": "loading", "model": "base"}
server → client  {"type": "ready", "sample_rate": 16000, "backend": ..., "device": ...}
server → client  {"type": "partial", "text": "...", "start": 0.32, "end": 2.1}
server → client  {"type": "final", "text": "...", "start": 0.0, "end": 2.4,
                  "segments": [{"start": 0.0, "end": 2.4, "text": "..."}], "language": "en"}
server → client  {"type": "error", "message": "..."}
server → client  {"type": "done", "text": "all final text"}
```

A partial is provisional: the next final for that span replaces it. Finals arrive
after ~0.55 s of silence, or every 20 s during long speech. Partials arrive every
~1.2 s of speech while the model is faster than the audio.

Node helper:

```js
import { streamTranscribe } from "./clients/npm/index.js";

const stream = streamTranscribe({
  baseUrl: "http://localhost:8000",
  onPartial: (event) => console.log("partial:", event.text),
  onFinal: (event) => console.log("final:", event.start, event.text),
});

stream.send(webmChunk);  // Blob / ArrayBuffer / Uint8Array
stream.stop();
```

## Models and speed

Default: **`small`**, multilingual, CTranslate2 int8 on CPU, downloaded on first use.

Why `small`:
- It is the smallest Whisper size that is clearly accurate. On four real English
  recordings it made **3.7% word error rate**, against 6.0% for `base` (measured below).
- About 480 MB. Large models were not more accurate on these clips, only much slower.
- Automatic language detection needs a multilingual model, so `small` is the sensible
  default (`small.en` is an English-only alternative).

Measured here with `scripts/benchmark_models.py` (2 vCPU cloud VM, int8, four real
clips with known text, beam 1):

| Model | Size | Mean word error rate | Speed | Load |
|---|---|---|---|---|
| `tiny` | 75 MB | not tested | ~10x realtime | ~0.5 s |
| `base` | 145 MB | 6.0% | 5.7x realtime | 1.0 s |
| **`small` (default)** | 480 MB | **3.7%** | 1.9x realtime | 1.4 s |
| `distil-large-v3` | 1.5 GB | 3.7% | 0.4x realtime | 3.4 s |
| `large-v3-turbo` | 1.6 GB | 3.7% | 0.4x realtime | 5.4 s |

Through the HTTP endpoint on the same 2 vCPU machine, `small` measured **1.1-1.2x
realtime** (7.4-8.2 s for a 9 s clip, automatic language detection). `base` measured
3.7 s for the same clip. The benchmark numbers above come from calling the model
directly with a fixed language, so they are a little faster.

A normal 4-8 core laptop or Apple Silicon Mac should run `small` at roughly 2-4x
realtime. That is an estimate, not a measurement. The first request per process also
pays model load (~1.5-3 s on CPU).

Run the same comparison on your machine:

```bash
.venv/bin/python scripts/benchmark_models.py base small distil-large-v3
```

Use a bigger model per request without changing the server:
`-F model=distil-large-v3` or pick it in the test UI. Models are cached; the first
request for a size downloads it.

Download sizes: `tiny` ~75 MB, `base` ~145 MB, `small` ~480 MB, `medium` ~1.5 GB,
`large-v3` ~3 GB, `large-v3-turbo` ~1.6 GB.

The second request with a local size loads that size: `-F model=small` uses `small`.
Models are cached in `STT_MODEL_DIR` (default `./models`, `/models` in Docker) and
never baked into the image.

### whisper.cpp (optional)

Set `STT_BACKEND=whispercpp`. It needs the `whisper-cli` binary, and the `ggml-*.bin`
model is downloaded automatically (or set `WHISPERCPP_MODEL` to a local file).

```bash
# macOS with Metal (GPU)
git clone https://github.com/ggml-org/whisper.cpp
cd whisper.cpp
cmake -B build -DGGML_METAL=ON
cmake --build build -j --config Release

cd /path/to/local-stt
STT_BACKEND=whispercpp \
WHISPERCPP_BIN=/path/to/whisper.cpp/build/bin/whisper-cli \
STT_DEVICE=metal \
uvicorn app.server:app --port 8000
```

The Docker image has no whisper.cpp binary, to keep it small. Mount one and set
`WHISPERCPP_BIN`, or build your own image on top.

### Other open models (documented slots, not implemented)

`app/backends/base.py` has the interface and these notes. Adding one means one
class with `load()` and `_transcribe()` plus a line in `app/backends/__init__.py`.

| Model | Speed on CPU | Accuracy | Licence | Notes |
|---|---|---|---|---|
| faster-whisper (default) | ~3-8x realtime | good–very good | MIT (code + weights) | int8, timestamps, 99 languages |
| whisper.cpp | ~1-3x realtime | same weights | MIT | Metal on macOS |
| NVIDIA Parakeet TDT | slow on CPU, very fast on GPU | top English WER | CC-BY-4.0 | needs NeMo + CUDA |
| Moonshine | very fast for its size | good on short clips | MIT | English only, no word timestamps |
| Vosk | fast, streaming-first | below Whisper | Apache-2.0 | true streaming, small models |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `STT_BACKEND` | `faster-whisper` | `canary` or `whispercpp` also supported |
| `STT_MODEL` | `small` | model name/size |
| `STT_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `metal` (metal = whisper.cpp only) |
| `STT_COMPUTE_TYPE` | `int8` | `int8` for CPU, `float16` for GPU |
| `STT_MODEL_DIR` | `./models` | model cache; `/models` in Docker |
| `STT_LANGUAGE` | empty | force a language, empty = auto detect |
| `STT_MAX_UPLOAD_MB` | `100` | upload limit |
| `STT_OFFLINE` | `0` | `1` = use only cached models, never download |
| `STT_WEB_DIR` | `./web` | directory for the built-in demo page |
| `WHISPERCPP_BIN` | `whisper-cli` | whisper.cpp binary |
| `WHISPERCPP_MODEL` | empty | local `ggml-*.bin` path |

For Docker, put them in a `.env` file next to `docker-compose.yml` (see `.env.example`).

## Run fully offline

1. With network, start the server and make one file request. This downloads the model.
2. Open `/` and record once (or open any `/ws/transcribe` connection). This downloads
   the 2.2 MB Silero VAD model.
3. Set `STT_OFFLINE=1` and restart. Now nothing reaches the network; a missing model
   gives a clear error instead of a download.

```bash
STT_OFFLINE=1 docker compose up
docker run --rm --network none -p 8000:8000 -v stt-models:/models local-stt:0.1.0
```

You can copy `./models` (or the `stt-models` volume) to another machine: the cache is
plain Hugging Face layout plus `silero_vad.onnx`.

## Tests

```bash
pip install -r requirements.txt pytest httpx
pytest
```

- `tests/test_api.py` — endpoint contract: fields, all response formats, timestamps,
  error shapes, model-name fallback.
- `tests/test_formats.py` — SRT/VTT formatting and timestamp rounding.
- `tests/test_streaming.py` — VAD segmentation, WebSocket partial/final events,
  chunked container decoding.
- `tests/test_e2e.py` — real model on `tests/fixtures/hello.wav` (1.8 s, generated
  speech) and checks the text contains "hello". It skips when the model is not
  cached and cannot be downloaded.

Use another size for the end-to-end test: `STT_E2E_MODEL=small pytest tests/test_e2e.py`.

### Run the 1,000-clip test again

```bash
# after ./install-mac.sh and source .venv/bin/activate
pip install datasets pyarrow   # one-off, for the public LibriSpeech set
HF_HOME=$PWD/models/hf .venv/bin/python scripts/run_batch_test.py \
  --limit 1000 --backend small --out-dir batch-test/small
HF_HOME=$PWD/models/hf .venv/bin/python scripts/run_batch_test.py \
  --limit 1000 --backend canary --out-dir batch-test/canary-fixed
```

The first run downloads the LibriSpeech "clean/test" set (~7500 s of speech)
once, then transcribes the same first 1,000 clips through the same backend
code the server uses. Scoring is the same for both models (lower case,
punctuation removed, numbers expanded). Results land in each folder as
`results.json` and `summary.json`; the side-by-side table above is in
`batch-test/comparison.json` in the full project copy.

### Check real-world voices

`scripts/check_real_audio.py` tests a running server with real recordings (JFK 1961
broadcast, LJSpeech, an interview, spoken digits, a German Spoken Wikipedia article).
It checks known words, automatic language detection, timestamps, mp3/ogg/m4a/webm
inputs, a 10 dB noise mix, and the streaming endpoint.

```bash
.venv/bin/python scripts/check_real_audio.py --base-url http://localhost:8000
```

The last run passed 34/34 checks on `base`. German was detected as `de` and streamed
with correct segment times. Examples of the output:

```text
jfk.wav (11.0s audio, 2.6s) — JFK 1961 inaugural address, public domain
  text: And so my fellow Americans ask not what your country can do for you …
ljspeech.wav (9.7s audio, 2.6s) — LJSpeech single speaker, public domain
  text: Printing, in the only sense with which we are at present concerned …
german.ogg (4.1s) / spoken German Wikipedia (139.6s)
  language 'de', streaming finals with timestamps
```

## Limits and open decisions

- One transcription per model at a time (a lock protects CTranslate2). Streaming
  sessions share the model, so several users queue. Run more uvicorn workers or
  processes for real concurrency.
- Partials cost CPU: each one transcribes the growing utterance again. Set a bigger
  `PARTIAL_EVERY_S` in `app/streaming.py` if you need to save cycles.
- No speaker labels (diarization), no translation, no word-level timing from
  whisper.cpp, no punctuation restoration.
- The webm streaming path assumes a streamable container (webm/ogg). For browsers
  that record mp4 (Safari), the demo sends the whole blob on stop — still through the
  same endpoint.
- `distil-*` models are English only and do not report other languages.
