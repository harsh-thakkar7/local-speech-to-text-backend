# Local STT

Self-hosted speech-to-text from open-weight models. OpenAI-compatible API, streaming
WebSocket with voice-activity detection, a browser demo, and two small clients.
No API keys. After the first download it runs fully offline.

## 60-second quickstart (Docker)

```bash
docker compose up --build
# then open http://localhost:8000
```

The first transcription downloads the `small` model (~480 MB) into the `stt-models`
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

**Run without Docker** (macOS or Linux):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Python 3.10+ is enough. No ffmpeg install is needed: audio is decoded by PyAV, which
ships with faster-whisper.

## What is in the box

| Part | Where |
|---|---|
| OpenAI-compatible API (`/v1/audio/transcriptions`, `/v1/models`, `/health`) | `app/server.py` |
| Streaming WebSocket with Silero VAD (`/ws/transcribe`) | `app/streaming.py` |
| Pluggable backends: faster-whisper (default), whisper.cpp | `app/backends/` |
| Two-step formatter: rules + optional local llama.cpp model | `app/formatter.py` |
| Hard test: 3 x 1,000 TTS speech samples through STT + formatter | `scripts/hard_test_formatter.py`, `hard_test_results/` |
| Browser demo (no build step) | `web/index.html`, served at `/` |
| Python client (standard library only) | `clients/python/stt_client.py` |
| npm client (`transcribeFile`, `streamTranscribe`) | `clients/npm/` |
| Docker: CPU + GPU override | `Dockerfile`, `docker-compose*.yml` |
| Tests: contract, formats, streaming, real recordings | `tests/`, `scripts/check_real_audio.py` |
| Separate test UI project (record, upload, accuracy score) | `examples/voice-notes/` |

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

When the formatter is available, `json` and `verbose_json` also include:

```json
"formatted": {"type": "list", "items": ["milk", "eggs"], "text": "milk, eggs"}
```

`text` is always the raw STT text. If the formatter model is not running, fails,
or returns invalid JSON twice, `formatted` is omitted and `"formatted_skipped": true`
is returned instead. Plain `text`, `srt` and `vtt` responses are never changed.

Errors use OpenAI's shape: `{"error": {"message": "...", "type": "...", ...}}`.
Bad audio → 400, unknown format → 400, model cannot load → 503, too large → 413.

### `GET /health` and `GET /v1/models`

Health does not download or load a model. `/v1/models` lists the configured model
and the `whisper-1` alias.

## Formatter (rules + optional local model)

The formatter runs after transcription. It uses no API key and no external network
at run time.

1. **Rules** (`app/formatter.py:format_rules`): drop filler words (`um`, `uh`, `er`,
   `you know`, ...), fix spacing and punctuation, turn spoken numbers, times and
   "comma" into digits and list separators, apply spoken corrections ("five no wait
   six" → `6`), and split list items. Example: `bring me groceries one comma two
   comma three comma one` becomes `type: list` with items `["groceries 1",
   "groceries 2", "groceries 3", "groceries 1"]`.
2. **Local model**: a 3B-class instruct model in Q4, served by llama.cpp
   (tested with `Qwen2.5-3B-Instruct Q4_K_M`; `Llama-3.2-3B-Instruct` in Q4 also
   works). The output is constrained to this JSON shape with a JSON schema:

```json
{"type": "list" | "command" | "note", "items": ["..."], "text": "..."}
```

Invalid JSON or a wrong shape is retried once with the validation error. If the
model is still not usable, the API skips `formatted` and sets
`"formatted_skipped": true`; the raw STT `text` still works.

The model is optional at startup: creating the app never loads it, so startup stays
fast. Point the app at an already running local llama-server:

```bash
# Once, no API key needed (downloads are only for setup):
#   Qwen2.5-3B-Instruct GGUF Q4_K_M from Qwen/Qwen2.5-3B-Instruct-GGUF
llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8081 -c 8192 -np 4 --no-webui /
  # optional draft model for speed on CPU:
  # -md qwen2.5-0.5b-instruct-q4_k_m.gguf --spec-draft-n-max 2

STT_FORMATTER_URL=http://127.0.0.1:8081 uvicorn app.server:app
```

Or let the app start `llama-server` in the background on the first request (still
non-blocking startup): set `STT_FORMATTER_MODEL=/path/to/model.gguf` and
`STT_FORMATTER_AUTOSTART=1`. Set `STT_FORMATTER_URL=` (empty) to disable the
formatter completely.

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
| `STT_BACKEND` | `faster-whisper` | or `whispercpp` |
| `STT_MODEL` | `small` | model name/size |
| `STT_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `metal` (metal = whisper.cpp only) |
| `STT_COMPUTE_TYPE` | `int8` | `int8` for CPU, `float16` for GPU |
| `STT_MODEL_DIR` | `./models` | model cache; `/models` in Docker |
| `STT_LANGUAGE` | empty | force a language, empty = auto detect |
| `STT_MAX_UPLOAD_MB` | `100` | upload limit |
| `STT_OFFLINE` | `0` | `1` = use only cached models, never download |
| `WHISPERCPP_BIN` | `whisper-cli` | whisper.cpp binary |
| `WHISPERCPP_MODEL` | empty | local `ggml-*.bin` path |
| `STT_FORMATTER_URL` | `http://127.0.0.1:8081` | local llama.cpp server URL; empty = formatter off |
| `STT_FORMATTER_MODEL` | empty | GGUF path for optional background auto-start |
| `STT_FORMATTER_BIN` | `llama-server` | llama.cpp server binary |
| `STT_FORMATTER_AUTOSTART` | `0` | `1` = start `llama-server` in a background thread |
| `STT_FORMATTER_TIMEOUT` | `30` | per-request model timeout in seconds |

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
- `tests/test_formatter.py` — rule tests (fillers, numbers, "comma", lists,
  corrections, types), JSON parsing and retry tests, fallback path, and full API
  requests with a fake model (raw text kept, `formatted` and `formatted_skipped`).
- `tests/test_streaming.py` — VAD segmentation, WebSocket partial/final events,
  chunked container decoding.
- `tests/test_e2e.py` — real model on `tests/fixtures/hello.wav` (1.8 s, generated
  speech) and checks the text contains "hello". It skips when the model is not
  cached and cannot be downloaded.

Use another size for the end-to-end test: `STT_E2E_MODEL=small pytest tests/test_e2e.py`.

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

### Hard test: 3,000 speech samples through STT + formatter

`scripts/hard_test_formatter.py` builds 3 runs of 1,000 speech samples from real TTS
audio, transcribes them with faster-whisper (`base.en`), runs the full formatter
(rules + Qwen2.5-3B-Instruct Q4_K_M via llama.cpp), and scores each run separately:
JSON valid, type correct, items exact, order correct, raw text kept, fallback count,
and average format time. Results are saved to one file per run in
`hard_test_results/run1.json`, `run2.json`, `run3.json`.

- Run 1: Piper TTS female voices (US + UK accents), mixed speeds.
- Run 2: Piper TTS male voices (US + UK + non-native accents), mixed speeds + noise.
- Run 3: fresh unseen voices: Kokoro TTS engine + unseen Piper speakers, quiet + fast.

Audio is synthetic TTS speech (not human recordings); run 2 adds synthetic
background noise. See the results section below for the measured numbers.

```bash
# Start the local llama-server first, then:
.venv/bin/python scripts/hard_test_formatter.py --all --out-dir hard_test_results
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
