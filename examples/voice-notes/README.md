# Voice notes — test UI

A separate project that uses the STT server the way another app would. Record with
the microphone, upload a file, or use the sample clip. Read the text with timestamps
and score accuracy against the words you paste in.

No build step, no dependencies. Node 18+ and the STT server must run.

## Run

Terminal 1 — the STT server (from the repo root):

```bash
uvicorn app.server:app --port 8000
# or: docker compose up
```

Terminal 2 — this UI:

```bash
cd examples/voice-notes
node server.mjs          # http://localhost:4000
```

Open http://localhost:4000. If the STT server runs somewhere else:

```bash
STT_URL=http://192.168.1.20:8000 node server.mjs
```

`PORT=5000 node server.mjs` changes this UI's port.

## What it shows

- **Integration shape:** the page imports the repo's npm client
  (`clients/npm/index.js`) under `/stt-client.js` and calls `SttClient` and
  `streamTranscribe`. No copy, no bundler.
- **One origin:** the UI server proxies `/stt/*` to the STT server (HTTP and
  WebSocket), so the browser needs no CORS setup. Any hostname works.
- **Live mode:** with Chrome or Firefox, audio streams every 250 ms, so partial text
  appears while you speak. Safari cannot stream webm, so it sends the whole recording
  when you stop.
- **Accuracy:** paste the correct sentence. The page shows the word error rate, the
  number of words correct, and the number of edits. A good local model is under 10%
  on clear speech.

## Check without a microphone

Click **Use the sample clip (JFK, 9 s)**. The expected text is:

```text
Ask not what your country can do for you. Ask what you can do for your country.
```

Paste that into the accuracy box. Use the **Model** dropdown to compare `base`,
`small`, `distil-large-v3` and `large-v3-turbo` on the same clip. A model downloads on
first use (progress appears in the STT server log).

## Files

| File | Purpose |
|---|---|
| `server.mjs` | static file server, `/stt/*` HTTP and WebSocket proxy |
| `public/index.html` | page structure |
| `public/app.js` | recording, upload, client calls, timestamps, word error rate |
| `public/style.css` | styles |
