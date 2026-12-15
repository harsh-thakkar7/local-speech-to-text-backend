# Python client

One file, standard library only. Copy it into your project or import it.

```python
from stt_client import STTClient, transcribe_file

client = STTClient("http://localhost:8000")          # model="whisper-1"

result = client.transcribe_file("meeting.m4a")        # dict: text, segments, language
print(result["text"], result["segments"][0]["start"])

print(client.transcribe_file("meeting.m4a", response_format="srt"))
print(client.transcribe("clip.wav", language="de"))
```

- `transcribe(audio: bytes, filename=..., *, language, response_format, timestamp_granularities, prompt)`
  returns a dict for `json`/`verbose_json`, a string for `text`/`srt`/`vtt`.
- Errors raise `STTError` with the server's message.

Streaming: use the `websockets` package against `/ws/transcribe` (see the main README
for the message protocol).
