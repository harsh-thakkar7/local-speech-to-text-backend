#!/usr/bin/env bash
# Regenerate tests/fixtures/hello.wav (a short clip with known words).
# Any TTS tool works. With espeak-ng (brew install espeak-ng):
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tests/fixtures
espeak-ng -v en-us -s 150 -w /tmp/hello-raw.wav "hello world this is a test"
python3 - <<'PY'
import wave
import numpy as np

with wave.open("/tmp/hello-raw.wav", "rb") as source:
    rate = source.getframerate()
    data = np.frombuffer(source.readframes(source.getnframes()), dtype=np.int16)

target_rate = 16000
count = int(round(data.size * target_rate / rate))
resampled = np.interp(
    np.linspace(0, data.size - 1, count), np.arange(data.size), data.astype(np.float32)
).astype(np.int16)

with wave.open("tests/fixtures/hello.wav", "wb") as out:
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(target_rate)
    out.writeframes(resampled.tobytes())
PY
echo "wrote tests/fixtures/hello.wav"
