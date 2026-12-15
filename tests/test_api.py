from conftest import sine_wav

URL = "/v1/audio/transcriptions"


def post(client, data=None, **file_kwargs):
    files = {"file": ("clip.wav", sine_wav(), "audio/wav")}
    files.update(file_kwargs)
    return client.post(URL, files=files, data=data or {})


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["backend"] == "faster-whisper"
    assert body["model"] == "base"


def test_models(client):
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    ids = [entry["id"] for entry in body["data"]]
    assert "base" in ids
    assert "whisper-1" in ids


def test_json_contract(client):
    response = post(client, data={"model": "whisper-1", "language": "en"})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "hello world"
    assert body["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.2, "text": "hello world"}
    ]
    assert body["language"] == "en"


def test_hosted_model_names_fall_back(client):
    # A hosted-API client sends its own model name; the server uses the local model.
    response = post(client, data={"model": "gpt-4o-transcribe"})
    assert response.status_code == 200
    assert response.json()["text"] == "hello world"


def test_text_format(client):
    response = post(client, data={"response_format": "text"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "hello world"


def test_srt_format(client):
    response = post(client, data={"response_format": "srt"})
    assert response.status_code == 200
    assert response.text == "1\n00:00:00,000 --> 00:00:01,200\nhello world\n"


def test_vtt_format(client):
    response = post(client, data={"response_format": "vtt"})
    assert response.status_code == 200
    assert response.text.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.200" in response.text


def test_verbose_json_with_word_granularity(client):
    response = post(
        client,
        data={"response_format": "verbose_json", "timestamp_granularities[]": ["word", "segment"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["task"] == "transcribe"
    assert [word["word"] for word in body["words"]] == ["hello", "world"]
    assert body["words"][0]["start"] == 0.0


def test_bad_audio_is_a_clear_400(client):
    response = client.post(URL, files={"file": ("clip.wav", b"this is not audio", "audio/wav")})
    assert response.status_code == 400
    assert "decode" in response.json()["error"]["message"].lower()


def test_bad_response_format(client):
    response = post(client, data={"response_format": "html"})
    assert response.status_code == 400
    assert "response_format" in response.json()["error"]["message"]


def test_bad_granularity(client):
    response = post(client, data={"timestamp_granularities[]": ["sentence"]})
    assert response.status_code == 400
    assert "granularity" in response.json()["error"]["message"]


def test_missing_file(client):
    response = client.post(URL, data={"model": "whisper-1"})
    assert response.status_code == 422


def test_model_load_error_is_a_clear_503(settings):
    from fastapi.testclient import TestClient

    from app.backends import BackendError
    from app.server import create_app

    def broken(_model):
        raise BackendError("could not load model 'base': no network and no cache")

    app = create_app(settings, backend_for_model=broken)
    response = TestClient(app).post(
        URL, files={"file": ("clip.wav", sine_wav(), "audio/wav")}
    )
    assert response.status_code == 503
    assert "could not load model" in response.json()["error"]["message"]
