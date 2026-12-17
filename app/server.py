"""FastAPI app: OpenAI-compatible transcriptions, streaming WebSocket, demo page."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response

from . import __version__
from .audio import AudioError, decode_audio
from .backends import BackendError, BackendRegistry, TranscriptionBackend
from .config import Settings
from .cleanup import CleanupError, CleanupOutcome, S1MiniClient, build_cleanup_client
from .formatter import SpeechFormatter, build_formatter
from .streaming import handle_stream
from .types import to_srt, to_vtt
from .vad import SileroVAD, VADError, ensure_vad_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("stt")

RESPONSE_FORMATS = {"json", "text", "srt", "vtt", "verbose_json"}


class APIError(Exception):
    """Error returned in OpenAI's {"error": {...}} shape."""

    def __init__(self, status_code: int, message: str, error_type: str = "invalid_request_error"):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type


def _default_vad_factory(settings: Settings):
    def factory() -> SileroVAD:
        return SileroVAD(ensure_vad_model(settings.model_dir, offline=settings.offline))

    return factory


def create_app(
    settings: Settings | None = None,
    backend_for_model=None,
    vad_factory=None,
    formatter: SpeechFormatter | None = None,
    cleanup_client=None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    registry = BackendRegistry(settings)
    get_backend = backend_for_model or registry.get
    vad_factory = vad_factory or _default_vad_factory(settings)
    formatter = formatter or build_formatter(settings)
    app_formatter = formatter
    if cleanup_client is None:
        cleanup_client = build_cleanup_client(settings)

    app = FastAPI(
        title="Local speech-to-text",
        version=__version__,
        description="OpenAI-compatible /v1/audio/transcriptions plus /ws/transcribe streaming.",
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.formatter = app_formatter
    app.state.cleanup_client = cleanup_client
    manager = getattr(app_formatter, "server_manager", None)
    if manager is not None:
        @app.on_event("shutdown")
        def _stop_formatter_server():
            manager.stop()

    @app.exception_handler(APIError)
    async def api_error_handler(_request, exc: APIError):
        return JSONResponse(
            {
                "error": {
                    "message": exc.message,
                    "type": exc.error_type,
                    "param": None,
                    "code": None,
                }
            },
            status_code=exc.status_code,
        )

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "backend": settings.backend,
            "model": settings.model,
            "device": settings.device,
            "offline": settings.offline,
            "version": __version__,
        }

    @app.get("/v1/models")
    async def list_models():
        now = int(time.time())
        ids = [settings.model]
        if settings.model != "whisper-1":
            ids.append("whisper-1")
        return {
            "object": "list",
            "data": [
                {"id": name, "object": "model", "created": now, "owned_by": "local"}
                for name in ids
            ],
        }

    from fastapi import Header

    @app.post("/v1/audio/transcriptions", response_model=None)
    async def create_transcription(
        file: UploadFile = File(...),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None),
        model: str = Form("whisper-1"),
        language: str | None = Form(None),
        response_format: str = Form("json"),
        prompt: str | None = Form(None),
        timestamp_granularities: list[str] = Form(default=[]),
        timestamp_granularities_bracket: list[str] = Form(
            default=[], alias="timestamp_granularities[]"
        ),
    ):
        # API key check (only enforced when STT_API_KEY is set).
        if settings.api_key:
            provided = x_api_key
            if provided is None and authorization:
                parts = authorization.split(None, 1)
                if len(parts) == 2 and parts[0].lower() == "bearer":
                    provided = parts[1]
            if provided != settings.api_key:
                raise APIError(401, "invalid or missing API key", error_type="authentication_error")

        response_format = (response_format or "json").strip().lower()
        if response_format not in RESPONSE_FORMATS:
            raise APIError(
                400,
                f"unsupported response_format {response_format!r}; "
                f"use one of: {', '.join(sorted(RESPONSE_FORMATS))}",
            )
        granularities = {
            item.strip().lower()
            for item in (*timestamp_granularities, *timestamp_granularities_bracket)
            if item and item.strip()
        }
        unsupported = granularities - {"word", "segment"}
        if unsupported:
            raise APIError(
                400,
                f"unsupported timestamp granularity {sorted(unsupported)}; use word or segment",
            )
        word_timestamps = "word" in granularities

        language = (language or "").strip() or None
        if language and language.lower() in {"auto", "detect"}:
            language = None

        data = await file.read()
        if not data:
            raise APIError(400, "empty audio file")
        limit = settings.max_upload_mb * 1024 * 1024
        if len(data) > limit:
            raise APIError(
                413,
                f"audio file is larger than the {settings.max_upload_mb} MB limit "
                "(set STT_MAX_UPLOAD_MB to change it)",
            )

        try:
            audio = await asyncio.to_thread(decode_audio, data)
        except AudioError as exc:
            raise APIError(400, str(exc)) from exc

        started = time.perf_counter()
        try:
            backend: TranscriptionBackend = get_backend(model)
            result = await asyncio.to_thread(
                backend.transcribe,
                audio,
                language=language,
                word_timestamps=word_timestamps,
                prompt=prompt,
            )
        except BackendError as exc:
            raise APIError(503, str(exc), error_type="model_error") from exc

        log.info(
            "transcribed %.1fs of audio with %s/%s in %.2fs",
            result.duration or len(audio) / 16_000,
            backend.name,
            backend.model_name,
            time.perf_counter() - started,
        )

        if response_format == "text":
            return PlainTextResponse(result.text)
        if response_format == "srt":
            return Response(to_srt(result.segments), media_type="application/x-subrip")
        if response_format == "vtt":
            return Response(to_vtt(result.segments), media_type="text/vtt")

        started_format = time.perf_counter()
        outcome = await asyncio.to_thread(app_formatter.format_text, result.text)
        formatting = (
            {"formatted": outcome.formatted}
            if outcome.formatted is not None
            else {"formatted_skipped": True}
        )

        # Cleanup step (S1-mini by Superwhisper by default).
        cleanup = None
        if getattr(app, "state", None) is not None and getattr(app.state, "cleanup_client", None) is not None:
            try:
                cleaned = await asyncio.to_thread(app.state.cleanup_client.complete, result.text)
                cleanup = {"cleaned": cleaned}
            except (CleanupError, Exception) as exc:
                log.warning("cleanup skipped: %s", exc)
                cleanup = {"cleaned_skipped": True}
        log.info(
            "formatted transcript in %.2fs (%s)",
            time.perf_counter() - started_format,
            "ok" if outcome.formatted is not None else "skipped",
        )
        payload = {**result.as_dict(words=word_timestamps), **formatting}
        if cleanup is not None:
            payload.update(cleanup)
        if response_format == "verbose_json":
            return JSONResponse({"task": "transcribe", **payload})
        return JSONResponse(payload)

    @app.websocket("/ws/transcribe")
    async def ws_transcribe(websocket: WebSocket):
        await handle_stream(
            websocket,
            settings=settings,
            get_backend=get_backend,
            vad_factory=vad_factory,
        )

    @app.get("/", include_in_schema=False)
    async def demo_page():
        page = Path(settings.web_dir) / "index.html"
        if not page.exists():
            raise APIError(500, f"demo page not found at {page}", "server_error")
        return FileResponse(page)

    return app


app = create_app()
