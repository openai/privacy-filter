"""Flask API server wrapping the OPF runtime with Redis/RQ jobs."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from flask import Flask, jsonify, request, url_for
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from .backend import RedisQueueBackend, ensure_upload_dir
from .config import ServerSettings
from .documents import SUPPORTED_DOCUMENT_EXTENSIONS, detect_media_type
from .errors import (
    AuthenticationError,
    JobNotFoundError,
    ServerError,
    UnsupportedMediaTypeError,
    ValidationError,
)


def _rate_limit_key() -> str:
    api_key = request.headers.get("X-API-Key")
    return api_key or get_remote_address()


def create_app(
    *,
    settings: ServerSettings | None = None,
    queue_backend: Any | None = None,
) -> Flask:
    settings = ServerSettings.from_env() if settings is None else settings
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    app.config["JSON_SORT_KEYS"] = False
    backend = RedisQueueBackend(settings) if queue_backend is None else queue_backend
    app.extensions["opf_settings"] = settings
    app.extensions["opf_queue_backend"] = backend

    limiter = Limiter(
        key_func=_rate_limit_key,
        storage_uri=settings.rate_limit_storage_uri,
        default_limits=[],
    )
    limiter.init_app(app)

    @app.before_request
    def enforce_api_key() -> None:
        if request.endpoint == "healthz":
            return
        if request.headers.get("X-API-Key") != settings.api_key:
            raise AuthenticationError()

    @app.errorhandler(ServerError)
    def handle_server_error(error: ServerError):
        return jsonify({"error": error.to_dict()}), error.status_code

    @app.errorhandler(RequestEntityTooLarge)
    def handle_request_too_large(_error: RequestEntityTooLarge):
        payload = {
            "error": {
                "code": "payload_too_large",
                "message": "The uploaded payload exceeds the configured size limit.",
                "details": {"max_upload_mb": settings.max_upload_mb},
            }
        }
        return jsonify(payload), 413

    @app.get("/healthz")
    def healthz():
        backend_status = backend.health_check()
        checkpoint_path = settings.effective_checkpoint_path
        checkpoint_exists = Path(checkpoint_path).is_dir()
        response = {
            "ready": bool(backend_status.get("redis"))
            and checkpoint_exists
            and int(backend_status.get("worker_count", 0)) > 0,
            "api": True,
            "redis": bool(backend_status.get("redis")),
            "checkpoint": checkpoint_exists,
            "worker_count": int(backend_status.get("worker_count", 0)),
            "workers": list(backend_status.get("workers", [])),
            "checkpoint_path": checkpoint_path,
        }
        return jsonify(response), (200 if response["ready"] else 503)

    @app.post("/v1/redact/text")
    @limiter.limit(settings.text_rate_limit)
    def redact_text():
        payload = _parse_text_payload(request.get_json(silent=True))
        wait_timeout_seconds = payload.pop(
            "wait_timeout_seconds", settings.sync_wait_timeout_seconds
        )
        job_id = backend.enqueue_text_job(payload, high_priority=True)
        deadline = time.monotonic() + wait_timeout_seconds
        while time.monotonic() < deadline:
            snapshot = backend.get_job(job_id)
            if snapshot is None:
                raise JobNotFoundError(job_id)
            if snapshot.status == "finished" and snapshot.result is not None:
                return jsonify(snapshot.result), 200
            if snapshot.status == "failed":
                return jsonify({"error": snapshot.error or _unknown_job_error(job_id)}), 500
            time.sleep(settings.sync_poll_interval_seconds)
        return jsonify(_job_accepted_payload(job_id)), 202

    @app.post("/v1/jobs/text")
    @limiter.limit(settings.text_job_rate_limit)
    def create_text_job():
        payload = _parse_text_payload(request.get_json(silent=True), allow_wait=False)
        job_id = backend.enqueue_text_job(payload, high_priority=False)
        return jsonify(_job_accepted_payload(job_id)), 202

    @app.post("/v1/jobs/document")
    @limiter.limit(settings.document_job_rate_limit)
    def create_document_job():
        if "file" not in request.files:
            raise ValidationError("multipart/form-data with a 'file' field is required.")
        uploaded_file = request.files["file"]
        if uploaded_file.filename is None or not uploaded_file.filename.strip():
            raise ValidationError("A filename is required for uploaded documents.")
        filename = secure_filename(uploaded_file.filename)
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
            raise UnsupportedMediaTypeError(filename=filename)
        payload = _parse_document_options(request.form)
        media_type = detect_media_type(filename)
        upload_root = ensure_upload_dir(settings.upload_dir) / str(uuid4())
        upload_root.mkdir(parents=True, exist_ok=True)
        file_path = upload_root / filename
        uploaded_file.save(file_path)
        job_id = backend.enqueue_document_job(
            {
                "file_path": str(file_path),
                "filename": filename,
                "media_type": media_type,
                **payload,
            }
        )
        return jsonify(_job_accepted_payload(job_id)), 202

    @app.get("/v1/jobs/<job_id>")
    @limiter.limit(settings.status_rate_limit)
    def get_job_status(job_id: str):
        snapshot = backend.get_job(job_id)
        if snapshot is None:
            raise JobNotFoundError(job_id)
        return jsonify(_job_status_payload(snapshot)), 200

    @app.get("/v1/jobs/<job_id>/result")
    @limiter.limit(settings.status_rate_limit)
    def get_job_result(job_id: str):
        snapshot = backend.get_job(job_id)
        if snapshot is None:
            raise JobNotFoundError(job_id)
        if snapshot.status == "finished" and snapshot.result is not None:
            return jsonify(snapshot.result), 200
        if snapshot.status == "failed":
            return jsonify({"error": snapshot.error or _unknown_job_error(job_id)}), 500
        return jsonify(_job_accepted_payload(job_id, status=snapshot.status)), 202

    return app


def _parse_text_payload(payload: dict[str, Any] | None, *, allow_wait: bool = True) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValidationError("application/json body is required.")
    text = payload.get("text")
    if not isinstance(text, str) or not text:
        raise ValidationError("text must be a non-empty string.")
    parsed: dict[str, Any] = {
        "text": text,
        "output_mode": _optional_choice(payload, "output_mode", {"typed", "redacted"}),
        "decode_mode": _optional_choice(payload, "decode_mode", {"viterbi", "argmax"}),
        "trim_whitespace": _optional_bool(payload, "trim_whitespace", True),
        "discard_overlapping_predicted_spans": _optional_bool(
            payload, "discard_overlapping_predicted_spans", False
        ),
    }
    if allow_wait:
        parsed["wait_timeout_seconds"] = _optional_non_negative_float(
            payload,
            "wait_timeout_seconds",
            None,
        )
    return {key: value for key, value in parsed.items() if value is not None}


def _parse_document_options(payload: Any) -> dict[str, Any]:
    return {
        "output_mode": _optional_choice(payload, "output_mode", {"typed", "redacted"}),
        "decode_mode": _optional_choice(payload, "decode_mode", {"viterbi", "argmax"}),
        "trim_whitespace": _optional_bool(payload, "trim_whitespace", True),
        "discard_overlapping_predicted_spans": _optional_bool(
            payload, "discard_overlapping_predicted_spans", False
        ),
    }


def _optional_choice(payload: Any, key: str, choices: set[str]) -> str | None:
    value = payload.get(key) if hasattr(payload, "get") else None
    if value in (None, ""):
        return None
    if value not in choices:
        raise ValidationError(
            f"{key} must be one of: {', '.join(sorted(choices))}.",
            details={key: value},
        )
    return str(value)


def _optional_bool(payload: Any, key: str, default: bool) -> bool:
    value = payload.get(key) if hasattr(payload, "get") else None
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValidationError(f"{key} must be a boolean.", details={key: value})


def _optional_non_negative_float(payload: Any, key: str, default: float | None) -> float | None:
    value = payload.get(key) if hasattr(payload, "get") else None
    if value in (None, ""):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{key} must be a number.", details={key: value}) from exc
    if parsed < 0:
        raise ValidationError(f"{key} must be >= 0.", details={key: value})
    return parsed


def _job_accepted_payload(job_id: str, *, status: str = "queued") -> dict[str, object]:
    return {
        "job_id": job_id,
        "status": status,
        "status_url": url_for("get_job_status", job_id=job_id),
        "result_url": url_for("get_job_result", job_id=job_id),
    }


def _job_status_payload(snapshot: Any) -> dict[str, object]:
    payload = {
        "job_id": snapshot.job_id,
        "status": snapshot.status,
        "enqueued_at": snapshot.enqueued_at,
        "started_at": snapshot.started_at,
        "ended_at": snapshot.ended_at,
    }
    if snapshot.error is not None:
        payload["error"] = snapshot.error
    return payload


def _unknown_job_error(job_id: str) -> dict[str, object]:
    return {
        "code": "job_failed",
        "message": "The job failed before returning a structured error.",
        "details": {"job_id": job_id},
    }


def main() -> None:
    app = create_app()
    app.run(host="0.0.0.0", port=8080)
