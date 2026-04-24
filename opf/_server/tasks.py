"""Queued task implementations for OPF API jobs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from rq import get_current_job

from .._api import DecodeOptions, RedactionResult
from .._api import _redact_text as redact_text_with_placeholders
from .._api import _warning_for_prediction
from .._common.constants import SCHEMA_VERSION
from .._core.runtime import build_detection_summary, predict_text
from .config import ServerSettings
from .documents import extract_document_text
from .errors import ServerError, UnprocessableDocumentError


@lru_cache(maxsize=1)
def get_settings() -> ServerSettings:
    return ServerSettings.from_env()


@lru_cache(maxsize=1)
def get_redactor():
    from .._api import OPF

    settings = get_settings()
    return OPF(
        model=settings.checkpoint_path,
        trim_whitespace=False,
        device="cpu",
        output_mode="typed",
        decode_mode=settings.default_decode_mode,
        discard_overlapping_predicted_spans=False,
        output_text_only=False,
    )


def preload_worker_state() -> None:
    """Load the redaction model once in the worker process."""
    get_redactor().get_runtime()


def _save_job_error(error: ServerError) -> None:
    job = get_current_job()
    if job is None:
        return
    job.meta["error"] = error.to_dict()
    job.save_meta()


def _validate_output_mode(value: str | None) -> str:
    if value is None:
        return get_settings().default_output_mode
    if value not in {"typed", "redacted"}:
        raise UnprocessableDocumentError(
            "output_mode must be 'typed' or 'redacted'.",
            details={"output_mode": value},
        )
    return value


def _validate_decode_mode(value: str | None) -> str:
    if value is None:
        return get_settings().default_decode_mode
    if value not in {"viterbi", "argmax"}:
        raise UnprocessableDocumentError(
            "decode_mode must be 'viterbi' or 'argmax'.",
            details={"decode_mode": value},
        )
    return value


def _build_redaction_result(
    *,
    text: str,
    output_mode: str,
    decode_mode: str,
    trim_whitespace: bool,
    discard_overlapping_predicted_spans: bool,
) -> dict[str, Any]:
    redactor = get_redactor()
    runtime, decoder = redactor.get_prediction_components(
        decode=DecodeOptions(decode_mode=decode_mode)
    )
    prediction = predict_text(
        runtime,
        text,
        decoder=decoder,
        trim_span_whitespace=trim_whitespace,
        discard_overlapping_predicted_spans=discard_overlapping_predicted_spans,
        output_mode=output_mode,
    )
    result = RedactionResult(
        schema_version=SCHEMA_VERSION,
        summary=build_detection_summary(
            output_mode=output_mode,
            labels=[span.label for span in prediction.spans],
            decoded_mismatch=prediction.decoded_mismatch,
        ),
        text=prediction.text,
        detected_spans=tuple(prediction.spans),
        redacted_text=redact_text_with_placeholders(prediction.text, prediction.spans),
        warning=_warning_for_prediction(prediction),
    )
    return result.to_dict()


def run_text_redaction_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Process one text payload inside the worker."""
    try:
        text = str(payload["text"])
        if not text:
            raise UnprocessableDocumentError("text must be a non-empty string.")
        output_mode = _validate_output_mode(payload.get("output_mode"))
        decode_mode = _validate_decode_mode(payload.get("decode_mode"))
        trim_whitespace = bool(payload.get("trim_whitespace", True))
        discard_overlapping_predicted_spans = bool(
            payload.get("discard_overlapping_predicted_spans", False)
        )
        result = _build_redaction_result(
            text=text,
            output_mode=output_mode,
            decode_mode=decode_mode,
            trim_whitespace=trim_whitespace,
            discard_overlapping_predicted_spans=discard_overlapping_predicted_spans,
        )
        result["source"] = {"kind": "text"}
        return result
    except ServerError as error:
        _save_job_error(error)
        raise


def run_document_redaction_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract document text and run redaction in the worker."""
    try:
        file_path = Path(str(payload["file_path"]))
        media_type = payload.get("media_type")
        document = extract_document_text(file_path, media_type=media_type)
        output_mode = _validate_output_mode(payload.get("output_mode"))
        decode_mode = _validate_decode_mode(payload.get("decode_mode"))
        trim_whitespace = bool(payload.get("trim_whitespace", True))
        discard_overlapping_predicted_spans = bool(
            payload.get("discard_overlapping_predicted_spans", False)
        )
        result = _build_redaction_result(
            text=document.text,
            output_mode=output_mode,
            decode_mode=decode_mode,
            trim_whitespace=trim_whitespace,
            discard_overlapping_predicted_spans=discard_overlapping_predicted_spans,
        )
        result["source"] = document.source_metadata()
        return result
    except ServerError as error:
        _save_job_error(error)
        raise
