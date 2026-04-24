"""Configuration helpers for the OPF server stack."""

from __future__ import annotations

from dataclasses import dataclass
import os

from .._common.constants import DEFAULT_MODEL_PATH


def _get_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _get_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = float(raw)
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


@dataclass(frozen=True)
class ServerSettings:
    """Deployment settings for the API and worker."""

    api_key: str
    redis_url: str
    checkpoint_path: str | None
    upload_dir: str
    default_output_mode: str
    default_decode_mode: str
    sync_wait_timeout_seconds: float
    sync_poll_interval_seconds: float
    max_upload_mb: int
    text_rate_limit: str
    text_job_rate_limit: str
    document_job_rate_limit: str
    status_rate_limit: str
    rate_limit_storage_uri: str
    queue_default_name: str
    queue_high_name: str
    job_timeout_seconds: int
    result_ttl_seconds: int
    failure_ttl_seconds: int
    worker_name: str

    @property
    def effective_checkpoint_path(self) -> str:
        """Return the local checkpoint directory OPF will use by default."""
        if self.checkpoint_path:
            return self.checkpoint_path
        return str(DEFAULT_MODEL_PATH.expanduser())

    @classmethod
    def from_env(cls) -> "ServerSettings":
        api_key = os.environ.get("API_KEY", "").strip()
        if not api_key:
            raise ValueError("API_KEY is required")
        default_output_mode = os.environ.get("DEFAULT_OUTPUT_MODE", "typed").strip()
        if default_output_mode not in {"typed", "redacted"}:
            raise ValueError("DEFAULT_OUTPUT_MODE must be 'typed' or 'redacted'")
        default_decode_mode = os.environ.get("DEFAULT_DECODE_MODE", "viterbi").strip()
        if default_decode_mode not in {"viterbi", "argmax"}:
            raise ValueError("DEFAULT_DECODE_MODE must be 'viterbi' or 'argmax'")
        redis_url = os.environ.get("REDIS_URL", "redis://redis:6379/0").strip()
        raw_checkpoint_path = os.environ.get("OPF_CHECKPOINT", "").strip()
        checkpoint_path = raw_checkpoint_path or None
        upload_dir = os.environ.get("UPLOAD_DIR", "/var/lib/opf/uploads").strip()
        rate_limit_storage_uri = os.environ.get(
            "RATE_LIMIT_STORAGE_URI",
            redis_url,
        ).strip()
        return cls(
            api_key=api_key,
            redis_url=redis_url,
            checkpoint_path=checkpoint_path,
            upload_dir=upload_dir,
            default_output_mode=default_output_mode,
            default_decode_mode=default_decode_mode,
            sync_wait_timeout_seconds=_get_env_float(
                "SYNC_WAIT_TIMEOUT_SECONDS", 5.0
            ),
            sync_poll_interval_seconds=_get_env_float(
                "SYNC_POLL_INTERVAL_SECONDS", 0.1
            ),
            max_upload_mb=_get_env_int("MAX_UPLOAD_MB", 25),
            text_rate_limit=os.environ.get("RATE_LIMIT_TEXT", "10/minute").strip(),
            text_job_rate_limit=os.environ.get(
                "RATE_LIMIT_TEXT_JOBS", "20/minute"
            ).strip(),
            document_job_rate_limit=os.environ.get(
                "RATE_LIMIT_DOCUMENT_JOBS", "5/minute"
            ).strip(),
            status_rate_limit=os.environ.get(
                "RATE_LIMIT_JOB_STATUS", "120/minute"
            ).strip(),
            rate_limit_storage_uri=rate_limit_storage_uri,
            queue_default_name=os.environ.get("RQ_QUEUE_DEFAULT", "opf-default").strip(),
            queue_high_name=os.environ.get("RQ_QUEUE_HIGH", "opf-high").strip(),
            job_timeout_seconds=_get_env_int("JOB_TIMEOUT_SECONDS", 1800),
            result_ttl_seconds=_get_env_int("RESULT_TTL_SECONDS", 3600),
            failure_ttl_seconds=_get_env_int("FAILURE_TTL_SECONDS", 3600),
            worker_name=os.environ.get("OPF_WORKER_NAME", "opf-worker").strip(),
        )
