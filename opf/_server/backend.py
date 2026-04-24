"""Redis/RQ backend for the OPF API server."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from redis import Redis
from redis.exceptions import RedisError
from rq import Queue, SimpleWorker, Worker
from rq.exceptions import NoSuchJobError
from rq.job import Job

from .config import ServerSettings
from .tasks import run_document_redaction_task, run_text_redaction_task


@dataclass(frozen=True)
class JobSnapshot:
    """Serializable job state used by the API layer."""

    job_id: str
    status: str
    enqueued_at: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class RedisQueueBackend:
    """Thin adapter around Redis and RQ."""

    def __init__(self, settings: ServerSettings) -> None:
        self._settings = settings
        self._redis = Redis.from_url(settings.redis_url)
        self._high_queue = Queue(
            settings.queue_high_name,
            connection=self._redis,
            default_timeout=settings.job_timeout_seconds,
        )
        self._default_queue = Queue(
            settings.queue_default_name,
            connection=self._redis,
            default_timeout=settings.job_timeout_seconds,
        )

    @property
    def redis(self) -> Redis:
        return self._redis

    @property
    def settings(self) -> ServerSettings:
        return self._settings

    def enqueue_text_job(self, payload: dict[str, Any], *, high_priority: bool = False) -> str:
        queue = self._high_queue if high_priority else self._default_queue
        job = queue.enqueue(
            run_text_redaction_task,
            payload,
            result_ttl=self._settings.result_ttl_seconds,
            failure_ttl=self._settings.failure_ttl_seconds,
        )
        return str(job.id)

    def enqueue_document_job(self, payload: dict[str, Any]) -> str:
        job = self._default_queue.enqueue(
            run_document_redaction_task,
            payload,
            result_ttl=self._settings.result_ttl_seconds,
            failure_ttl=self._settings.failure_ttl_seconds,
        )
        return str(job.id)

    def get_job(self, job_id: str) -> JobSnapshot | None:
        try:
            job = Job.fetch(job_id, connection=self._redis)
        except NoSuchJobError:
            return None
        return JobSnapshot(
            job_id=str(job.id),
            status=str(job.get_status(refresh=True)),
            enqueued_at=_isoformat(job.enqueued_at),
            started_at=_isoformat(job.started_at),
            ended_at=_isoformat(job.ended_at),
            result=job.result if isinstance(job.result, dict) else None,
            error=job.meta.get("error") if isinstance(job.meta.get("error"), dict) else None,
        )

    def health_check(self) -> dict[str, object]:
        try:
            workers = Worker.all(connection=self._redis)
            redis_ok = bool(self._redis.ping())
        except RedisError:
            workers = []
            redis_ok = False
        return {
            "redis": redis_ok,
            "worker_count": len(workers),
            "workers": [worker.name for worker in workers],
        }

    def build_worker(self) -> SimpleWorker:
        return SimpleWorker(
            [self._high_queue, self._default_queue],
            connection=self._redis,
            name=self._settings.worker_name,
        )


def ensure_upload_dir(path: str | Path) -> Path:
    upload_path = Path(path)
    upload_path.mkdir(parents=True, exist_ok=True)
    return upload_path


def _isoformat(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()
