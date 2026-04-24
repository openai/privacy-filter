from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pytest

from opf._server.app import create_app
from opf._server.backend import JobSnapshot
from opf._server.config import ServerSettings
from opf._common.constants import DEFAULT_MODEL_PATH


@dataclass
class FakeJob:
    snapshots: list[JobSnapshot]
    index: int = 0

    def next(self) -> JobSnapshot:
        current = self.snapshots[min(self.index, len(self.snapshots) - 1)]
        if self.index < len(self.snapshots) - 1:
            self.index += 1
        return current


class FakeBackend:
    def __init__(self) -> None:
        self.text_jobs: dict[str, FakeJob] = {}
        self.document_jobs: dict[str, FakeJob] = {}
        self.health = {"redis": True, "worker_count": 1, "workers": ["fake-worker"]}
        self.counter = 0
        self.last_document_payload = None

    def enqueue_text_job(self, payload, *, high_priority: bool = False) -> str:
        self.counter += 1
        job_id = f"text-{self.counter}"
        result = {
            "schema_version": 1,
            "summary": {
                "output_mode": payload.get("output_mode", "typed"),
                "span_count": 0,
                "by_label": {},
                "decoded_mismatch": False,
            },
            "text": payload["text"],
            "detected_spans": [],
            "redacted_text": payload["text"],
            "source": {"kind": "text"},
        }
        snapshots = [
            JobSnapshot(job_id=job_id, status="queued"),
            JobSnapshot(job_id=job_id, status="finished", result=result),
        ]
        if payload["text"] == "slow":
            snapshots = [JobSnapshot(job_id=job_id, status="queued")]
        if payload["text"] == "fail":
            snapshots = [
                JobSnapshot(
                    job_id=job_id,
                    status="failed",
                    error={"code": "job_failed", "message": "boom"},
                )
            ]
        self.text_jobs[job_id] = FakeJob(snapshots=snapshots)
        return job_id

    def enqueue_document_job(self, payload) -> str:
        self.counter += 1
        job_id = f"doc-{self.counter}"
        self.last_document_payload = payload
        result = {
            "schema_version": 1,
            "summary": {
                "output_mode": payload.get("output_mode", "typed"),
                "span_count": 0,
                "by_label": {},
                "decoded_mismatch": False,
            },
            "text": "document text",
            "detected_spans": [],
            "redacted_text": "document text",
            "source": {
                "kind": "document",
                "filename": payload["filename"],
                "media_type": payload["media_type"],
                "extracted_text_length": 13,
                "extraction_warnings": [],
            },
        }
        self.document_jobs[job_id] = FakeJob(
            snapshots=[JobSnapshot(job_id=job_id, status="queued"), JobSnapshot(job_id=job_id, status="finished", result=result)]
        )
        return job_id

    def get_job(self, job_id: str):
        job = self.text_jobs.get(job_id) or self.document_jobs.get(job_id)
        if job is None:
            return None
        return job.next()

    def health_check(self):
        return dict(self.health)


@pytest.fixture
def settings(tmp_path: Path) -> ServerSettings:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    return ServerSettings(
        api_key="secret",
        redis_url="redis://unused",
        checkpoint_path=str(checkpoint_path),
        upload_dir=str(tmp_path / "uploads"),
        default_output_mode="typed",
        default_decode_mode="viterbi",
        sync_wait_timeout_seconds=0.0,
        sync_poll_interval_seconds=0.0,
        max_upload_mb=1,
        text_rate_limit="10/minute",
        text_job_rate_limit="20/minute",
        document_job_rate_limit="5/minute",
        status_rate_limit="120/minute",
        rate_limit_storage_uri="memory://",
        queue_default_name="opf-default",
        queue_high_name="opf-high",
        job_timeout_seconds=60,
        result_ttl_seconds=60,
        failure_ttl_seconds=60,
        worker_name="test-worker",
    )


@pytest.fixture
def client(settings: ServerSettings):
    backend = FakeBackend()
    app = create_app(settings=settings, queue_backend=backend)
    app.config["TESTING"] = True
    return app.test_client(), backend


def _headers() -> dict[str, str]:
    return {"X-API-Key": "secret"}


def test_settings_leave_checkpoint_unset_for_default_download(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    monkeypatch.delenv("OPF_CHECKPOINT", raising=False)
    settings = ServerSettings.from_env()
    assert settings.checkpoint_path is None
    assert settings.effective_checkpoint_path == str(DEFAULT_MODEL_PATH.expanduser())


def test_auth_required(client):
    test_client, _backend = client
    response = test_client.post("/v1/jobs/text", json={"text": "hello"})
    assert response.status_code == 401


def test_redact_text_returns_200_when_job_finishes_immediately(client):
    test_client, _backend = client
    response = test_client.post(
        "/v1/redact/text",
        headers=_headers(),
        json={"text": "hello", "wait_timeout_seconds": 0.01},
    )
    assert response.status_code == 200
    assert response.get_json()["text"] == "hello"


def test_redact_text_returns_202_when_job_does_not_finish(client):
    test_client, _backend = client
    response = test_client.post(
        "/v1/redact/text",
        headers=_headers(),
        json={"text": "slow", "wait_timeout_seconds": 0.0},
    )
    assert response.status_code == 202
    payload = response.get_json()
    assert payload["job_id"].startswith("text-")


def test_redact_text_returns_structured_failure(client):
    test_client, _backend = client
    response = test_client.post(
        "/v1/redact/text",
        headers=_headers(),
        json={"text": "fail", "wait_timeout_seconds": 0.01},
    )
    assert response.status_code == 500
    assert response.get_json()["error"]["code"] == "job_failed"


def test_text_job_status_and_result_endpoints(client):
    test_client, _backend = client
    create_response = test_client.post(
        "/v1/jobs/text",
        headers=_headers(),
        json={"text": "hello"},
    )
    assert create_response.status_code == 202
    job_id = create_response.get_json()["job_id"]

    status_response = test_client.get(f"/v1/jobs/{job_id}", headers=_headers())
    assert status_response.status_code == 200
    assert status_response.get_json()["status"] in {"queued", "finished"}

    result_response = test_client.get(f"/v1/jobs/{job_id}/result", headers=_headers())
    assert result_response.status_code == 200
    assert result_response.get_json()["source"]["kind"] == "text"


def test_document_job_uploads_file_and_enqueues(client):
    test_client, backend = client
    response = test_client.post(
        "/v1/jobs/document",
        headers=_headers(),
        data={"file": (BytesIO(b"hello"), "sample.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 202
    assert backend.last_document_payload is not None
    saved_path = Path(backend.last_document_payload["file_path"])
    assert saved_path.is_file()
    assert saved_path.read_text(encoding="utf-8") == "hello"


def test_document_job_rejects_unsupported_extension(client):
    test_client, _backend = client
    response = test_client.post(
        "/v1/jobs/document",
        headers=_headers(),
        data={"file": (BytesIO(b"hello"), "sample.exe")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 415


def test_healthz_reports_not_ready_without_worker(settings: ServerSettings):
    backend = FakeBackend()
    backend.health["worker_count"] = 0
    app = create_app(settings=settings, queue_backend=backend)
    client = app.test_client()
    response = client.get("/healthz")
    assert response.status_code == 503
    assert response.get_json()["ready"] is False


def test_healthz_reports_not_ready_without_checkpoint(settings: ServerSettings):
    backend = FakeBackend()
    missing_settings = ServerSettings(
        api_key=settings.api_key,
        redis_url=settings.redis_url,
        checkpoint_path=str(Path(settings.upload_dir) / "missing-checkpoint"),
        upload_dir=settings.upload_dir,
        default_output_mode=settings.default_output_mode,
        default_decode_mode=settings.default_decode_mode,
        sync_wait_timeout_seconds=settings.sync_wait_timeout_seconds,
        sync_poll_interval_seconds=settings.sync_poll_interval_seconds,
        max_upload_mb=settings.max_upload_mb,
        text_rate_limit=settings.text_rate_limit,
        text_job_rate_limit=settings.text_job_rate_limit,
        document_job_rate_limit=settings.document_job_rate_limit,
        status_rate_limit=settings.status_rate_limit,
        rate_limit_storage_uri=settings.rate_limit_storage_uri,
        queue_default_name=settings.queue_default_name,
        queue_high_name=settings.queue_high_name,
        job_timeout_seconds=settings.job_timeout_seconds,
        result_ttl_seconds=settings.result_ttl_seconds,
        failure_ttl_seconds=settings.failure_ttl_seconds,
        worker_name=settings.worker_name,
    )
    app = create_app(settings=missing_settings, queue_backend=backend)
    client = app.test_client()
    response = client.get("/healthz")
    assert response.status_code == 503
    assert response.get_json()["checkpoint"] is False


def test_text_rate_limit_is_enforced(tmp_path: Path):
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    settings = ServerSettings(
        api_key="secret",
        redis_url="redis://unused",
        checkpoint_path=str(checkpoint_path),
        upload_dir=str(tmp_path / "uploads"),
        default_output_mode="typed",
        default_decode_mode="viterbi",
        sync_wait_timeout_seconds=0.0,
        sync_poll_interval_seconds=0.0,
        max_upload_mb=1,
        text_rate_limit="2/minute",
        text_job_rate_limit="20/minute",
        document_job_rate_limit="5/minute",
        status_rate_limit="120/minute",
        rate_limit_storage_uri="memory://",
        queue_default_name="opf-default",
        queue_high_name="opf-high",
        job_timeout_seconds=60,
        result_ttl_seconds=60,
        failure_ttl_seconds=60,
        worker_name="test-worker",
    )
    app = create_app(settings=settings, queue_backend=FakeBackend())
    client = app.test_client()
    for _ in range(2):
        response = client.post(
            "/v1/redact/text",
            headers=_headers(),
            json={"text": "slow", "wait_timeout_seconds": 0.0},
        )
        assert response.status_code == 202
    response = client.post(
        "/v1/redact/text",
        headers=_headers(),
        json={"text": "slow", "wait_timeout_seconds": 0.0},
    )
    assert response.status_code == 429
