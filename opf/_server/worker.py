"""Worker entrypoint for running queued OPF jobs."""

from __future__ import annotations

from .backend import RedisQueueBackend
from .config import ServerSettings
from .tasks import preload_worker_state


def main() -> None:
    settings = ServerSettings.from_env()
    backend = RedisQueueBackend(settings)
    preload_worker_state()
    worker = backend.build_worker()
    worker.work(with_scheduler=False)
