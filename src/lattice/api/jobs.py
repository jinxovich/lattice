"""Очередь расчётов: постановка уходит в фон, клиент опрашивает состояние.

Расчёт занимает секунды и десятки секунд, поэтому держать на нём HTTP-соединение
нельзя. Результаты кешируются по ``content_hash`` постановки: одинаковая по смыслу
задача не считается дважды.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum

from lattice.core import CaseSpec


class JobStatus(StrEnum):
    """Состояние задачи, как его видит клиент."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Job:
    """Одна постановка в работе."""

    id: str
    spec_hash: str
    status: JobStatus = JobStatus.QUEUED
    result: object | None = None
    error: str | None = None
    submitted_at: float = field(default_factory=time.monotonic)
    seconds: float | None = None
    from_cache: bool = False


class JobStore:
    """Журнал задач и кеш результатов. Живёт в памяти процесса."""

    def __init__(self, compute: Callable[[CaseSpec], object], workers: int = 2) -> None:
        self._compute = compute
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._cache: dict[str, object] = {}

    def submit(self, spec: CaseSpec) -> Job:
        """Поставить постановку в очередь или отдать готовый ответ из кеша."""
        spec_hash = spec.content_hash()
        job = Job(id=uuid.uuid4().hex[:12], spec_hash=spec_hash)

        with self._lock:
            cached = self._cache.get(spec_hash)
            if cached is not None:
                job.status = JobStatus.DONE
                job.result = cached
                job.seconds = 0.0
                job.from_cache = True
            self._jobs[job.id] = job

        if not job.from_cache:
            self._pool.submit(self._run, job.id, spec)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _run(self, job_id: str, spec: CaseSpec) -> None:
        """Выполняется в отдельном потоке: занимает секунды, HTTP его не ждёт."""
        self._set(job_id, status=JobStatus.RUNNING)
        started = time.monotonic()
        try:
            result = self._compute(spec)
        except Exception as error:
            self._set(
                job_id,
                status=JobStatus.FAILED,
                error=str(error),
                seconds=time.monotonic() - started,
            )
            return

        with self._lock:
            self._cache[spec.content_hash()] = result
        self._set(
            job_id,
            status=JobStatus.DONE,
            result=result,
            seconds=time.monotonic() - started,
        )

    def _set(self, job_id: str, **fields: object) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for name, value in fields.items():
                setattr(job, name, value)
