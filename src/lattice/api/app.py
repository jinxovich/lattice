"""Приложение FastAPI."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from lattice.api.jobs import Job, JobStatus, JobStore
from lattice.core import CaseSpec, StructuredGrid
from lattice.multiscale import BlockEvaluator, LifetimeEngine
from lattice.solver import FemSpace

MAX_INTERACTIVE_RESOLUTION = 49

app = FastAPI(title="lattice API", version="0.1.0")

# Фронт на dev-сервере Vite живёт на другом порту, и браузер по умолчанию
# запрещает такие запросы. Разрешаем только адреса разработки.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TrajectoryPoint(BaseModel):
    """Одна принятая точка проката."""

    blocks: float = Field(description="Сколько циклов пройдено к этому моменту")
    damage_max: float = Field(description="Максимум повреждённости по пластине")
    compliance_ratio: float = Field(description="Податливость относительно исходной")


class RunResult(BaseModel):
    """Результат расчёта."""

    spec_hash: str
    blocks_to_criterion: float
    reached_criterion: bool
    stop_reason: str
    block_evaluations: int
    rejected_steps: int
    seconds: float
    trajectory: list[TrajectoryPoint]


class JobView(BaseModel):
    """Состояние задачи для клиента."""

    id: str
    spec_hash: str
    status: JobStatus
    from_cache: bool
    seconds: float | None = None
    result: RunResult | None = None
    error: str | None = None


def _view(job: Job) -> JobView:
    return JobView(
        id=job.id,
        spec_hash=job.spec_hash,
        status=job.status,
        from_cache=job.from_cache,
        seconds=job.seconds,
        result=job.result if isinstance(job.result, RunResult) else None,
        error=job.error,
    )


def solve(spec: CaseSpec) -> RunResult:
    """Синхронный расчёт: зовётся из фонового потока, HTTP об этом не знает."""
    grid = StructuredGrid(
        nx=spec.mesh.resolution,
        ny=spec.mesh.resolution,
        width=spec.geometry.width,
        height=spec.geometry.height,
    )
    engine = LifetimeEngine(BlockEvaluator.build(FemSpace.from_grid(grid), spec))

    started = time.monotonic()
    result = engine.run()
    seconds = time.monotonic() - started

    return RunResult(
        spec_hash=spec.content_hash(),
        blocks_to_criterion=result.blocks_to_criterion,
        reached_criterion=result.reached_criterion,
        stop_reason=result.stop_reason,
        block_evaluations=result.block_evaluations,
        rejected_steps=result.rejected_steps,
        seconds=seconds,
        trajectory=[
            TrajectoryPoint(
                blocks=sample.blocks,
                damage_max=sample.damage_max,
                compliance_ratio=sample.compliance_ratio,
            )
            for sample in result.trajectory
        ],
    )


store = JobStore(compute=solve)


@app.get("/health")
def health() -> dict[str, str]:
    """Проверка живости: фронт должен отличать «сервер лёг» от «расчёт долгий»."""
    return {"status": "ok"}


@app.get("/schema")
def schema() -> dict[str, object]:
    """JSON-схема постановки — источник правды для формы и типов фронтенда."""
    return CaseSpec.model_json_schema()


@app.post("/runs", status_code=202)
def create_run(spec: CaseSpec) -> JobView:
    """Принять постановку в работу и сразу вернуть номер задачи."""
    if spec.mesh.resolution > MAX_INTERACTIVE_RESOLUTION:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Сетка {spec.mesh.resolution} слишком подробна, "
                f"предел {MAX_INTERACTIVE_RESOLUTION}"
            ),
        )
    return _view(store.submit(spec))


@app.get("/runs/{job_id}")
def read_run(job_id: str) -> JobView:
    """Узнать состояние задачи и забрать результат, когда он готов."""
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Задача {job_id} не найдена")
    return _view(job)
