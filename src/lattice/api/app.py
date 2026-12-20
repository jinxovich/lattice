"""Приложение FastAPI."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from lattice.api.jobs import Job, JobStatus, JobStore
from lattice.core import CaseSpec, StructuredGrid
from lattice.core.grid import FloatArray, material_mask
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
    """Одна принятая точка проката — строка журнала прыжков."""

    blocks: float = Field(description="Сколько циклов пройдено к этому моменту")
    damage_max: float = Field(description="Максимум повреждённости по пластине")
    compliance_ratio: float = Field(description="Податливость относительно исходной")
    step: float = Field(description="Длина принятого прыжка, циклов")
    local_error: float = Field(description="Оценка локальной ошибки этого прыжка")


class FieldMaps(BaseModel):
    """Поля в конце расчёта, по узлам сетки: строки сверху вниз, столбцы слева направо.

    Отдаются вместе с маской материала: без неё клиент не отличит узел внутри
    отверстия от целого материала с нулевой повреждённостью.
    """

    resolution: int
    damage: list[list[float]]
    temperature: list[list[float]]
    material: list[list[float]] = Field(description="1 — тело, 0 — отверстие")


class RunResult(BaseModel):
    """Результат расчёта.

    ``blocks_to_criterion`` пуст, когда за отведённый бюджет критерий не достигнут:
    это законный исход, а не сбой, и клиент обязан его показать словами.
    """

    spec_hash: str
    blocks_to_criterion: float | None
    reached_criterion: bool
    stop_reason: str
    block_evaluations: int
    rejected_steps: int
    seconds: float
    trajectory: list[TrajectoryPoint]
    fields: FieldMaps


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


def _rows(field: FloatArray, digits: int) -> list[list[float]]:
    """Поле сетки в обычные списки: JSON не знает массивов numpy.

    Округление здесь не косметика — оно срезает ответ вдвое, а показывать больше
    знаков, чем несёт сетка из 25 узлов, значило бы изображать мнимую точность.
    """
    return [[round(float(value), digits) for value in row] for row in field]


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

    final = result.final_state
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
                step=sample.step,
                local_error=sample.local_error,
            )
            for sample in result.trajectory
        ],
        fields=FieldMaps(
            resolution=grid.nx,
            damage=_rows(grid.as_scalar_field(final.damage), digits=4),
            temperature=_rows(grid.as_scalar_field(final.temperature), digits=2),
            material=_rows(
                material_mask(grid, spec.geometry, spec.mesh.interface_fraction),
                digits=3,
            ),
        ),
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
