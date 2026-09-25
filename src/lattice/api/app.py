"""Приложение FastAPI."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lattice.core import CaseSpec, StructuredGrid
from lattice.multiscale import BlockEvaluator, LifetimeEngine
from lattice.solver import FemSpace

MAX_INTERACTIVE_RESOLUTION = 49

app = FastAPI(title="lattice API", version="0.1.0")


class TrajectoryPoint(BaseModel):
    """Одна принятая точка проката."""

    blocks: float = Field(description="Сколько циклов пройдено к этому моменту")
    damage_max: float = Field(description="Максимум повреждённости по пластине")
    compliance_ratio: float = Field(description="Податливость относительно исходной")


class RunResult(BaseModel):
    """Ответ на запуск расчёта."""

    spec_hash: str
    blocks_to_criterion: float
    reached_criterion: bool
    stop_reason: str
    block_evaluations: int
    rejected_steps: int
    seconds: float
    trajectory: list[TrajectoryPoint]


@app.get("/health")
def health() -> dict[str, str]:
    """Проверка живости: фронт должен отличать «сервер лёг» от «расчёт долгий»."""
    return {"status": "ok"}


@app.get("/schema")
def schema() -> dict[str, object]:
    """JSON-схема постановки — источник правды для формы и типов фронтенда."""
    return CaseSpec.model_json_schema()


@app.post("/runs")
def create_run(spec: CaseSpec) -> RunResult:
    """Посчитать ресурс для присланной постановки и вернуть результат."""
    if spec.mesh.resolution > MAX_INTERACTIVE_RESOLUTION:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Сетка {spec.mesh.resolution} слишком подробна для синхронного "
                f"расчёта, предел {MAX_INTERACTIVE_RESOLUTION}"
            ),
        )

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
