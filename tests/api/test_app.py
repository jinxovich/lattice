"""Тесты HTTP-слоя: контракт, валидация, фоновые задачи, кеш."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from lattice.api.app import app
from lattice.core import CaseSpec

SMALL_MESH = {"mesh": {"resolution": 17}}


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def wait_for(client: TestClient, job_id: str, timeout: float = 120.0) -> dict[str, object]:
    """Опрашивать задачу, пока она не закончится, — как это будет делать фронт."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/runs/{job_id}").json()
        if job["status"] in {"done", "failed"}:
            return job
        time.sleep(0.1)
    raise AssertionError(f"Задача {job_id} не закончилась за {timeout} с")


class TestHealth:
    def test_health_reports_ok(self, client: TestClient) -> None:
        assert client.get("/health").json() == {"status": "ok"}


class TestSchema:
    def test_schema_matches_case_spec(self, client: TestClient) -> None:
        """Схема отдаётся из модели, а не пишется руками — иначе фронт разойдётся с солвером."""
        assert client.get("/schema").json() == CaseSpec.model_json_schema()

    def test_schema_carries_defaults_and_hints(self, client: TestClient) -> None:
        """Форма строится из description и default, поэтому они обязаны доезжать."""
        material = client.get("/schema").json()["$defs"]["MaterialParams"]["properties"]
        assert material["youngs_modulus"]["default"] == pytest.approx(2.0e11)
        assert "description" in material["youngs_modulus"]


class TestValidation:
    def test_invalid_poisson_ratio_is_rejected(self, client: TestClient) -> None:
        """Границы живут в CaseSpec: HTTP-слой их не дублирует, но обязан соблюдать."""
        body = {"material": {"poisson_ratio": 0.7}}
        assert client.post("/runs", json=body).status_code == 422

    def test_hole_larger_than_plate_is_rejected(self, client: TestClient) -> None:
        body = {"geometry": {"width": 0.1, "height": 0.1, "hole_radius": 0.09}}
        assert client.post("/runs", json=body).status_code == 422

    def test_too_fine_mesh_is_rejected_with_explanation(self, client: TestClient) -> None:
        """Предел по сетке — решение интерфейса, а не физики: человек не ждёт минутами."""
        response = client.post("/runs", json={"mesh": {"resolution": 128}})
        assert response.status_code == 422
        assert "128" in response.json()["detail"]

    def test_unknown_job_is_not_found(self, client: TestClient) -> None:
        assert client.get("/runs/несуществующая").status_code == 404


class TestJobs:
    def test_submit_returns_ticket_immediately(self, client: TestClient) -> None:
        """Клиент получает номер задачи, а не ждёт конца расчёта."""
        response = client.post("/runs", json=SMALL_MESH)
        assert response.status_code == 202

        job = response.json()
        assert job["status"] in {"queued", "running", "done"}
        assert job["spec_hash"] == CaseSpec.model_validate(SMALL_MESH).content_hash()

    @pytest.mark.slow
    def test_job_finishes_with_result_and_cost(self, client: TestClient) -> None:
        job = wait_for(client, client.post("/runs", json=SMALL_MESH).json()["id"])
        assert job["status"] == "done"

        result = job["result"]
        assert result["blocks_to_criterion"] > 0
        assert result["block_evaluations"] >= len(result["trajectory"])

    @pytest.mark.slow
    def test_trajectory_grows_monotonically(self, client: TestClient) -> None:
        """Податливость только растёт: повреждение не залечивается."""
        job = wait_for(client, client.post("/runs", json=SMALL_MESH).json()["id"])
        ratios = [point["compliance_ratio"] for point in job["result"]["trajectory"]]
        assert ratios == sorted(ratios)

    @pytest.mark.slow
    def test_same_spec_is_served_from_cache(self, client: TestClient) -> None:
        """Кеш по content_hash: одинаковая постановка не считается дважды."""
        first = wait_for(client, client.post("/runs", json=SMALL_MESH).json()["id"])

        repeat = client.post("/runs", json=SMALL_MESH).json()
        assert repeat["from_cache"] is True
        assert repeat["status"] == "done"
        assert repeat["result"]["blocks_to_criterion"] == first["result"]["blocks_to_criterion"]

    @pytest.mark.slow
    def test_failed_job_reports_error_instead_of_hanging(self, client: TestClient) -> None:
        """Поломка внутри расчёта не должна оставлять задачу вечно в состоянии «считаю»."""
        from lattice.api import app as module

        store = module.JobStore(compute=lambda spec: 1 / 0)
        job = store.submit(CaseSpec.model_validate(SMALL_MESH))
        deadline = time.monotonic() + 10
        while store.get(job.id).status == "queued" and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)

        assert store.get(job.id).status == "failed"
        assert "division" in (store.get(job.id).error or "")