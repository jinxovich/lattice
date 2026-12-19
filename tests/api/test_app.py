"""Тесты HTTP-слоя: контракт, валидация, фоновые задачи, кеш."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from lattice.api import app as module
from lattice.api.app import FieldMaps, RunResult, app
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
    def test_trajectory_carries_step_and_error_for_the_journal(self, client: TestClient) -> None:
        """Журнал прыжков в протоколе строится из длины шага и локальной ошибки."""
        job = wait_for(client, client.post("/runs", json=SMALL_MESH).json()["id"])
        points = job["result"]["trajectory"]

        assert all(point["step"] > 0 for point in points)
        assert all(point["local_error"] >= 0 for point in points)

    @pytest.mark.slow
    def test_fields_match_the_mesh_and_mark_the_hole(self, client: TestClient) -> None:
        """Карты бессмысленны без маски: ноль повреждённости в отверстии — не целый материал."""
        job = wait_for(client, client.post("/runs", json=SMALL_MESH).json()["id"])
        fields = job["result"]["fields"]
        size = fields["resolution"]

        for name in ("damage", "temperature", "material"):
            assert len(fields[name]) == size
            assert all(len(row) == size for row in fields[name])

        assert min(min(row) for row in fields["material"]) == pytest.approx(0.0)
        assert max(max(row) for row in fields["material"]) == pytest.approx(1.0)

    def test_undetermined_lifetime_is_allowed_in_the_contract(self) -> None:
        """Критерий не достигнут — движок отдаёт пустой ресурс, и ответ обязан его пережить."""
        result = RunResult(
            spec_hash="0" * 16,
            blocks_to_criterion=None,
            reached_criterion=False,
            stop_reason="исчерпан лимит блоков",
            block_evaluations=3,
            rejected_steps=0,
            seconds=0.1,
            trajectory=[],
            fields=FieldMaps(
                resolution=1,
                damage=[[0.0]],
                temperature=[[293.15]],
                material=[[1.0]],
            ),
        )

        assert result.blocks_to_criterion is None

    @pytest.mark.slow
    def test_failed_job_reports_error_instead_of_hanging(self, client: TestClient) -> None:
        """Поломка внутри расчёта не должна оставлять задачу вечно в состоянии «считаю»."""
        store = module.JobStore(compute=lambda spec: 1 / 0)
        job = store.submit(CaseSpec.model_validate(SMALL_MESH))
        deadline = time.monotonic() + 10
        while store.get(job.id).status == "queued" and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)

        assert store.get(job.id).status == "failed"
        assert "division" in (store.get(job.id).error or "")
