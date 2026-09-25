"""Тесты HTTP-слоя: контракт, валидация, предохранитель по сетке."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from lattice.api.app import app
from lattice.core import CaseSpec


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


class TestHealth:
    def test_health_reports_ok(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestSchema:
    def test_schema_matches_case_spec(self, client: TestClient) -> None:
        """Схема отдаётся из модели, а не пишется руками — иначе фронт разойдётся с солвером."""
        assert client.get("/schema").json() == CaseSpec.model_json_schema()

    def test_schema_carries_defaults_and_hints(self, client: TestClient) -> None:
        """Форма строится из description и default, поэтому они обязаны доезжать."""
        material = client.get("/schema").json()["$defs"]["MaterialParams"]["properties"]
        assert material["youngs_modulus"]["default"] == pytest.approx(2.0e11)
        assert "description" in material["youngs_modulus"]


class TestRunValidation:
    def test_invalid_poisson_ratio_is_rejected(self, client: TestClient) -> None:
        """Границы живут в CaseSpec: HTTP-слой их не дублирует, но обязан соблюдать."""
        body = {"material": {"poisson_ratio": 0.7}, "mesh": {"resolution": 25}}
        assert client.post("/runs", json=body).status_code == 422

    def test_hole_larger_than_plate_is_rejected(self, client: TestClient) -> None:
        body = {"geometry": {"width": 0.1, "height": 0.1, "hole_radius": 0.09}}
        assert client.post("/runs", json=body).status_code == 422

    def test_too_fine_mesh_is_rejected_with_explanation(self, client: TestClient) -> None:
        """Синхронный расчёт ограничен по сетке, чтобы клиент не ждал минутами."""
        response = client.post("/runs", json={"mesh": {"resolution": 128}})
        assert response.status_code == 422
        assert "128" in response.json()["detail"]


@pytest.mark.slow
class TestRun:
    def test_run_returns_resource_and_cost(self, client: TestClient) -> None:
        body = {"mesh": {"resolution": 17, "interface_fraction": 0.3}}
        response = client.post("/runs", json=body)
        assert response.status_code == 200

        payload = response.json()
        assert payload["blocks_to_criterion"] > 0
        assert payload["block_evaluations"] >= len(payload["trajectory"])
        assert payload["spec_hash"] == CaseSpec.model_validate(body).content_hash()

    def test_trajectory_grows_monotonically(self, client: TestClient) -> None:
        """Податливость только растёт: повреждение не залечивается."""
        payload = client.post("/runs", json={"mesh": {"resolution": 17}}).json()
        ratios = [point["compliance_ratio"] for point in payload["trajectory"]]
        assert ratios == sorted(ratios)
