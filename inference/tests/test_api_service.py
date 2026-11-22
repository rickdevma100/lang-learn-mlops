"""Unit tests for the lightweight per-school core API (src.api_service)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

with patch("inference.src.exam.storage.redis.Redis") as _mock_redis, patch(
    "inference.src.exam.text_pool.redis.Redis"
):
    from inference.src.api_service import app

client = TestClient(app)


def test_health_and_metrics() -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "lang_learn_user_feedback_total" in m.text


def test_feedback_validation_and_recording() -> None:
    bad = client.post(
        "/feedback",
        json={"endpoint": "scenario_dialogue", "language": "German", "level": "A2", "rating": "maybe"},
    )
    assert bad.status_code == 200
    assert "error" in bad.json()

    good = client.post(
        "/feedback",
        json={"endpoint": "scenario_dialogue", "language": "German", "level": "A2", "rating": "up"},
    )
    assert good.status_code == 200
    assert good.json()["status"] == "recorded"


def test_pool_stats_and_exam_crud() -> None:
    mock_pool = MagicMock()
    mock_pool.get_pool_stats.return_value = {"lesen_teil1": 5, "lesen_teil2": 4, "lesen_teil3": 3, "lesen_teil4": 3}

    with patch("inference.src.api_service._get_text_pool", return_value=mock_pool):
        res = client.post("/pool_stats")
        assert res.status_code == 200
        assert res.json()["success"] is True
        assert res.json()["stats"]["lesen_teil1"] == 5

    mock_orch = MagicMock()
    mock_orch.list_saved_papers.return_value = [{"paper_id": "p1", "module": "lesen"}]
    mock_orch.load_saved_paper.return_value = {"paper_id": "p1", "module": "lesen", "teils": {}}
    mock_orch.delete_saved_paper.return_value = True
    mock_orch.get_history.return_value = [{"submission_id": "s1", "passed": True}]

    with patch("inference.src.api_service._get_orchestrator", return_value=mock_orch):
        assert client.post("/exam_saved_papers", json={}).json()["papers"][0]["paper_id"] == "p1"
        assert client.post("/exam_load_paper", json={"paper_id": "p1"}).json()["found"] is True
        assert client.post("/exam_delete_paper", json={"paper_id": "p1"}).json()["success"] is True
        assert client.get("/exam_history").json()["history"][0]["submission_id"] == "s1"


def test_lesen_evaluate_deterministic() -> None:
    mock_orch = MagicMock()
    mock_orch.storage.get_paper.return_value = {
        "paper_id": "p-lesen",
        "module": "lesen",
        "level": "A2",
        "answer_key": {"answer_key": {str(i): "a" for i in range(1, 21)}, "explanations": {}},
    }

    with patch("inference.src.api_service._get_orchestrator", return_value=mock_orch):
        res = client.post(
            "/exam_evaluate",
            json={"paper_id": "p-lesen", "module": "lesen", "answers": {str(i): "a" for i in range(1, 21)}},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["passed"] is True
        assert body["module_score"] == 25.0
        mock_orch.storage.store_submission.assert_called_once()
        mock_orch.storage.mark_paper_completed.assert_called_once_with("p-lesen")
