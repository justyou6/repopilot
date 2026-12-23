from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health_and_dataset():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["dataset"]["train"]["count"] == 1500
        assert body["dataset"]["test"]["count"] == 1500


def test_examples_and_home_page():
    with TestClient(app) as client:
        r = client.get("/api/examples")
        assert r.status_code == 200
        examples = r.json()["examples"]
        assert len(examples) == 8
        assert {"repo", "title", "body"} <= set(examples[0])

        home = client.get("/")
        assert home.status_code == 200
        assert "RepoPilot" in home.text


def test_validation_rejects_empty_title():
    with TestClient(app) as client:
        r = client.post("/api/triage", json={"repo": "acme/app", "title": "", "body": "x"})
        assert r.status_code == 422
