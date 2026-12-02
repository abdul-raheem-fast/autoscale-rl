"""End-to-end tests for the FastAPI inference service.

The tests build a tiny random policy checkpoint and a temporary config dir so
they never depend on DVC artifacts, the MLflow registry, or the network.
"""
from __future__ import annotations

import json

import pytest
import torch
from fastapi.testclient import TestClient

from autoscale_rl.dqn import QNet


def _write_checkpoint(path, state_dim=7, action_dim=3, hidden=(16, 16)):
    net = QNet(state_dim, action_dim, list(hidden))
    torch.save({
        "state_dict": net.state_dict(),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "hidden_sizes": list(hidden),
        "meta": {"mlflow_run_id": "test-run"},
    }, path)


def _write_configs(config_dir):
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "env_params.json").write_text(json.dumps({
        "name": "test-sim",
        "max_instances": 8,
        "min_instances": 1,
        "sla_latency_ms": 300.0,
        "service_rate_per_instance": 25.0,
        "traffic": {"p99_rate_per_minute": 145.0, "mean_rate_per_minute": 48.0},
    }), encoding="utf-8")

    features = {}
    for name in ("arrivals", "p95_latency", "utilization", "queue", "instances"):
        features[name] = {
            "mean": 10.0, "std": 1.0, "min": 0.0, "max": 20.0,
            "edges": [0.0, 5.0, 10.0, 15.0, 20.0],
            "props": [0.25, 0.25, 0.25, 0.25],
            "sample": list(range(0, 20)),
        }
    (config_dir / "reference_stats.json").write_text(json.dumps({
        "created_from": "test", "n_minutes": 100, "features": features,
    }), encoding="utf-8")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    _write_configs(config_dir)
    checkpoint = tmp_path / "dqn_policy.pt"
    _write_checkpoint(checkpoint)

    monkeypatch.setenv("CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("DEFAULT_MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("RETRAIN_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("RETRAIN_COOLDOWN_SECONDS", "0")
    for name in ("GITHUB_REPO", "GITHUB_TOKEN", "RETRAIN_WEBHOOK_URL"):
        monkeypatch.delenv(name, raising=False)

    from autoscale_rl.serving.app import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


PAYLOAD = {
    "request_rate": 80.0,
    "p95_latency_ms": 180.0,
    "utilization": 0.7,
    "queue_length": 12.0,
    "active_instances": 2,
    "minute_of_day": 720,
}


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model"]["source"].startswith("local:")
    assert body["env"]["max_instances"] == 8


def test_ready_is_ok_when_model_and_config_are_loaded(client):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"ready": True, "model_loaded": True, "config_loaded": True}


def test_predict_returns_a_valid_scaling_action(client):
    response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["action"] in (0, 1, 2)
    assert body["action_name"] in ("scale_down", "hold", "scale_up")
    assert len(body["q_values"]) == 3
    assert body["inference_latency_ms"] >= 0.0


def test_predict_rejects_invalid_payload(client):
    bad = {**PAYLOAD, "request_rate": -5}
    assert client.post("/predict", json=bad).status_code == 422


def test_model_metadata_exposes_state_and_action_space(client):
    body = client.get("/model").json()
    assert body["state_dim"] == 7
    assert body["action_space"]["2"] == "scale_up"


def test_metrics_endpoint_uses_prometheus_format(client):
    client.post("/predict", json=PAYLOAD)
    text = client.get("/metrics").text
    assert "autoscale_http_requests_total" in text
    assert "autoscale_predictions_total" in text
    assert "autoscale_model_loaded" in text


def test_drift_endpoint_warms_up_then_reports_ok(client):
    first = client.get("/drift").json()
    assert first["status"] == "insufficient_data"

    for _ in range(35):
        client.post("/predict", json=PAYLOAD)

    drift = client.get("/drift").json()
    assert drift["status"] == "ok"
    assert drift["window"] >= 30
    assert "arrivals" in drift["features"]
    assert "arrivals" in drift["ks"]


def test_retrain_falls_back_to_local_queue(client, tmp_path):
    response = client.post("/retrain", json={"reason": "drift-test"})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "accepted"
    assert body["mode"] == "local-queue"
    queued = list((tmp_path / "queue").glob("retrain_*.json"))
    assert len(queued) == 1
    assert json.loads(queued[0].read_text(encoding="utf-8"))["reason"] == "drift-test"


def test_api_degrades_gracefully_without_a_model(tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    _write_configs(config_dir)
    missing = tmp_path / "does-not-exist.pt"
    monkeypatch.setenv("CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("MODEL_PATH", str(missing))
    monkeypatch.setenv("DEFAULT_MODEL_PATH", str(missing))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    from autoscale_rl.serving.app import create_app

    with TestClient(create_app()) as degraded:
        health = degraded.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert degraded.get("/ready").status_code == 503
        assert degraded.post("/predict", json=PAYLOAD).status_code == 503
