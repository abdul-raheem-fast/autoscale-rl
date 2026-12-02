"""FastAPI inference service for the AutoScale-RL autoscaling policy.

Endpoints
---------
GET  /health    liveness + model status (always 200 while the process is up)
GET  /ready     readiness (503 until model + config are loaded)
POST /predict   one scaling decision from raw service signals
GET  /drift     PSI/KS drift report over the rolling serving window
POST /retrain   fire the retraining pipeline hook (GitHub dispatch / webhook / queue)
GET  /metrics   Prometheus exposition format
GET  /model     loaded-model metadata
GET  /docs      OpenAPI UI

Observability
-------------
* prometheus_client metrics (requests, latency, predictions by action, drift
  gauges, retrain counters) scraped by the bundled Prometheus/Grafana stack;
* one structured JSON log line per request on stdout.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                               generate_latest)

from .drift import DriftMonitor
from .features import build_observation, load_env_config, load_reference_stats
from .logging_utils import configure_logging, log_event
from .model_store import load_policy
from .retrain import trigger_retrain
from .schemas import ModelInfo, Observation, Prediction, RetrainRequest, RetrainResponse

ACTION_NAMES = {0: "scale_down", 1: "hold", 2: "scale_up"}

REQUESTS = Counter("autoscale_http_requests_total", "HTTP requests by path and status",
                   ["method", "path", "status"])
LATENCY = Histogram("autoscale_http_request_latency_seconds", "HTTP request latency",
                    ["path"], buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("autoscale_predictions_total", "Scaling decisions by action", ["action"])
MODEL_LOADED = Gauge("autoscale_model_loaded", "1 when a policy checkpoint is loaded")
DRIFT_DETECTED = Gauge("autoscale_drift_detected", "1 when the drift monitor flags drift")
DRIFT_PSI = Gauge("autoscale_drift_psi", "PSI per monitored feature", ["feature"])
RETRAIN_REQUESTS = Counter("autoscale_retrain_requests_total", "Retrain triggers by mode", ["mode"])
Q_SPREAD = Gauge("autoscale_last_q_spread", "max(Q)-min(Q) of the last decision")


def create_app() -> FastAPI:
    configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
    logger = logging.getLogger("autoscale.api")
    config_dir = Path(os.environ.get("CONFIG_DIR", "configs"))
    cooldown = float(os.environ.get("RETRAIN_COOLDOWN_SECONDS", "300"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started = time.time()
        app.state.env = {}
        app.state.model = None
        app.state.model_error = None
        app.state.last_retrain = 0.0

        try:
            app.state.env = load_env_config(config_dir)
        except Exception as exc:  # noqa: BLE001 - serve degraded, never crash the process
            app.state.model_error = f"config: {exc}"
            logger.error("config load failed: %s", exc)

        try:
            app.state.model = load_policy()
            MODEL_LOADED.set(1)
        except Exception as exc:  # noqa: BLE001
            app.state.model_error = f"model: {exc}"
            MODEL_LOADED.set(0)
            logger.error("model load failed: %s", exc)

        reference = load_reference_stats(config_dir)
        app.state.drift = DriftMonitor(reference)
        log_event(logger, "startup",
                  model_loaded=app.state.model is not None,
                  model_source=(app.state.model.source if app.state.model else None),
                  reference_loaded=reference is not None)
        yield

    app = FastAPI(title="AutoScale-RL Policy API", version="0.2.0",
                  description="Safe RL autoscaling decisions for containerized services",
                  lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                       allow_headers=["*"])

    # ------------------------------------------------------------ middleware
    @app.middleware("http")
    async def observability(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        path = request.url.path
        REQUESTS.labels(request.method, path, str(response.status_code)).inc()
        LATENCY.labels(path).observe(elapsed)
        if path != "/metrics":
            fields = {"method": request.method, "path": path,
                      "status": response.status_code,
                      "duration_ms": round(elapsed * 1000, 3)}
            action = getattr(request.state, "action", None)
            if action:
                fields["action"] = action
            log_event(logger, "request", **fields)
        return response

    # ------------------------------------------------------------- endpoints
    @app.get("/", include_in_schema=False)
    def root():
        return {"service": "autoscale-rl-policy-api", "version": "0.2.0",
                "docs": "/docs", "health": "/health", "predict": "/predict"}

    @app.get("/health")
    def health():
        model = app.state.model
        return {
            "status": "ok" if model is not None else "degraded",
            "model_loaded": model is not None,
            "model": ModelInfo(**model.info()).model_dump() if model else None,
            "model_error": app.state.model_error,
            "uptime_seconds": round(time.time() - app.state.started, 1),
            "drift_window": app.state.drift.n if app.state.drift else 0,
            "env": {
                "max_instances": app.state.env.get("max_instances"),
                "sla_latency_ms": app.state.env.get("sla_latency_ms"),
                "service_rate_per_instance": app.state.env.get("service_rate_per_instance"),
            } if app.state.env else None,
        }

    @app.get("/ready")
    def ready():
        ok = app.state.model is not None and bool(app.state.env)
        payload = {"ready": ok, "model_loaded": app.state.model is not None,
                   "config_loaded": bool(app.state.env)}
        return JSONResponse(payload, status_code=200 if ok else 503)

    @app.post("/predict", response_model=Prediction)
    def predict(obs: Observation, request: Request):
        model = app.state.model
        if model is None:
            raise HTTPException(status_code=503,
                                detail=f"model not loaded: {app.state.model_error}")
        if not app.state.env:
            raise HTTPException(status_code=503, detail="serving config not loaded")

        state_vector = build_observation(obs, app.state.env)
        started = time.perf_counter()
        with torch.no_grad():
            q_values = model.net(torch.from_numpy(state_vector).unsqueeze(0))[0].cpu().numpy()
        inference_ms = (time.perf_counter() - started) * 1000.0

        action = int(np.argmax(q_values))
        request.state.action = ACTION_NAMES[action]
        PREDICTIONS.labels(ACTION_NAMES[action]).inc()
        Q_SPREAD.set(float(np.max(q_values) - np.min(q_values)))

        if app.state.drift is not None:
            app.state.drift.update({
                "arrivals": obs.request_rate,
                "p95_latency": obs.p95_latency_ms,
                "utilization": obs.utilization,
                "queue": obs.queue_length,
                "instances": obs.active_instances,
            })
            snapshot = app.state.drift.snapshot()
            DRIFT_DETECTED.set(1 if snapshot.get("drift_detected") else 0)
            for feature, values in snapshot.get("features", {}).items():
                DRIFT_PSI.labels(feature).set(values["psi"])

        return Prediction(
            action=action,
            action_name=ACTION_NAMES[action],
            q_values=[round(float(v), 6) for v in q_values],
            inference_latency_ms=round(inference_ms, 3),
            model=ModelInfo(**model.info()),
        )

    @app.get("/drift")
    def drift():
        if app.state.drift is None:
            return {"status": "unavailable", "drift_detected": False}
        return app.state.drift.snapshot()

    @app.post("/retrain", response_model=RetrainResponse, status_code=202)
    def retrain(body: RetrainRequest):
        now = time.time()
        remaining = cooldown - (now - app.state.last_retrain)
        if remaining > 0:
            raise HTTPException(status_code=429,
                                detail=f"retrain cooldown active ({remaining:.0f}s remaining)")
        result = trigger_retrain(body.reason)
        app.state.last_retrain = now
        RETRAIN_REQUESTS.labels(result["mode"]).inc()
        log_event(logger, "retrain_trigger", reason=body.reason, mode=result["mode"])
        return RetrainResponse(status="accepted", mode=result["mode"],
                               detail=result["detail"])

    @app.get("/model")
    def model_info():
        if app.state.model is None:
            raise HTTPException(status_code=503, detail=app.state.model_error)
        return {**app.state.model.info(),
                "env_config": app.state.env,
                "state_dim": 7, "action_space": ACTION_NAMES}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
