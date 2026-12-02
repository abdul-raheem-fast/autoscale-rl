"""Config loading + observation construction shared by the API.

The 7-d observation MUST match `autoscale_rl.simulator.TrafficEnv._obs`
exactly — the policy was trained on that state vector, so serving must not
invent a different normalisation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

STATE_DIM = 7


def load_env_config(config_dir: str | Path) -> dict:
    """Load the DVC-versioned simulator config (configs/env_params.json)."""
    path = Path(config_dir) / "env_params.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `dvc pull` (or `dvc repro`) so the serving "
            "config produced by the pipeline is available.")
    env = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in ("traffic", "max_instances", "sla_latency_ms",
                           "service_rate_per_instance") if k not in env]
    if missing:
        raise ValueError(f"env_params.json is missing keys: {missing}")
    return env


def load_reference_stats(config_dir: str | Path) -> dict | None:
    """Drift reference distribution emitted by the baseline pipeline stage."""
    path = Path(config_dir) / "reference_stats.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_observation(obs, env: dict) -> np.ndarray:
    """Convert raw service signals into the trained policy's observation."""
    p99_rate = max(1.0, float(env["traffic"]["p99_rate_per_minute"]))
    queue_norm = p99_rate
    sla = max(1.0, float(env["sla_latency_ms"]))
    max_instances = max(1, int(env["max_instances"]))

    def get(name):
        return obs[name] if isinstance(obs, dict) else getattr(obs, name)

    rate = max(0.0, float(get("request_rate")))
    p95 = max(0.0, float(get("p95_latency_ms")))
    util = max(0.0, float(get("utilization")))
    queue = max(0.0, float(get("queue_length")))
    instances = max(1, int(get("active_instances")))
    tod = int(get("minute_of_day")) / 1440.0

    return np.array([
        min(1.0, rate / p99_rate),
        min(1.0, p95 / (3.0 * sla)),
        min(1.0, util),
        min(1.0, queue / queue_norm),
        instances / max_instances,
        np.sin(2.0 * np.pi * tod),
        np.cos(2.0 * np.pi * tod),
    ], dtype=np.float32)
