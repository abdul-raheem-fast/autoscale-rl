"""Unit tests for the PSI / KS drift monitor (no server required)."""
from __future__ import annotations

import numpy as np

from autoscale_rl.serving.drift import (DriftMonitor, ks_two_sample,
                                        population_stability_index)


def _reference(samples):
    edges = np.unique(np.quantile(samples, np.linspace(0, 1, 11)))
    counts, _ = np.histogram(samples, bins=edges)
    return {"edges": edges.tolist(),
            "props": (counts / counts.sum()).tolist(),
            "sample": np.sort(samples).tolist()}


def test_psi_is_near_zero_for_identical_distribution():
    rng = np.random.default_rng(7)
    ref = rng.normal(50, 10, 2000)
    meta = _reference(ref)
    psi = population_stability_index(meta["props"], meta["edges"], ref)
    assert psi < 0.02


def test_psi_flags_a_shifted_distribution():
    rng = np.random.default_rng(7)
    meta = _reference(rng.normal(50, 5, 2000))
    shifted = rng.normal(90, 5, 2000)
    psi = population_stability_index(meta["props"], meta["edges"], shifted)
    assert psi > 0.2


def test_ks_detects_identical_and_shifted_samples():
    rng = np.random.default_rng(11)
    base = rng.normal(0, 1, 500)
    stat, _, drifted = ks_two_sample(base, base.copy())
    assert stat == 0.0 and drifted is False

    stat, critical, drifted = ks_two_sample(base, base + 3.0)
    assert stat > critical and drifted is True


def test_drift_monitor_reports_insufficient_data_first():
    monitor = DriftMonitor({"features": {}}, min_samples=5)
    monitor.update({"arrivals": 10, "p95_latency": 100})
    snapshot = monitor.snapshot()
    assert snapshot["status"] == "insufficient_data"
    assert snapshot["drift_detected"] is False


def test_drift_monitor_flags_drift_once_window_is_full():
    rng = np.random.default_rng(3)
    ref = {
        "features": {
            "arrivals": _reference(rng.normal(50, 5, 1000)),
            "p95_latency": _reference(rng.normal(100, 10, 1000)),
            "utilization": _reference(rng.uniform(0.2, 0.6, 1000)),
            "queue": _reference(rng.normal(0, 1, 1000)),
            "instances": _reference(rng.normal(2, 0.2, 1000)),
        }
    }
    monitor = DriftMonitor(ref, window=256, min_samples=20)
    for _ in range(40):
        monitor.update({"arrivals": 400, "p95_latency": 900, "utilization": 1.4,
                        "queue": 300, "instances": 8})

    snapshot = monitor.snapshot()
    assert snapshot["status"] == "ok"
    assert snapshot["drift_detected"] is True
    assert snapshot["features"]["arrivals"]["drifted"] is True
    assert snapshot["ks"]["arrivals"]["drifted"] is True
