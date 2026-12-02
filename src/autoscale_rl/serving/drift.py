"""Distribution-drift monitor: PSI + two-sample Kolmogorov-Smirnov.

No heavy dependencies (Evidently is optional in this project) — the tests
and the API only need numpy. Two complementary detectors are used:

* PSI (Population Stability Index) per feature, comparing the rolling serving
  window against the decile histogram of normal behaviour recorded by the
  baseline pipeline stage (configs/reference_stats.json). Rule of thumb:
  PSI < 0.1 stable, 0.1-0.2 moderate, > 0.2 drift.
* Two-sample KS on the arrival-rate sample, with the asymptotic 5% critical
  value 1.36*sqrt((n+m)/(n*m)).
"""
from __future__ import annotations

from collections import deque

import numpy as np

FEATURES = ("arrivals", "p95_latency", "utilization", "queue", "instances")


def population_stability_index(reference_props, edges, current) -> float:
    """PSI between reference bin proportions and the current window."""
    cur = np.asarray(current, dtype=float)
    cur = cur[np.isfinite(cur)]
    if cur.size == 0:
        return 0.0
    counts, _ = np.histogram(cur, bins=np.asarray(edges, dtype=float))
    cur_props = counts / max(1, counts.sum())
    ref = np.asarray(reference_props, dtype=float)
    if ref.size != cur_props.size:
        raise ValueError("reference bins and current histogram disagree; reference is corrupt")
    eps = 1e-6
    return float(np.sum((cur_props + eps - (ref + eps)) * np.log((cur_props + eps) / (ref + eps))))


def ks_two_sample(a, b) -> tuple[float, float, bool]:
    """Return (statistic, 5% critical value, drifted) for two samples."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0, 0.0, False
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    statistic = float(np.max(np.abs(cdf_a - cdf_b)))
    critical = float(1.36 * np.sqrt((a.size + b.size) / (a.size * b.size)))
    return statistic, critical, statistic > critical


class DriftMonitor:
    """Rolling-window drift monitor fed by every /predict call."""

    def __init__(self, reference: dict | None, window: int = 512,
                 psi_threshold: float = 0.2, min_samples: int = 30):
        self.reference = reference or {"features": {}}
        self.psi_threshold = float(psi_threshold)
        self.min_samples = int(min_samples)
        self.window = int(window)
        self.buffers = {name: deque(maxlen=self.window) for name in FEATURES}

    @property
    def n(self) -> int:
        return len(self.buffers["arrivals"])

    def update(self, values: dict) -> None:
        for name in FEATURES:
            value = values.get(name)
            if value is None:
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                self.buffers[name].append(value)

    def snapshot(self) -> dict:
        if self.n < self.min_samples:
            return {"status": "insufficient_data", "window": self.n,
                    "min_samples": self.min_samples, "drift_detected": False,
                    "psi_threshold": self.psi_threshold, "features": {}, "ks": {}}

        features, any_drift = {}, False
        for name, ref in self.reference.get("features", {}).items():
            if name not in self.buffers or len(self.buffers[name]) < self.min_samples:
                continue
            try:
                psi_value = population_stability_index(ref["props"], ref["edges"],
                                                       list(self.buffers[name]))
            except (KeyError, ValueError):
                continue
            drifted = psi_value > self.psi_threshold
            any_drift = any_drift or drifted
            features[name] = {"psi": round(psi_value, 4), "drifted": bool(drifted)}

        ks_result = {}
        ref_arrivals = self.reference.get("features", {}).get("arrivals", {}).get("sample")
        if ref_arrivals and len(self.buffers["arrivals"]) >= self.min_samples:
            stat, critical, drifted = ks_two_sample(ref_arrivals, list(self.buffers["arrivals"]))
            ks_result["arrivals"] = {"statistic": round(stat, 4),
                                     "critical_5pct": round(critical, 4),
                                     "drifted": bool(drifted)}
            any_drift = any_drift or drifted

        return {"status": "ok", "window": self.n, "psi_threshold": self.psi_threshold,
                "features": features, "ks": ks_result, "drift_detected": bool(any_drift)}
