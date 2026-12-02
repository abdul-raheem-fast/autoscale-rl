"""Stage 5 — run_baseline: evaluate the rule-based + random policies.

Two MLflow runs (baseline-threshold, baseline-random) are produced here on
the TRAIN replay window with per-episode metrics + artifacts. This is the
baseline half of the model requirement; stage 7 compares the DQN against
exactly these metrics on held-out days.

Phase 2 addition: the threshold (healthy rule-based) replay also produces
`configs/reference_stats.json` — the per-feature distribution of normal
service behaviour on TRAINING days. The serving API uses it as the reference
distribution for PSI/KS drift detection, so drift is defined against data the
model actually learned from (never against the held-out evaluation days).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import out_path, save_json, set_seeds, smoke
from .context import load_context, training_days
from .evaluation import evaluate_policy, make_env_factory
from .mlflow_utils import (configure_mlflow, log_artifact, log_params_flat,
                            log_summary_metrics, start_run)
from .policies import RandomPolicy, ThresholdPolicy

REFERENCE_FEATURES = ["arrivals", "p95_latency", "utilization", "queue", "instances"]


def feature_reference(values, n_sample: int = 1000) -> dict:
    """Summarise one feature's distribution: stats + decile bins + a sample.

    The bin edges + proportions drive PSI; the sample drives the two-sample
    KS test in the serving drift monitor.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("cannot build a reference distribution from zero values")

    edges = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, 11)))
    if edges.size < 3:                     # degenerate (near-constant) feature
        edges = np.linspace(float(arr.min()), float(arr.max()) + 1e-9, 3)
    counts, _ = np.histogram(arr, bins=edges)
    props = counts / max(1, counts.sum())

    idx = np.unique(np.linspace(0, arr.size - 1, min(n_sample, arr.size)).astype(int))
    sample = np.sort(arr)[idx]

    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "edges": edges.tolist(),
        "props": props.tolist(),
        "sample": sample.tolist(),
    }


def build_reference_stats(per_minute: pd.DataFrame, policy_name: str) -> dict:
    features = {}
    for name in REFERENCE_FEATURES:
        if name in per_minute.columns:
            features[name] = feature_reference(per_minute[name])
    return {
        "created_from": f"{policy_name} policy replay on training-window days",
        "n_minutes": int(len(per_minute)),
        "features": features,
    }


def run_baselines(params, trace, envp, sim_cfg, factory) -> tuple:
    bl = params["baseline"]
    metrics_out = {}
    reference_stats = None
    policies = {
        bl["name"]: ThresholdPolicy(
            scale_up_util=float(bl["scale_up_util"]),
            scale_down_util=float(bl["scale_down_util"]),
            cooldown_minutes=int(bl["cooldown_minutes"]),
            min_instances=envp["min_instances"],
            max_instances=envp["max_instances"]),
        # unscaled floor: what 'never autoscale with discipline' looks like
        bl["random_name"]: RandomPolicy(seed=int(params["seed"])),
    }
    mlflow, _ = configure_mlflow(params)
    for name, policy in policies.items():
        metrics, per_ep, per_min = evaluate_policy(factory, policy, factory.n_episodes)
        metrics_out[name] = metrics
        with start_run(mlflow, run_name=f"baseline-{name}") as run:
            log_params_flat(mlflow, "config.", {
                "baseline.name": name,
                "baseline.scale_up_util": bl["scale_up_util"],
                "baseline.scale_down_util": bl["scale_down_util"],
                "baseline.cooldown_minutes": bl["cooldown_minutes"],
                "sim.cost_weight": params["sim"]["cost_weight"],
                "sim.sla_weight": params["sim"]["sla_weight"],
                "sim.change_weight": params["sim"]["change_weight"],
                "env.max_instances": envp["max_instances"],
                "env.service_rate": envp["service_rate_per_instance"],
                "env.sla_latency_ms": envp["sla_latency_ms"],
                "seed": params["seed"],
            })
            log_summary_metrics(mlflow, metrics)
            ep_csv = out_path(params, "baseline_episodes")
            per_ep.to_csv(ep_csv, index=False)
            log_artifact(mlflow, str(ep_csv), artifact_dir="baselines")

            if name == bl["name"]:
                reference_stats = build_reference_stats(per_min, name)
                ref_path = out_path(params, "reference_stats")
                save_json(ref_path, reference_stats)
                log_artifact(mlflow, str(ref_path), artifact_dir="serving")
        print(f"[baseline] {name}: reward={metrics['mean_reward']:.1f} "
              f"cost={metrics['total_cost_units']:.1f} "
              f"viol_min={metrics['total_violations_min']} "
              f"actions={metrics['scale_actions_total']} (run {run.info.run_id})")
    return metrics_out, reference_stats


def main() -> None:
    params, trace, envp, sim_cfg = load_context()
    set_seeds(int(params["seed"]))
    bl = params["baseline"]
    days = training_days(envp, params)[: (2 if smoke() else int(bl["max_train_episodes"]))]
    if not days:
        raise RuntimeError("no training days available for baseline")

    factory = make_env_factory(trace, sim_cfg, days)
    # deterministic episode count for the baseline window
    factory.n_episodes = len(days)

    metrics, reference_stats = run_baselines(params, trace, envp, sim_cfg, factory)
    metrics_path = out_path(params, "baseline_metrics")
    save_json(metrics_path, metrics)
    n_feats = len((reference_stats or {}).get("features", {}))
    print(f"[baseline] metrics -> {metrics_path}")
    print(f"[baseline] drift reference stats -> {out_path(params, 'reference_stats')} "
          f"({n_feats} features, {(reference_stats or {}).get('n_minutes', 0)} minutes)")


if __name__ == "__main__":
    main()
