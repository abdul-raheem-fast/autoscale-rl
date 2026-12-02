"""Retraining trigger hook.

Three modes, in priority order:
  1. GitHub Actions `repository_dispatch` (event: `retrain`) — requires
     GITHUB_REPO + GITHUB_TOKEN; triggers .github/workflows/retrain.yml which
     runs the full `dvc repro` pipeline and pushes to DagsHub.
  2. Generic webhook (RETRAIN_WEBHOOK_URL) — for Render/Railway deploy hooks
     or any custom orchestrator.
  3. Local queue — writes a JSON request file (RETRAIN_QUEUE_DIR), picked up
     by a cron/worker on the same host.

The API never runs training in-process: retraining belongs to the pipeline.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path


def _post_json(url: str, payload: dict, headers: dict | None = None,
               timeout: float = 15.0) -> None:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "User-Agent": "autoscale-rl/0.2", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


def trigger_retrain(reason: str) -> dict:
    """Fire the configured retraining hook; never raises."""
    repo = os.environ.get("GITHUB_REPO", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if repo and token:
        try:
            _post_json(
                f"https://api.github.com/repos/{repo}/dispatches",
                {"event_type": "retrain", "client_payload": {"reason": reason}},
                headers={"Authorization": f"Bearer {token}",
                         "Accept": "application/vnd.github+json"},
            )
            return {"mode": "github-dispatch",
                    "detail": f"repository_dispatch 'retrain' sent to {repo}"}
        except Exception as exc:  # noqa: BLE001 - report, do not crash the API
            return {"mode": "github-dispatch-failed", "detail": str(exc)}

    webhook = os.environ.get("RETRAIN_WEBHOOK_URL", "").strip()
    if webhook:
        try:
            _post_json(webhook, {"reason": reason, "source": "autoscale-rl-api"})
            return {"mode": "webhook", "detail": f"webhook notified: {webhook}"}
        except Exception as exc:  # noqa: BLE001
            return {"mode": "webhook-failed", "detail": str(exc)}

    out_dir = Path(os.environ.get("RETRAIN_QUEUE_DIR", "data/retrain_requests"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"retrain_{int(time.time() * 1000)}.json"
    path.write_text(json.dumps({"reason": reason, "requested_at": time.time()}),
                    encoding="utf-8")
    return {"mode": "local-queue", "detail": f"queued at {path}"}
