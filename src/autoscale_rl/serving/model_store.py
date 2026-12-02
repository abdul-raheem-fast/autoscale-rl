"""Load the trained policy for serving.

Source chain (first hit wins):
  1. explicit `model_path` argument or env `MODEL_PATH` (local checkpoint)
  2. default local checkpoint `models/dqn_policy.pt` (from `dvc pull`)
  3. MLflow Model Registry on DagsHub — latest version in `MLFLOW_MODEL_STAGE`
     (default: Staging), downloading the `policy/dqn_policy.pt` artifact.

The registry path is what makes a deployment self-sufficient: containers do
not need model weights baked into the image, they pull the *registered*
version at startup.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..dqn import DQNAgent, QNet


@dataclass
class LoadedModel:
    net: QNet
    source: str
    run_id: str | None
    path: str
    loaded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def info(self) -> dict:
        return {"source": self.source, "run_id": self.run_id,
                "loaded_at": self.loaded_at, "path": self.path}


def _load_local(path: str | Path) -> LoadedModel:
    path = Path(path)
    net = DQNAgent.load_policy_net(path)
    run_id = None
    meta_path = path.with_name("train_meta.json")
    if meta_path.exists():
        try:
            run_id = json.loads(meta_path.read_text(encoding="utf-8")).get("mlflow_run_id")
        except (json.JSONDecodeError, OSError):
            run_id = None
    return LoadedModel(net=net, source=f"local:{path}", run_id=run_id, path=str(path))


def _load_registry() -> LoadedModel:
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError(
            "model checkpoint not found locally and MLFLOW_TRACKING_URI is not set; "
            "either run `dvc pull` (models/dqn_policy.pt) or configure the DagsHub "
            "MLflow tracking server for registry-based loading")
    mlflow.set_tracking_uri(uri)
    name = os.environ.get("MLFLOW_MODEL_NAME", "AutoScaleRLPolicy")
    stage = os.environ.get("MLFLOW_MODEL_STAGE", "Staging")
    artifact = os.environ.get("MLFLOW_MODEL_ARTIFACT", "policy/dqn_policy.pt")

    client = MlflowClient()
    versions = client.get_latest_versions(name, stages=[stage])
    if not versions:
        raise RuntimeError(f"no registered version of {name!r} in stage {stage!r}")
    version = versions[0]
    local = mlflow.artifacts.download_artifacts(run_id=version.run_id,
                                                artifact_path=artifact)
    net = DQNAgent.load_policy_net(local)
    return LoadedModel(net=net, source=f"registry:{name}/{stage}",
                       run_id=version.run_id, path=local)


def load_policy(model_path: str | None = None) -> LoadedModel:
    """Resolve and load the serving policy (see module docstring)."""
    explicit = model_path or os.environ.get("MODEL_PATH")
    if explicit and Path(explicit).exists():
        return _load_local(explicit)

    default_local = Path(os.environ.get("DEFAULT_MODEL_PATH", "models/dqn_policy.pt"))
    if default_local.exists():
        return _load_local(default_local)

    return _load_registry()
