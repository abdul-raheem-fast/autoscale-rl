# AutoScale-RL

**Safe reinforcement-learning autoscaling for containerized services — trained from scratch in a traffic simulator, engineered with a full MLOps pipeline.**

MLOps course project (Fall 2026) · BCS-7A

> **Phase 1:** the core ML pipeline is fully reproducible (`dvc repro`).
> **Phase 2 (this revision):** the policy is productionized — FastAPI inference API, Streamlit console, Docker Compose stack, GitHub Actions CI/CD, Prometheus/Grafana monitoring, PSI/KS drift detection, and an automated retraining hook. See [§8–§12](#8-phase-2--inference-service).

---

## 1. What this repo does

Real autoscalers are rule-based ("add a replica when CPU > 70%"). They react late and cannot trade cost against latency. **AutoScale-RL** treats scaling as a *sequential decision problem*: a Double-DQN agent, implemented from scratch in PyTorch (no RL libraries, no pretrained models), decides every minute whether a containerized web service should **scale down / hold / scale up**. It is trained inside a container traffic simulator that replays the **NASA HTTP July-1995 trace** (a classic public web-trace dataset from the Internet Traffic Archive), with a reward that balances:

- ☁️ **cost** — number of active instances over time
- ⏱️ **SLA violations** — minutes with p95 latency above budget
- 🔄 **instability** — number of scale-up/down actions (flapping)

The agent is compared against **two baselines** (a rule-based threshold autoscaler — the "Cloud-Run-default"-style behaviour — and a random floor) on **held-out calendar days** it never saw.

### Pipeline at a glance

```
                 params.yaml (single source of truth)
                        │
   ingest ──► extract ──► validate ──► env-config ──► ┬─► baseline (MLflow ×2)
   (NASA trace  log →     schema/nulls/   derived sim  │
    pinned   per-min      ranges/gaps  parameters     └─► train_dqn (MLflow, per-episode
    snapshot) RDDs            │        + splits            reward curves) ──► evaluate
                              ▼                                   (held-out days,
                 reports/data_validation.json                register model → Staging)
```

- **DVC** versions everything: the ingested trace, the per-minute dataset, the derived simulator config, the trained checkpoint, and the reports. `dvc repro` rebuilds all of it from zero.
- **MLflow (hosted on DagsHub)** logs every run — ingestion, extraction, validation, baselines, training (per-episode reward curves), evaluation — and stores the registered policy in the **Model Registry (Staging)**.

---

## 2. Repository hosting

| What | Where |
|---|---|
| GitHub | <https://github.com/abdul-raheem-fast/autoscale-rl> |
| DagsHub (DVC remote + MLflow tracking) | <https://dagshub.com/abdul-raheem-fast/autoscale-rl> |

> NOTE: raw data and model weights are **never committed to git** — they are DVC-managed and pushed to the DagsHub remote (git history is clean).

---

## 3. Setup

### Fastest path — Docker Compose (Phase 2)

Prereqs: **Docker + Docker Compose** and a clone of this repo. The API, UI, Prometheus, and Grafana come up together:

```bash
dvc pull                 # fetch the DVC-versioned configs + checkpoint (once)
docker compose up --build
```

| Service | URL |
|---|---|
| FastAPI docs | <http://localhost:8000/docs> |
| Streamlit console | <http://localhost:8501> |
| Prometheus | <http://localhost:9090> |
| Grafana (admin/admin) | <http://localhost:3000> |

### Local Python development

Prereqs: **Python 3.10–3.12**, **Git**, a local clone of this repo, and a DagsHub access token (DagsHub → Settings → Tokens).

```bash
# 1. environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-serve.txt      # FastAPI, Streamlit, Prometheus client
python -m pip install -e . --no-deps

# 2. credentials — create a .env from the template (never committed)
cp .env.example .env                 # Windows: copy .env.example .env
#   edit .env: DAGSHUB_USER, DAGSHUB_TOKEN, DAGSHUB_REPO, MLFLOW_TRACKING_*

# 3. point DVC at DagsHub (creds go to .dvc/config.local — gitignored)
python scripts/setup_dvc_remote.py
```

 PowerShell users: `$events = Get-Content .env` … or simply export the variables manually:

```powershell
$env:DAGSHUB_USER="<your-dagshub-username>"; $env:DAGSHUB_TOKEN="<your-token>"
$env:DAGSHUB_OWNER="abdul-raheem-fast"   # shared repo owner; collaborators keep their own user/token
$env:MLFLOW_TRACKING_URI="https://dagshub.com/abdul-raheem-fast/autoscale-rl.mlflow"
$env:MLFLOW_TRACKING_USERNAME=$env:DAGSHUB_USER; $env:MLFLOW_TRACKING_PASSWORD=$env:DAGSHUB_TOKEN
```

> Team members other than the repo owner must be added as **collaborators (write access)** on the DagsHub repo, otherwise `dvc push` and model registration return 403.

---

## 4. How to run

```bash
# full pipeline from scratch (trace download → validate → baseline → DQN → evaluate → registry)
dvc repro

# view the DAG / show metrics & plots
dvc dag
dvc metrics show reports/comparison.json -f metrics     # or: dvc experiments show
dvc plots show reports/episode_log.csv -x episode -y episode_reward   # rl reward curve

# push versioned data + models to DagsHub
dvc push
```

Sanity checks:

```bash
pytest            # unit tests: simulator determinism, DQN, validation, policies
```

**Smoke run (seconds instead of minutes)** — for quick CI-style iteration:

```bash
AUTOSCALE_SMOKE=1 dvc repro     # Windows: $env:AUTOSCALE_SMOKE="1"; dvc repro
```

> Note: without `MLFLOW_TRACKING_URI` the code logs to a local `mlruns/` fallback (tagged `tracking.server=fallback-local`) and **skips model registration** — for the milestone submission always run with the DagsHub tracking URI so the hosted runs/registry are populated.

---

## 5. Folder structure

```
autoscale-rl/
├── params.yaml               # every stage's config; the "single source of truth"
├── dvc.yaml                  # named DVC stages; dvc repro runs the whole DAG
├── dvc.lock                  # md5s of data/params/code per stage (committed)
├── .dvc/config               # DVC remote (DagsHub); credentials stay in ignored config.local
│
├── Dockerfile                # one image: FastAPI API (default) + Streamlit UI (command override)
├── docker-compose.yml        # api + ui + prometheus + grafana, one command
├── requirements-serve.txt    # runtime-only serving dependencies
├── render.yaml               # cloud deployment blueprint (Render)
├── .github/workflows/        # ci.yml (lint/test/build/push/deploy) + retrain.yml
├── monitoring/
│   ├── prometheus/           # scrape config + alert rules
│   └── grafana/              # provisioned datasource + service/drift dashboard
├── ui/app.py                 # Streamlit policy playground + monitoring view
│
├── src/autoscale_rl/         # installed as an editable package
│   ├── serving/              # Phase 2 inference service
│   │   ├── app.py            # FastAPI app: /predict /health /ready /drift /retrain /metrics
│   │   ├── model_store.py    # local checkpoint → MLflow Registry loading chain
│   │   ├── features.py       # raw signals → the exact 7-d training observation
│   │   ├── drift.py          # PSI + two-sample KS drift monitor
│   │   ├── retrain.py        # GitHub dispatch / webhook / local queue hook
│   │   ├── logging_utils.py  # structured JSON logs
│   │   └── schemas.py        # Pydantic request/response models
│   ├── ingest.py             # S1: pinned NASA trace download (+ honest synthetic fallback)
│   ├── extract.py            # S2: raw log → per-minute request counts
│   ├── validate.py           # S3: schema/null/range/continuity gates (fails the DAG)
│   ├── env_config.py         # S4: derive simulator params from the trace
│   ├── baseline.py           # S5: threshold + random baselines (2 MLflow runs)
│   ├── dqn.py                # Double DQN from scratch (Q-net, replay, targets)
│   ├── train.py              # S6: training; per-episode MLflow metrics/artifacts
│   ├── evaluate.py           # S7: held-out comparison; registry registration
│   ├── registry.py           # MLflow Model Registry helper (Staging transition)
│   ├── simulator.py          # container-sim: arrivals, latency curve, queue, reward
│   ├── policies.py           # threshold / random / greedy-RL policies
│   ├── evaluation.py         # shared episode-evaluation harness
│   ├── context.py            # one loader for trace+config used by all stages
│   └── mlflow_utils.py       # DagsHub tracking, param/metric/artifact logging
│
├── tests/                    # pytest: simulator determinism, DQN, validation, policies
├── scripts/setup_dvc_remote.py
├── docs/                     # milestone checklist + submission PDF outline
├── data/  ├── models/  └── reports/   # DVC-outs (gitignored, DVC-versioned)
```

---

## 6. Data

- **Source**: *NASA-HTTP* server access log, July 1995 (Internet Traffic Archive) — pinned to an immutable Wayback Machine snapshot so every machine downloads byte-identical data (sha256 recorded in `data/raw/trace_meta.json`).
- **Extraction**: ~1.9 M log lines → **39,531 minute rows over 28 days** (requests per minute), aggregated by minute of day + calendar day index.
- **Validation** happens **before** any training: schema, nulls, non-negative bounded rates, monotonic unique timestamps, minute-continuity, day coverage, and a calendar-ordered train/eval split. Any failure stops `dvc repro` (**fail fast**).
- **Splits**: first 80% of days → training episodes; last 7 days → held-out evaluation (never seen in training).
- Fully offline? `ingest.py` falls back to a seeded synthetic trace **in the same format**, honestly labelled `source=synthetic-fallback`, so the pipeline stays runnable anywhere.

---

## 7. MLflow (DagsHub-hosted)

- Tracking URI: `https://dagshub.com/abdul-raheem-fast/autoscale-rl.mlflow`
- Experiment: **`autoscale-rl`** — every stage logs a run (`data-ingest`, `trace-extract`, `data-validation`, `env-config-build`, `baseline-threshold`, `baseline-random`, `dqn-train`, `rl-eval-heldout`).
- **Per-episode**: `episode_reward`, `episode_cost_units`, `episode_violations_min`, `episode_p95_mean_ms`, `episode_scale_actions`, `episode_epsilon`, `episode_loss` … plus hyperparameters for every run and artifacts (rendered reward curve, episode log, checkpoint).
- **Model Registry**: the trained policy checkpoint is registered as [`AutoScaleRLPolicy`](https://dagshub.com/abdul-raheem-fast/autoscale-rl.mlflow/#/models) with the stage set to **Staging** (+ tags incl. held-out evaluation metrics).

---

## 8. Phase 2 — Inference service

The trained policy is served by a FastAPI application
(`src/autoscale_rl/serving/app.py`). It never re-implements the simulator: the
7-d observation is built by `serving/features.py` with exactly the same
normalisation as `TrafficEnv._obs`, so serving cannot silently diverge from
training.

| Endpoint | Method | What it does |
|---|---|---|
| `/health` | GET | liveness, loaded-model metadata, uptime, env summary |
| `/ready` | GET | readiness — `503` until model + config are loaded |
| `/predict` | POST | one scaling decision from raw service signals |
| `/drift` | GET | PSI per feature + two-sample KS on the rolling window |
| `/retrain` | POST | fire the retraining hook (GitHub / webhook / queue) |
| `/metrics` | GET | Prometheus exposition format |
| `/model` | GET | checkpoint source, run id, env config, action space |
| `/docs` | GET | interactive OpenAPI documentation |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "request_rate": 80, "p95_latency_ms": 180, "utilization": 0.7,
  "queue_length": 12, "active_instances": 2, "minute_of_day": 720
}'
# {"action":1,"action_name":"hold","q_values":[...],"inference_latency_ms":0.4,"model":{...}}
```

**Model resolution chain** (first hit wins, `serving/model_store.py`):

1. explicit `MODEL_PATH` / constructor argument;
2. local DVC checkpoint `models/dqn_policy.pt` (`dvc pull`);
3. MLflow Model Registry on DagsHub — latest version in `MLFLOW_MODEL_STAGE`
   (default `Staging`) of `MLFLOW_MODEL_NAME` (`AutoScaleRLPolicy`),
   downloading the `policy/dqn_policy.pt` artifact.

This is what makes a container self-sufficient: weights are not baked into git,
and a newly registered Staging model can be served by restarting the container.

Run the two processes locally:

```bash
uvicorn autoscale_rl.serving.app:app --reload --port 8000
streamlit run ui/app.py                      # API_URL defaults to localhost:8000
```

---

## 9. One-command Docker stack

```bash
dvc pull                 # one-time: fetch DVC-versioned configs + checkpoint
docker compose up --build
```

| Service | Image | Port | Purpose |
|---|---|---|---|
| `api` | built from `Dockerfile` | 8000 | FastAPI inference service |
| `ui` | same image, Streamlit command | 8501 | policy console |
| `prometheus` | `prom/prometheus:v2.54.1` | 9090 | scrapes `api:8000/metrics` every 15 s |
| `grafana` | `grafana/grafana:11.2.0` | 3000 | provisioned dashboard + datasource |

The image runs as an unprivileged user, exposes a `HEALTHCHECK`, and reads
`$PORT` so the same artifact works on Render, Railway, or Cloud Run. The API
container starts even when the model is missing (readiness stays `503` and
`/health` reports `degraded`) instead of crash-looping.

```bash
docker build -t autoscale-rl:latest .
docker run --rm -p 8000:8000 autoscale-rl:latest
```

---

## 10. Monitoring, drift and retraining

**Service telemetry** (`prometheus_client`, exposed on `/metrics`):

- `autoscale_http_requests_total{method,path,status}` and
  `autoscale_http_request_latency_seconds` (histogram, p95 in Grafana);
- `autoscale_predictions_total{action}` and `autoscale_last_q_spread`;
- `autoscale_model_loaded`, `autoscale_drift_detected`,
  `autoscale_drift_psi{feature}`, `autoscale_retrain_requests_total{mode}`.

Every request also writes **one structured JSON log line** to stdout
(`serving/logging_utils.py`), so the container log stream is directly
ingestable without a parser.

**Drift** (`serving/drift.py`) is computed over a rolling window of served
signals (default 512 decisions, minimum 30):

- **PSI** per feature against decile histograms recorded by the *baseline*
  DVC stage on **training** days → `configs/reference_stats.json`
  (DVC-versioned, never derived from held-out days);
- **two-sample Kolmogorov–Smirnov** on the arrival-rate sample, compared with
  the asymptotic 5% critical value `1.36·sqrt((n+m)/(n·m))`.

PSI > 0.2 or a significant KS result raises `autoscale_drift_detected`, the
Grafana `ModelDriftDetected` alert, and the `/drift` report.

**Retraining hook** (`serving/retrain.py`, `POST /retrain`) is deliberately
outside the API process. Priority order:

1. GitHub `repository_dispatch` (event `retrain`) when `GITHUB_REPO` +
   `GITHUB_TOKEN` are set → `.github/workflows/retrain.yml`;
2. generic webhook `RETRAIN_WEBHOOK_URL` (Render/Railway/custom orchestrator);
3. local JSON queue in `RETRAIN_QUEUE_DIR` for a cron/worker.

A `RETRAIN_COOLDOWN_SECONDS` (default 300 s) guard returns `429` on repeated
triggers. The workflow runs `dvc repro`, pushes artifacts to DagsHub, and the
evaluation stage re-registers the policy in MLflow.

---

## 11. CI/CD and deployment

`.github/workflows/ci.yml` runs on every push and pull request:

| Job | Steps |
|---|---|
| `lint` | `ruff check src ui tests scripts` |
| `test` | install pinned deps + `pytest` |
| `build` | Docker build; on `main`, push to `ghcr.io/<repo>` (branch, SHA, `latest`) |
| `deploy` | optional Render deploy hook (`RENDER_DEPLOY_HOOK_URL` secret) |

`.github/workflows/retrain.yml` is triggered by `repository_dispatch`
(`retrain`), manually, or weekly. It authenticates the DagsHub remote, runs
`dvc repro`, pushes artifacts, and uploads reports as a workflow artifact.

**Cloud deployment (Render blueprint).** `render.yaml` defines two web
services from the same Docker image (API + UI), with `/health` as the health
check and `$PORT` support. To deploy: push to GitHub → Render Dashboard → New →
Blueprint → select the repo → set `GITHUB_TOKEN` (and optionally
`RETRAIN_WEBHOOK_URL`) → apply. Render builds the Dockerfile and deploys on
every push to `main`. The GitHub Actions deploy job can also call a Render
deploy hook.

Required GitHub secrets for the retraining workflow: `DAGSHUB_USERNAME`,
`DAGSHUB_TOKEN`; optional: `RENDER_DEPLOY_HOOK_URL`.

---

## 12. Tests and verification

```bash
pytest -q
```

Coverage includes the Phase 1 core (simulator determinism, DQN, validation,
policies, registry) and Phase 2: PSI/KS drift math, `/health`, `/ready`,
`/predict`, `/model`, `/metrics`, `/drift`, `/retrain` (local-queue fallback),
graceful degradation without a model, and invalid-payload rejection. The API
tests build a tiny random checkpoint and temporary configs, so they need no
DVC artifacts, registry, or network.

The architecture diagram is generated reproducibly with
`python scripts/make_architecture_diagram.py` → `docs/architecture.png`
(also `.svg`). The Phase 2 PDF report is built with
`python scripts/make_phase2_report.py` → `docs/Phase2_Report.pdf`.

Delivery status, evidence and the remaining owner split live in
[`docs/phase2_checklist.md`](docs/phase2_checklist.md). The report embeds the
CI, API, UI, Grafana and log captures from `docs/screenshots/`; regenerate the
PDF after refreshing any screenshot:

```bash
python scripts/capture_screenshots.py          # needs the stack running
python scripts/make_phase2_report.py
python scripts/package_phase2.py               # 23L-0588_23L-0727_23L-0757_Phase2.zip
```

---

## 13. Roadmap

| Status | Items |
|---|---|
| ✅ Phase 1 | reproducible DVC pipeline, baselines, Double-DQN, held-out evaluation, MLflow registry |
| ✅ Phase 2 | FastAPI service, Streamlit UI, Docker Compose, CI/CD, monitoring, drift + retraining hook, Render blueprint |
| Next | PPO as a second model; safety-governor wrapper (rule-based fallback on risky actions); shadow-mode promotion gate; eval-gated Production promotion |

---

## 14. Team

- M. Abdul Raheem (23L-0588)
- M. Hayyan Haider (23L-0727)
- Bilal Kashif (23L-0757)

## 15. License

MIT (course-project code).
