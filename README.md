<div align="center">

# 🚀 AutoScale-RL

### Safe Reinforcement Learning Autoscaling for Containerized Services

*Trained from scratch in a traffic simulator · Engineered with a full MLOps pipeline*

<br/>

[![CI](https://github.com/abdul-raheem-fast/autoscale-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/abdul-raheem-fast/autoscale-rl/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![MLflow](https://img.shields.io/badge/MLflow-2.14-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/DVC-3.55-945DD6?logo=dvc&logoColor=white)](https://dvc.org/)
[![Prometheus](https://img.shields.io/badge/Prometheus-v2.54-E6522C?logo=prometheus&logoColor=white)](https://prometheus.io/)
[![Grafana](https://img.shields.io/badge/Grafana-11.2-F46800?logo=grafana&logoColor=white)](https://grafana.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<br/>

| 🔗 GitHub | 🔗 DagsHub (DVC + MLflow) |
|:---:|:---:|
| [abdul-raheem-fast/autoscale-rl](https://github.com/abdul-raheem-fast/autoscale-rl) | [dagshub.com/abdul-raheem-fast/autoscale-rl](https://dagshub.com/abdul-raheem-fast/autoscale-rl) |

</div>

---

## 📋 Table of Contents

- [What This Project Does](#-what-this-project-does)
- [Tech Stack](#-tech-stack)
- [Pipeline Architecture](#-pipeline-architecture)
- [Screenshots](#-screenshots)
- [Quick Start](#-quick-start)
- [Local Development](#-local-development)
- [Running the Pipeline](#-running-the-pipeline)
- [Folder Structure](#-folder-structure)
- [Data](#-data)
- [MLflow Tracking](#-mlflow-tracking)
- [Inference API](#-inference-api)
- [Docker Stack](#-docker-stack)
- [Monitoring & Drift Detection](#-monitoring--drift-detection)
- [CI/CD & Deployment](#-cicd--deployment)
- [Tests](#-tests)
- [Roadmap](#-roadmap)
- [Team](#-team)

---

## 🧠 What This Project Does

Real autoscalers are rule-based — *"add a replica when CPU > 70%"*. They react late and cannot trade cost against latency.

**AutoScale-RL** treats scaling as a *sequential decision problem*: a **Double-DQN agent**, implemented from scratch in PyTorch (no RL libraries, no pretrained models), decides every minute whether a containerized web service should **scale down / hold / scale up**.

It is trained inside a container traffic simulator that replays the **NASA HTTP July-1995 trace** (a classic public web-trace dataset), with a reward that balances:

| Objective | Description |
|---|---|
| ☁️ **Cost** | Number of active instances over time |
| ⏱️ **SLA Violations** | Minutes with p95 latency above budget |
| 🔄 **Instability** | Number of scale-up/down actions (flapping) |

The agent is compared against **two baselines** — a rule-based threshold autoscaler (Cloud-Run-default style) and a random floor — on **held-out calendar days** it never saw during training.

---

## 🛠 Tech Stack

<div align="center">

| Layer | Technology |
|---|---|
| **ML / RL** | ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) Double-DQN from scratch |
| **Data Versioning** | ![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white) + DagsHub remote |
| **Experiment Tracking** | ![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white) hosted on DagsHub |
| **Inference API** | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) + Uvicorn |
| **UI Console** | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) |
| **Containerization** | ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white) + Docker Compose |
| **Monitoring** | ![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white) + ![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white) |
| **CI/CD** | ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=github-actions&logoColor=white) |
| **Cloud Deploy** | ![Render](https://img.shields.io/badge/Render-46E3B7?logo=render&logoColor=white) |
| **Linting** | ![Ruff](https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black) |
| **Language** | ![Python](https://img.shields.io/badge/Python_3.10--3.12-3776AB?logo=python&logoColor=white) |

</div>

---

## 🏗 Pipeline Architecture

```
                params.yaml  ← single source of truth
                     │
  ingest ──► extract ──► validate ──► env-config ──► ┬─► baseline (MLflow ×2)
  (NASA trace  log →     schema/nulls/   derived sim  │   threshold + random
   pinned    per-min     ranges/gaps    parameters    │
   snapshot)  RDDs           │          + splits      └─► train_dqn (MLflow, per-episode
                             ▼                              reward curves)
                reports/data_validation.json                    │
                                                                ▼
                                                           evaluate
                                                      (held-out days,
                                                  register model → Staging)
```

<div align="center">

![Architecture](docs/architecture.png)

</div>

- **DVC** versions everything: ingested trace, per-minute dataset, derived simulator config, trained checkpoint, and reports. `dvc repro` rebuilds all from zero.
- **MLflow (DagsHub-hosted)** logs every run — ingestion, extraction, validation, baselines, training (per-episode reward curves), evaluation — and stores the registered policy in the **Model Registry (Staging)**.

---

## 📸 Screenshots

### Grafana Monitoring Dashboard
![Grafana](docs/screenshots/grafana.png)

### FastAPI Interactive Docs
![API Docs](docs/screenshots/api_docs.png)

### Streamlit Policy Console
![Streamlit UI](docs/screenshots/ui.png)

---

## ⚡ Quick Start

### Docker Compose (Recommended)

Prereqs: **Docker + Docker Compose** and a clone of this repo.

```bash
dvc pull                    # fetch DVC-versioned configs + checkpoint (once)
docker compose up --build
```

| Service | URL |
|---|---|
| FastAPI Docs | http://localhost:8000/docs |
| Streamlit Console | http://localhost:8501 |
| Prometheus | http://localhost:9090 |
| Grafana (admin/admin) | http://localhost:3000 |

---

## 💻 Local Development

Prereqs: **Python 3.10–3.12**, **Git**, a local clone, and a DagsHub access token.

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. Install dependencies
python -m pip install -r requirements.txt
python -m pip install -r requirements-serve.txt
python -m pip install -e . --no-deps

# 3. Configure credentials
cp .env.example .env                 # Windows: copy .env.example .env
# Edit .env: DAGSHUB_USER, DAGSHUB_TOKEN, DAGSHUB_REPO, MLFLOW_TRACKING_*

# 4. Point DVC at DagsHub
python scripts/setup_dvc_remote.py
```

**PowerShell users:**

```powershell
$env:DAGSHUB_USER="<your-dagshub-username>"
$env:DAGSHUB_TOKEN="<your-token>"
$env:DAGSHUB_OWNER="abdul-raheem-fast"
$env:MLFLOW_TRACKING_URI="https://dagshub.com/abdul-raheem-fast/autoscale-rl.mlflow"
$env:MLFLOW_TRACKING_USERNAME=$env:DAGSHUB_USER
$env:MLFLOW_TRACKING_PASSWORD=$env:DAGSHUB_TOKEN
```

> Team collaborators must be added with **write access** on DagsHub, otherwise `dvc push` and model registration return 403.

---

## ▶️ Running the Pipeline

```bash
# Full pipeline: trace download → validate → baseline → DQN → evaluate → registry
dvc repro

# View the DAG
dvc dag

# Show metrics and plots
dvc metrics show reports/comparison.json -f metrics
dvc plots show reports/episode_log.csv -x episode -y episode_reward

# Push versioned data + models to DagsHub
dvc push

# Run tests
pytest

# Smoke run (seconds instead of minutes) — for quick CI-style iteration
AUTOSCALE_SMOKE=1 dvc repro     # Windows: $env:AUTOSCALE_SMOKE="1"; dvc repro
```

> Without `MLFLOW_TRACKING_URI`, the code logs to a local `mlruns/` fallback and **skips model registration**. Always run with the DagsHub URI for milestone submissions.

---

## 📁 Folder Structure

```
autoscale-rl/
├── params.yaml               # every stage's config — single source of truth
├── dvc.yaml                  # named DVC stages; dvc repro runs the whole DAG
├── dvc.lock                  # md5s of data/params/code per stage (committed)
├── .dvc/config               # DVC remote (DagsHub)
│
├── Dockerfile                # one image: FastAPI (default) + Streamlit (override)
├── docker-compose.yml        # api + ui + prometheus + grafana, one command
├── requirements.txt          # pinned training dependencies
├── requirements-serve.txt    # runtime-only serving dependencies
├── render.yaml               # cloud deployment blueprint (Render)
│
├── .github/workflows/
│   ├── ci.yml                # lint → test → build → push → deploy
│   └── retrain.yml           # triggered by drift/dispatch/schedule
│
├── monitoring/
│   ├── prometheus/           # scrape config + alert rules
│   └── grafana/              # provisioned datasource + dashboard
│
├── ui/app.py                 # Streamlit policy playground + monitoring view
│
├── src/autoscale_rl/         # installed as an editable package
│   ├── serving/              # Phase 2 inference service
│   │   ├── app.py            # FastAPI: /predict /health /ready /drift /retrain /metrics
│   │   ├── model_store.py    # local checkpoint → MLflow Registry loading chain
│   │   ├── features.py       # raw signals → 7-d training observation
│   │   ├── drift.py          # PSI + two-sample KS drift monitor
│   │   ├── retrain.py        # GitHub dispatch / webhook / local queue hook
│   │   ├── logging_utils.py  # structured JSON logs
│   │   └── schemas.py        # Pydantic request/response models
│   ├── ingest.py             # S1: pinned NASA trace download
│   ├── extract.py            # S2: raw log → per-minute request counts
│   ├── validate.py           # S3: schema/null/range/continuity gates
│   ├── env_config.py         # S4: derive simulator params from trace
│   ├── baseline.py           # S5: threshold + random baselines
│   ├── dqn.py                # Double DQN from scratch (Q-net, replay, targets)
│   ├── train.py              # S6: training; per-episode MLflow metrics/artifacts
│   ├── evaluate.py           # S7: held-out comparison; registry registration
│   ├── registry.py           # MLflow Model Registry helper
│   ├── simulator.py          # container-sim: arrivals, latency, queue, reward
│   ├── policies.py           # threshold / random / greedy-RL policies
│   ├── evaluation.py         # shared episode-evaluation harness
│   ├── context.py            # one loader for trace+config used by all stages
│   └── mlflow_utils.py       # DagsHub tracking, param/metric/artifact logging
│
├── tests/                    # pytest: simulator, DQN, validation, policies, API
├── scripts/                  # setup_dvc_remote, make_architecture_diagram, etc.
├── docs/                     # milestone checklists, architecture diagram, screenshots
├── data/                     # DVC-outs (gitignored, DVC-versioned)
├── models/                   # DVC-outs: dqn_policy.pt, train_meta.json
└── reports/                  # DVC-outs: metrics, plots, comparison
```

---

## 📊 Data

| Property | Detail |
|---|---|
| **Source** | NASA-HTTP server access log, July 1995 (Internet Traffic Archive) |
| **Pinning** | Immutable Wayback Machine snapshot — every machine downloads byte-identical data |
| **Extraction** | ~1.9M log lines → **39,531 minute rows over 28 days** |
| **Validation** | Schema, nulls, non-negative bounded rates, monotonic timestamps, minute-continuity, day coverage |
| **Splits** | First 80% of days → training; last 7 days → held-out evaluation (never seen in training) |
| **Offline fallback** | Seeded synthetic trace in the same format, labelled `source=synthetic-fallback` |

---

## 📈 MLflow Tracking

- **Tracking URI:** `https://dagshub.com/abdul-raheem-fast/autoscale-rl.mlflow`
- **Experiment:** `autoscale-rl`

| Run Name | What's Logged |
|---|---|
| `data-ingest` | raw bytes, lines, source URL |
| `trace-extract` | rows, days, mean/p99 rate |
| `data-validation` | 7 check results, validation pass/fail |
| `env-config-build` | derived simulator parameters |
| `baseline-threshold` | SLA compliance, cost, reward per episode |
| `baseline-random` | same metrics for random policy |
| `dqn-train` | per-episode reward, loss, epsilon, cost, violations |
| `rl-eval-heldout` | held-out comparison vs both baselines |

**Model Registry:** The trained policy is registered as [`AutoScaleRLPolicy`](https://dagshub.com/abdul-raheem-fast/autoscale-rl.mlflow/#/models) with stage set to **Staging**.

---

## 🔌 Inference API

The trained policy is served by a FastAPI application (`src/autoscale_rl/serving/app.py`). The 7-d observation is built by `serving/features.py` with exactly the same normalisation as `TrafficEnv._obs` — serving cannot silently diverge from training.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness, loaded-model metadata, uptime, env summary |
| `/ready` | GET | Readiness — `503` until model + config are loaded |
| `/predict` | POST | One scaling decision from raw service signals |
| `/drift` | GET | PSI per feature + two-sample KS on the rolling window |
| `/retrain` | POST | Fire the retraining hook (GitHub / webhook / queue) |
| `/metrics` | GET | Prometheus exposition format |
| `/model` | GET | Checkpoint source, run id, env config, action space |
| `/docs` | GET | Interactive OpenAPI documentation |

**Example request:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "request_rate": 80,
    "p95_latency_ms": 180,
    "utilization": 0.7,
    "queue_length": 12,
    "active_instances": 2,
    "minute_of_day": 720
  }'
# {"action":1,"action_name":"hold","q_values":[...],"inference_latency_ms":0.4,"model":{...}}
```

**Model resolution chain** (first hit wins):

1. Explicit `MODEL_PATH` / constructor argument
2. Local DVC checkpoint `models/dqn_policy.pt` (`dvc pull`)
3. MLflow Model Registry on DagsHub — latest `Staging` version of `AutoScaleRLPolicy`

**Run locally:**

```bash
uvicorn autoscale_rl.serving.app:app --reload --port 8000
streamlit run ui/app.py          # API_URL defaults to localhost:8000
```

---

## 🐳 Docker Stack

```bash
dvc pull                    # one-time: fetch DVC-versioned configs + checkpoint
docker compose up --build
```

| Service | Image | Port | Purpose |
|---|---|---|---|
| `api` | built from `Dockerfile` | 8000 | FastAPI inference service |
| `ui` | same image, Streamlit command | 8501 | Policy console |
| `prometheus` | `prom/prometheus:v2.54.1` | 9090 | Scrapes `api:8000/metrics` every 15s |
| `grafana` | `grafana/grafana:11.2.0` | 3000 | Provisioned dashboard + datasource |

The image runs as an **unprivileged user**, exposes a `HEALTHCHECK`, and reads `$PORT` so the same artifact works on Render, Railway, or Cloud Run. The API container starts even when the model is missing (readiness stays `503`) instead of crash-looping.

```bash
# Build and run standalone
docker build -t autoscale-rl:latest .
docker run --rm -p 8000:8000 autoscale-rl:latest
```

---

## 📡 Monitoring & Drift Detection

### Service Telemetry (Prometheus)

| Metric | Description |
|---|---|
| `autoscale_http_requests_total{method,path,status}` | Request counter |
| `autoscale_http_request_latency_seconds` | Histogram (p95 in Grafana) |
| `autoscale_predictions_total{action}` | Scaling decisions by action |
| `autoscale_last_q_spread` | Q-value spread (confidence proxy) |
| `autoscale_model_loaded` | Model health flag |
| `autoscale_drift_detected` | Drift alert flag |
| `autoscale_drift_psi{feature}` | PSI per feature |
| `autoscale_retrain_requests_total{mode}` | Retraining trigger counter |

Every request also writes **one structured JSON log line** to stdout — directly ingestable without a parser.

### Drift Detection

Computed over a rolling window of served signals (default 512 decisions, minimum 30):

- **PSI** per feature against decile histograms from training days (`configs/reference_stats.json`)
- **Two-sample Kolmogorov–Smirnov** on arrival-rate sample vs asymptotic 5% critical value

PSI > 0.2 or a significant KS result raises `autoscale_drift_detected`, the Grafana `ModelDriftDetected` alert, and the `/drift` report.

### Retraining Hook

`POST /retrain` triggers (priority order):

1. **GitHub `repository_dispatch`** (event `retrain`) → `.github/workflows/retrain.yml`
2. **Generic webhook** `RETRAIN_WEBHOOK_URL` (Render/Railway/custom)
3. **Local JSON queue** in `RETRAIN_QUEUE_DIR` for a cron/worker

A `RETRAIN_COOLDOWN_SECONDS` (default 300s) guard returns `429` on repeated triggers.

---

## 🔄 CI/CD & Deployment

### GitHub Actions — `ci.yml`

| Job | Steps |
|---|---|
| `lint` | `ruff check src ui tests scripts` |
| `test` | Install pinned deps + `pytest` |
| `build` | Docker build; on `main`, push to `ghcr.io/<repo>` (branch, SHA, `latest`) |
| `deploy` | Optional Render deploy hook (`RENDER_DEPLOY_HOOK_URL` secret) |

### GitHub Actions — `retrain.yml`

Triggered by `repository_dispatch` (`retrain`), manually, or weekly (Monday 02:00 UTC). Authenticates DagsHub remote, runs `dvc repro`, pushes artifacts, uploads reports as workflow artifact.

### Cloud Deployment (Render)

`render.yaml` defines two web services from the same Docker image (API + UI), with `/health` as the health check and `$PORT` support.

**To deploy:** Push to GitHub → Render Dashboard → New → Blueprint → select repo → set `GITHUB_TOKEN` → apply.

**Required secrets:** `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`; optional: `RENDER_DEPLOY_HOOK_URL`

---

## 🧪 Tests

```bash
pytest -q
```

Coverage includes:

| Area | Tests |
|---|---|
| **Phase 1 Core** | Simulator determinism, DQN correctness, data validation, policies, registry |
| **Phase 2 API** | `/health`, `/ready`, `/predict`, `/model`, `/metrics`, `/drift`, `/retrain` |
| **Edge Cases** | Graceful degradation without model, invalid-payload rejection |
| **Drift Math** | PSI/KS statistical correctness |

API tests build a tiny random checkpoint and temporary configs — **no DVC artifacts, registry, or network required**.

---

## 🗺 Roadmap

| Status | Items |
|---|---|
| ✅ **Phase 1** | Reproducible DVC pipeline, baselines, Double-DQN, held-out evaluation, MLflow registry |
| ✅ **Phase 2** | FastAPI service, Streamlit UI, Docker Compose, CI/CD, monitoring, drift + retraining hook, Render blueprint |
| 🔜 **Next** | PPO as a second model; safety-governor wrapper (rule-based fallback on risky actions); shadow-mode promotion gate; eval-gated Production promotion |

---

## 👥 Team

| Name | Student ID |
|---|---|
| M. Abdul Raheem | 23L-0588 |
| M. Hayyan Haider | 23L-0727 |
| Bilal Kashif | 23L-0757 |

---

## 📄 License

MIT — course-project code. See [LICENSE](LICENSE).

---

<div align="center">

Made with ❤️ using PyTorch · DVC · MLflow · FastAPI · Docker · GitHub Actions

</div>
