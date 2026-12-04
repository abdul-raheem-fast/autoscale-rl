# Phase 2 delivery checklist and handoff

Updated: 2026-12-03 · repo lead: M. Abdul Raheem (23L-0588)

This checklist is the single place to verify what is **done**, what evidence exists,
and what remains before the Phase 2 submission. It covers both deliverables:
the Phase 1 pipeline and the Phase 2 productionization.

---

## 1. Deliverable 1 (Phase 1) — status: delivered

| Requirement | Status | Evidence |
|---|---|---|
| Reproducible DVC pipeline (`ingest → extract → validate → env-config → baseline → DQN → evaluate`) | ✅ | `dvc.yaml`, `dvc.lock`, `dvc dag`; `dvc status` clean for pipeline outputs |
| Pinned public dataset with documented lineage | ✅ | NASA-HTTP July-1995 trace, sha256 in `data/raw/trace_meta.json`; README §6 |
| Validation gate that fails the DAG | ✅ | `src/autoscale_rl/validate.py`, `reports/data_validation.json` (`passed: true`) |
| Baselines + Double-DQN + held-out evaluation | ✅ | `reports/comparison.json`, `reports/rl_metrics.json`, README §7 result table |
| MLflow tracking + Model Registry (Staging) | ✅ | DagsHub MLflow experiment `autoscale-rl`; `AutoScaleRLPolicy` registered as Staging |
| DVC remote on DagsHub | ✅ | `.dvc/config` → `https://dagshub.com/abdul-raheem-fast/autoscale-rl.dvc` |
| Tests | ✅ | `pytest` — 40 tests pass locally and in CI |
| Team commits | ⚠️ | Phase 1 commits use real emails; Phase 2 commits for Hayyan/Bilal use placeholder emails (see §5) |

Quick re-check:

```bash
dvc status                       # only docs/screenshots should differ before re-locking
python -m pytest -q              # 40 passed
curl -s <mlflow>/api/2.0/mlflow/experiments/search   # experiment "autoscale-rl"
```

## 2. Deliverable 2 (Phase 2) — status: implementation complete, deployment pending

| Requirement | Status | Evidence / location |
|---|---|---|
| REST inference API with `/predict` + `/health` | ✅ | `src/autoscale_rl/serving/app.py`; also `/ready`, `/drift`, `/retrain`, `/metrics`, `/model`, `/docs` |
| Frontend / dashboard | ✅ | `ui/app.py` (Streamlit policy playground + monitoring view) |
| Dockerfile + `docker-compose.yml` (single command) | ✅ | `Dockerfile`, `docker-compose.yml`; `docker compose config` validates |
| CI/CD: lint + pytest + build/push on every push | ✅ | `.github/workflows/ci.yml`; latest `main` run green (lint, pytest, Docker build + GHCR push) |
| Cloud deployment + live endpoint | ❌ pending | `render.yaml` blueprint ready; **owner: Hayyan** |
| Monitoring: latency, error rate, drift | ✅ | Prometheus metrics + alerts; Grafana dashboard (`docs/screenshots/grafana.png`, `prometheus.png`) |
| Retraining trigger / pipeline hook | ✅ | `POST /retrain` → GitHub dispatch / webhook / local queue; `.github/workflows/retrain.yml` |
| Architecture diagram | ✅ | `docs/architecture.png` / `.svg`; embedded in report |
| 3–4 page PDF report | ✅ draft | `docs/Phase2_Report.pdf`; live links need updating after deployment |
| Submission zip | ✅ built | `23L-0588_23L-0727_23L-0757_Phase2.zip` (92 files, 1.63 MB); rebuild after final screenshots/PDF |

## 3. Verification performed on 2026-12-03

- `python -m pytest -q` → **40 passed**.
- `python -m ruff check src tests ui scripts` → **All checks passed**.
- `docker compose config --quiet` → **OK** (API, UI, Prometheus, Grafana, volumes).
- GitHub Actions on `main` (`63c0890`) → **success** (lint 13 s, pytest 1 m 21 s, Docker build/push 3 m 30 s, deploy hook skipped).
- API run locally: `/health` returned `status: ok` with the DVC checkpoint; `/predict` returned `scale_up` with Q-values.
- Drift: after 61 decisions `/drift` reported PSI drift on all five features + significant KS, `drift_detected: true`.
- Prometheus scraped `api:8000/metrics`: target **UP**; Grafana dashboard rendered requests, p95 latency, model-loaded gauge, and drift panel.
- Screenshots refreshed: `grafana.png`, `prometheus.png`; existing `ci_actions.png`, `api_docs.png`, `ui.png`, `logs.png`.

> Local Docker Hub builds were blocked by the machine's DNS (registry lookups fail);
> the GitHub Actions Docker build is the authoritative image-build evidence.
> The Render/Railway deployment is the remaining proof of the container in the cloud.

## 4. Evidence map (report page 3)

| Screenshot | File | What it proves |
|---|---|---|
| GitHub Actions | `docs/screenshots/ci_actions.png` | lint + pytest + image build/push green |
| API docs | `docs/screenshots/api_docs.png` | FastAPI contract |
| UI | `docs/screenshots/ui.png` | Streamlit decision console |
| Grafana | `docs/screenshots/grafana.png` | service + drift dashboard |
| Logs | `docs/screenshots/logs.png` | structured JSON request logs |
| Prometheus | `docs/screenshots/prometheus.png` | scrape target UP |
| Containers | `docs/screenshots/containers.png` | **pending** — capture `docker compose ps` after deployment |

## 5. Remaining work — owner split

### Hayyan Haider (23L-0727) — cloud deployment + live evidence

1. Create the Render Blueprint from `render.yaml` (API + UI), set the `sync: false`
   secrets: `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`
   (DagsHub), `GITHUB_TOKEN`, optional `RETRAIN_WEBHOOK_URL`.
   The API needs the DagsHub credentials to download the registered
   `AutoScaleRLPolicy` checkpoint at startup (no weights are baked into git).
2. Add GitHub repository secrets: `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`
   (needed by the retrain workflow) and `RENDER_DEPLOY_HOOK_URL` (optional).
3. Wait for `/health` to report `model_loaded: true`; capture `GET /health`,
   one `POST /predict`, and the Streamlit UI from the **live** URLs.
4. Trigger `POST /retrain` once (or run the `retrain` workflow manually) and
   screenshot the green workflow run; confirm `dvc repro` re-registers Staging.
5. Send Abdul Raheem: live API URL, live UI URL, screenshots, run link.
6. Update `scripts/make_phase2_report.py` constants `LIVE_API` / `LIVE_UI` if the
   Render hostnames differ, then run `python scripts/make_phase2_report.py`.

### Bilal Kashif (23L-0757) — repo integrity, evidence pack, submission

1. Re-author the three Phase 2 commits currently using `bilal.kashif@example.com`
   to his real GitHub email (or add one substantive signed commit), so the repo
   contributor graph is correct. Same note applies to Hayyan's placeholder email.
2. Verify a clean clone: `dvc pull` restores `configs/env_params.json`,
   `configs/reference_stats.json`, `models/dqn_policy.pt`; `pytest` passes.
3. Capture `docs/screenshots/containers.png` from `docker compose ps` after the
   stack is up (API, UI, Prometheus, Grafana all healthy).
4. Re-run `python scripts/make_terminal_shots.py` if `raw/containers.txt` is added;
   otherwise use the real `docker compose ps` screenshot.
5. Update `docs/screenshots.dvc` (`dvc add docs/screenshots`) and `dvc push`.
6. Rebuild the PDF (`python scripts/make_phase2_report.py`), then package:
   `python scripts/package_phase2.py`.
7. Verify the zip contains Dockerfile, compose, `.github/workflows/`, DVC config,
   requirements, README, architecture diagram, PDF; and excludes data/models/.git.
8. Upload `<GroupRollNumbers>_Phase2.zip` and the public GitHub link on LMS.

### Abdul Raheem (23L-0588) — done in this pass

- Verified Phase 1 pipeline and Phase 2 implementation.
- Refreshed monitoring evidence and report assets.
- Removed scratch CI-scraping scripts, empty milestone file, local-only Dockerfile.
- Added this checklist and QA/verification notes.
- Committed the Phase 2 report PDF, checklist, and screenshot changes.

## 6. Commands

```bash
# local stack
dvc pull
docker compose up --build

# API smoke
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"request_rate":80,"p95_latency_ms":180,"utilization":0.7,
       "queue_length":12,"active_instances":2,"minute_of_day":720}'

# quality gates
python -m ruff check src tests ui scripts
python -m pytest -q

# report + zip
python scripts/make_architecture_diagram.py
python scripts/make_phase2_report.py
python scripts/package_phase2.py
```
