"""Build the Phase 2 PDF report (3-4 pages) with reportlab.

Run:  python scripts/make_phase2_report.py
Output: docs/Phase2_Report.pdf

Screenshots are optional: any PNG in docs/screenshots/ is embedded; missing
ones are replaced by a short placeholder so the report still builds in CI.
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "Phase2_Report.pdf"
SHOTS = ROOT / "docs" / "screenshots"
DIAGRAM = ROOT / "docs" / "architecture.png"

GITHUB = "https://github.com/abdul-raheem-fast/autoscale-rl"
DAGSHUB = "https://dagshub.com/abdul-raheem-fast/autoscale-rl"
MLFLOW = "https://dagshub.com/abdul-raheem-fast/autoscale-rl.mlflow"
LIVE_API = "https://autoscale-rl-api.onrender.com"
LIVE_UI = "https://autoscale-rl-ui.onrender.com"

INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#475569")
ACCENT = colors.HexColor("#1d4ed8")
RULE = colors.HexColor("#cbd5e1")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle("DocTitle", parent=styles["Title"], fontName="Helvetica-Bold",
                          fontSize=21, leading=25, textColor=INK, spaceAfter=4))
styles.add(ParagraphStyle("Sub", parent=styles["Normal"], fontName="Helvetica",
                          fontSize=9.5, leading=13, textColor=MUTED, alignment=TA_CENTER))
styles.add(ParagraphStyle("H", parent=styles["Heading2"], fontName="Helvetica-Bold",
                          fontSize=12.5, leading=15, textColor=ACCENT,
                          spaceBefore=10, spaceAfter=4))
styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica",
                          fontSize=9.2, leading=12.4, textColor=INK, spaceAfter=4))
styles.add(ParagraphStyle("Small", parent=styles["Normal"], fontName="Helvetica",
                          fontSize=8.0, leading=10.4, textColor=MUTED))
styles.add(ParagraphStyle("Cap", parent=styles["Normal"], fontName="Helvetica-Oblique",
                          fontSize=7.6, leading=9.4, textColor=MUTED, alignment=TA_CENTER))
styles.add(ParagraphStyle("LinkCell", parent=styles["Normal"], fontName="Helvetica",
                          fontSize=8.2, leading=10, textColor=INK))
styles.add(ParagraphStyle("Mono", parent=styles["Normal"], fontName="Courier",
                          fontSize=7.6, leading=9.6, textColor=INK,
                          backColor=colors.HexColor("#f1f5f9"), borderPadding=4))


def p(text, style="Body"):
    return Paragraph(text, styles[style])


def link(url, label=None):
    return f'<link href="{url}" color="#1d4ed8">{label or url}</link>'


def link_cell(url, label=None):
    """Clickable table cell (plain strings in a Table are not parsed as markup)."""
    text = f'<link href="{url}"><font color="#1d4ed8">{label or url}</font></link>'
    return Paragraph(text, styles["LinkCell"])


def bullets(items):
    return [Paragraph(f"&bull;&nbsp;&nbsp;{item}", styles["Body"]) for item in items]


def shot(name, caption, width=8.4 * cm, height=5.1 * cm):
    path = SHOTS / name
    if path.exists():
        return [Image(str(path), width=width, height=height), p(caption, "Cap")]
    return [p(f"<i>[{caption}]</i>", "Cap")]


def page_number(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.6)
    canvas.line(2 * cm, 1.55 * cm, A4[0] - 2 * cm, 1.55 * cm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.1 * cm, "AutoScale-RL - MLOps Phase 2 report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page} / 4")
    canvas.restoreState()


def build() -> None:
    doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.7 * cm, bottomMargin=2.1 * cm,
                            title="AutoScale-RL - Phase 2 Report",
                            author="Abdul Raheem, Hayyan Haider, Bilal Kashif")
    story = []

    # ------------------------------------------------------------- page 1
    story += [
        p("AutoScale-RL", "DocTitle"),
        p("Productionizing a safe reinforcement-learning autoscaler", "Sub"),
        Spacer(1, 2),
        p("MLOps course project (Fall 2026) - BCS-7A<br/>"
          "M. Abdul Raheem (23L-0588) &nbsp;|&nbsp; M. Hayyan Haider (23L-0727) &nbsp;|&nbsp; Bilal Kashif (23L-0757)", "Sub"),
        Spacer(1, 8),
        p("1. Project summary", "H"),
        p("AutoScale-RL treats container autoscaling as a sequential decision problem. A Double-DQN "
          "agent, written from scratch in PyTorch, decides every minute whether a web service should "
          "<b>scale down</b>, <b>hold</b>, or <b>scale up</b>. It is trained inside a simulator that replays "
          "the NASA HTTP July-1995 trace, with a reward that trades infrastructure cost against SLA "
          "violations and scaling instability. Phase 1 delivered the reproducible DVC + MLflow pipeline; "
          "Phase 2 wraps that model in a production service: a FastAPI inference API, a Streamlit console, "
          "a Docker Compose stack, GitHub Actions CI/CD, Prometheus/Grafana monitoring, PSI/KS drift "
          "detection, and an automated retraining hook.", "Body"),
        Spacer(1, 4),
        Table([
            ["Artifact", "Location"],
            ["GitHub repository", link_cell(GITHUB, "github.com/abdul-raheem-fast/autoscale-rl")],
            ["DagsHub (data + MLflow)", link_cell(DAGSHUB, "dagshub.com/abdul-raheem-fast/autoscale-rl")],
            ["MLflow tracking server", link_cell(MLFLOW, "dagshub.com/abdul-raheem-fast/autoscale-rl.mlflow")],
            ["Live API (Render)", link_cell(LIVE_API + "/health", "autoscale-rl-api.onrender.com/health")],
            ["Live UI (Render)", link_cell(LIVE_UI, "autoscale-rl-ui.onrender.com")],
        ], colWidths=[5.2 * cm, 11.8 * cm], style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.4),
            ("TEXTCOLOR", (0, 0), (-1, -1), INK),
            ("GRID", (0, 0), (-1, -1), 0.4, RULE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])),
        Spacer(1, 3),
        p("Deployment note: both services are live on Render, deployed from the "
          "<font face='Courier'>render.yaml</font> blueprint. The API pulls "
          "<font face='Courier'>AutoScaleRLPolicy</font> (Staging) from the DagsHub registry at startup and "
          "reports <font face='Courier'>model_loaded: true</font>. Free-tier instances sleep when idle, so the "
          "first request can take up to a minute. The stack also runs locally with a single "
          "<font face='Courier'>docker compose up --build</font>.", "Small"),
        Spacer(1, 6),
        p("2. What Phase 2 adds", "H"),
        *bullets([
            "<b>Inference API</b> - FastAPI service exposing <font face='Courier'>POST /predict</font>, "
            "<font face='Courier'>GET /health</font>, <font face='Courier'>/ready</font>, "
            "<font face='Courier'>/drift</font>, <font face='Courier'>POST /retrain</font>, "
            "<font face='Courier'>/metrics</font>, and OpenAPI docs.",
            "<b>Model resolution chain</b> - explicit <font face='Courier'>MODEL_PATH</font> &rarr; "
            "local DVC checkpoint &rarr; MLflow Model Registry (Staging) on DagsHub, so a container can "
            "start from a registered version without baking weights into git.",
            "<b>Streamlit console</b> - interactive policy playground plus a monitoring view for health, "
            "drift, and raw Prometheus metrics.",
            "<b>One-command stack</b> - Dockerfile + Compose bring up API, UI, Prometheus, and Grafana.",
            "<b>CI/CD</b> - GitHub Actions lint (ruff), pytest, Docker build, GHCR push, and an optional "
            "Render deploy hook on <font face='Courier'>main</font>.",
            "<b>Monitoring &amp; retraining</b> - Prometheus counters/histograms/gauges, Grafana dashboards "
            "and alert rules, structured JSON logs, PSI + two-sample KS drift detection, and a "
            "<font face='Courier'>POST /retrain</font> hook that dispatches the retraining workflow.",
        ]),
        Spacer(1, 6),
        p("3. Phase 1 result (held-out days)", "H"),
        Table([
            ["Policy", "Mean reward", "Cost units", "SLA violation minutes"],
            ["Threshold baseline", "-1780", "1426", "980"],
            ["Double-DQN (ours)", "-1353", "1344", "955"],
        ], colWidths=[6.2 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm], style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold"),
            ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#dcfce7")),
            ("FONTSIZE", (0, 0), (-1, -1), 8.6),
            ("GRID", (0, 0), (-1, -1), 0.4, RULE),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])),
        p("Evaluated on six held-out calendar days (days 22-27) never seen during training; seeds fixed at 20260907.", "Small"),
        PageBreak(),
    ]

    # ------------------------------------------------------------- page 2
    story += [
        p("4. Architecture", "H"),
        p("The diagram shows the full path from the pinned public trace through the DVC pipeline and "
          "DagsHub remote, into MLflow tracking and the model registry, then through CI/CD to the "
          "containerized API/UI, and finally the monitoring and retraining loop. The red path is the "
          "closed loop: a drift alert calls <font face='Courier'>POST /retrain</font>, which sends a "
          "GitHub <font face='Courier'>repository_dispatch</font>; the retrain workflow replays "
          "<font face='Courier'>dvc repro</font>, pushes new artifacts, and re-registers the policy.", "Body"),
        Spacer(1, 4),
    ]
    if DIAGRAM.exists():
        story += [Image(str(DIAGRAM), width=17.0 * cm, height=10.0 * cm),
                  p("Figure 1 - Phase 2 architecture: data/DVC, MLflow registry, CI/CD, serving, monitoring, and the retraining loop.", "Cap")]
    else:
        story += [p("[architecture diagram missing - run scripts/make_architecture_diagram.py]", "Cap")]
    story += [
        Spacer(1, 8),
        p("5. Service contract", "H"),
        Table([
            ["Endpoint", "Purpose", "Observability"],
            ["GET /health", "Liveness, loaded model metadata, uptime", "model_loaded gauge"],
            ["GET /ready", "Readiness (503 until model + config loaded)", "Kubernetes/Render probes"],
            ["POST /predict", "One scaling decision from 6 raw signals", "latency histogram, action counter"],
            ["GET /drift", "PSI per feature + KS on arrivals", "drift gauge, PSI per feature"],
            ["POST /retrain", "Fire GitHub dispatch / webhook / local queue", "retrain counter, cooldown"],
            ["GET /metrics", "Prometheus exposition", "scraped every 15 s"],
        ], colWidths=[3.6 * cm, 8.2 * cm, 5.2 * cm], style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.0),
            ("GRID", (0, 0), (-1, -1), 0.4, RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ])),
        Spacer(1, 6),
        p("The 7-dimensional observation is built exactly as in the simulator: normalised arrival rate, "
          "p95 latency over 3x SLA, utilisation, queue over the p99 rate, instances over max instances, "
          "and sin/cos time-of-day. Serving therefore cannot silently diverge from training.", "Body"),
        PageBreak(),
    ]

    # ------------------------------------------------------------- page 3
    story += [
        p("6. Evidence - CI/CD, containers, API/UI, monitoring", "H"),
        p("Screenshots are captured from the running stack and the GitHub Actions run; they are also "
          "stored under <font face='Courier'>docs/screenshots/</font>.", "Body"),
        Spacer(1, 4),
    ]
    grid = [
        ("ci_actions.png", "GitHub Actions: lint + pytest + Docker build"),
        ("api_docs.png", "FastAPI OpenAPI docs at /docs"),
        ("ui.png", "Streamlit policy console"),
        ("grafana.png", "Grafana service health and drift dashboard"),
        ("logs.png", "Structured JSON request logs from the API container"),
        ("prometheus.png", "Prometheus target UP - API scraped every 15 s"),
        ("containers.png", "docker compose: API, UI, Prometheus, Grafana up and healthy"),
        ("live_render.png", "Live Render deployment: /health, /predict, UI"),
    ]
    rows = []
    for i in range(0, len(grid), 2):
        # 8 shots in a 2x4 grid: keep the original aspect ratio, just smaller.
        size = {"width": 7.6 * cm, "height": 4.6 * cm}
        left = shot(*grid[i], **size)
        right = shot(*grid[i + 1], **size) if i + 1 < len(grid) else [p("", "Cap")]
        rows.append([left, right])
    for row in rows:
        story.append(Table([row], colWidths=[8.5 * cm, 8.5 * cm],
                           style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                             ("LEFTPADDING", (0, 0), (-1, -1), 1),
                                             ("RIGHTPADDING", (0, 0), (-1, -1), 1),
                                             ("TOPPADDING", (0, 0), (-1, -1), 2),
                                             ("BOTTOMPADDING", (0, 0), (-1, -1), 2)])))
        story.append(Spacer(1, 2))
    story += [PageBreak()]

    # ------------------------------------------------------------- page 4
    story += [
        p("Reproduce locally", "H"),
        p("git clone " + GITHUB + "<br/>"
          "docker compose up --build<br/>"
          "API: http://localhost:8000/docs &nbsp; UI: http://localhost:8501 &nbsp; "
          "Prometheus: http://localhost:9090 &nbsp; Grafana: http://localhost:3000", "Mono"),
        Spacer(1, 4),
        p("7. Monitoring, drift and retraining", "H"),
        p("Every request increments a Prometheus counter labelled by method/path/status and records a "
          "latency histogram; predictions are counted per action, and the last Q-spread is exported as a "
          "gauge. The API also emits one structured JSON log line per request, so the container log "
          "stream is directly ingestable by Loki or CloudWatch without a parser.", "Body"),
        p("Drift is computed on a rolling window of served signals (default 512 decisions, minimum 30). "
          "PSI compares the window against decile histograms of normal behaviour that the <i>baseline</i> "
          "DVC stage records on <b>training</b> days into <font face='Courier'>configs/reference_stats.json</font>; "
          "a two-sample Kolmogorov-Smirnov test complements it on the arrival-rate sample. PSI above 0.2, "
          "or a KS statistic above its 5% critical value, raises the drift gauge, Grafana alert, and "
          "the <font face='Courier'>ModelDriftDetected</font> rule. Reference data never comes from the "
          "held-out evaluation days, so the detector is not tuned to the test set.", "Body"),
        p("The retraining hook is deliberately outside the API process. <font face='Courier'>POST /retrain</font> "
          "prefers a GitHub <font face='Courier'>repository_dispatch</font> (event <font face='Courier'>retrain</font>), "
          "falls back to a generic webhook, and finally writes a JSON request into a queue directory. The "
          "<font face='Courier'>retrain.yml</font> workflow checks out the repo, authenticates the DagsHub "
          "remote, runs <font face='Courier'>dvc repro</font>, pushes artifacts, and lets the evaluation "
          "stage re-register the policy in MLflow. A 300-second cooldown prevents alert storms from "
          "starting concurrent trainings.", "Body"),
        Spacer(1, 4),
        p("8. CI/CD and deployment", "H"),
        p("On every push and pull request, CI runs ruff, the full pytest suite, and a Docker build. On "
          "<font face='Courier'>main</font> the image is pushed to GitHub Container Registry with branch, "
          "SHA, and <font face='Courier'>latest</font> tags. The deploy job calls a Render deploy hook when the "
          "<font face='Courier'>RENDER_DEPLOY_HOOK_URL</font> secret is configured; otherwise it exits cleanly. "
          "<font face='Courier'>render.yaml</font> defines two web services from the same image (API and UI), "
          "with <font face='Courier'>/health</font> as the health check and <font face='Courier'>$PORT</font> "
          "support in the container command.", "Body"),
        Spacer(1, 4),
        p("9. Limitations and next steps", "H"),
        *bullets([
            "The policy is trained on a 1995 trace; production traffic will drift, which is exactly why the "
            "drift monitor and retraining hook exist. A shadow-mode promotion gate is the next safety step.",
            "The retraining workflow retrains and registers a new Staging version; promotion to Production "
            "is intentionally manual until an evaluation gate is added.",
            "The UI is a demonstration console, not a multi-tenant control plane; authentication and rate "
            "limiting belong at the ingress layer.",
            "The Render deployment runs on the free tier: instances sleep when idle (cold start up to about "
            "a minute) and have limited CPU, which is fine for a demo but not for production traffic.",
        ]),
        Spacer(1, 6),
        p("10. Conclusion", "H"),
        p("Phase 1 proved that a from-scratch RL policy can beat a rule-based autoscaler on held-out days "
          "while remaining fully reproducible. Phase 2 turns that experiment into an operable service: a "
          "documented REST contract, a single-command container stack, automated lint/test/build/deploy, "
          "live service and drift telemetry, and a retraining loop that closes back into the DVC pipeline. "
          "The result is a complete MLOps lifecycle rather than a notebook model.", "Body"),
    ]

    doc.build(story, onFirstPage=page_number, onLaterPages=page_number)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
