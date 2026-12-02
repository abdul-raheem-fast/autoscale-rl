"""Render the Phase 2 architecture diagram to docs/architecture.png.

Pure matplotlib so the diagram is reproducible in CI without graphviz.
Run:  python scripts/make_architecture_diagram.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("docs/architecture.png")

C_DATA = "#dbeafe"
C_DVC = "#bfdbfe"
C_ML = "#ede9fe"
C_CI = "#fef3c7"
C_SERVE = "#dcfce7"
C_MON = "#fee2e2"
C_EDGE = "#334155"


def box(ax, x, y, w, h, title, lines=(), color="#ffffff", title_size=10, body_size=7.5):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                           linewidth=1.2, edgecolor=C_EDGE, facecolor=color, zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", color="#0f172a", zorder=3)
    if lines:
        ax.text(x + w / 2, y + h - 8.0, "\n".join(lines), ha="center", va="top",
                fontsize=body_size, color="#1e293b", zorder=3, linespacing=1.45)


def arrow(ax, start, end, label="", color=C_EDGE, style="-|>", rad=0.0, size=9):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12,
                                 linewidth=1.3, color=color, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 1.2, label,
                ha="center", va="bottom", fontsize=size, color="#475569",
                style="italic", zorder=4)


def poly_arrow(ax, points, color=C_EDGE):
    """Orthogonal routed arrow (avoids crossing boxes)."""
    for start, end in zip(points[:-2], points[1:-1]):
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color,
                linewidth=1.4, zorder=1, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.4, color=color, zorder=1))


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 9.4), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 97.5, "AutoScale-RL - Phase 2 Architecture", ha="center", va="top",
            fontsize=18, fontweight="bold", color="#0f172a")
    ax.text(50, 93.8, "Data + DVC  ->  MLflow registry  ->  CI/CD  ->  containerized serving  ->  monitoring & retraining",
            ha="center", va="top", fontsize=9.5, color="#475569")

    # ----------------------------------------------------------- data plane
    box(ax, 2, 74, 20, 15, "Data source",
        ["NASA HTTP Jul-1995 trace", "pinned Wayback snapshot", "~1.9M log lines"], C_DATA)
    box(ax, 26, 72.5, 40, 18, "DVC pipeline (dvc repro)",
        ["ingest -> extract -> validate -> env_config",
         "baseline (threshold/random) -> reference_stats.json",
         "train_dqn (Double-DQN) -> evaluate (held-out days)",
         "dvc.lock records code/params/data hashes"], C_DVC)
    box(ax, 70, 74, 28, 15, "DagsHub DVC remote",
        ["versioned datasets, configs,", "checkpoints and reports", "dvc pull / dvc push"], C_DVC)

    arrow(ax, (22, 81.5), (26, 81.5), "raw trace")
    arrow(ax, (66, 81.5), (70, 81.5), "artifacts")

    # ------------------------------------------------------ MLflow registry
    box(ax, 30, 54, 24, 13, "MLflow tracking (DagsHub)",
        ["every stage logs params,", "metrics and artifacts"], C_ML)
    box(ax, 56, 54, 24, 13, "Model Registry",
        ["AutoScaleRLPolicy", "stage: Staging / Production"], C_ML)

    arrow(ax, (46, 72.5), (40, 67.2), rad=0.0)
    ax.text(47.5, 70.4, "log runs", ha="left", va="center", fontsize=9,
            color="#475569", style="italic", zorder=4)
    arrow(ax, (54, 60.5), (56, 60.5), "register")

    # ------------------------------------------------------------- CI / CD
    box(ax, 2, 32, 18, 14, "GitHub repository",
        ["main branch", "PRs + workflow files"], C_CI)
    box(ax, 24, 31, 28, 16, "GitHub Actions CI/CD",
        ["lint (ruff)", "pytest (unit + API)", "build image -> push GHCR",
         "deploy hook (Render)"], C_CI)
    box(ax, 56, 32, 17, 14, "Container registry",
        ["ghcr.io image", "api + ui"], C_CI)

    arrow(ax, (20, 39), (24, 39), "push")
    arrow(ax, (52, 39), (56, 39), "build/push")

    # -------------------------------------------------------------- serving
    box(ax, 2, 8, 28, 17, "Render deployment",
        ["api service  (health /health)",
         "ui service   (Streamlit)",
         "same Dockerfile, $PORT aware"], C_SERVE)
    box(ax, 36, 9, 31, 18, "FastAPI inference container",
        ["POST /predict   GET /health   GET /ready",
         "GET /drift   POST /retrain   GET /metrics",
         "model: local checkpoint -> MLflow Registry"], C_SERVE)
    box(ax, 73, 10, 24, 15, "Streamlit console",
        ["policy playground", "health + drift view"], C_SERVE)

    arrow(ax, (64, 32), (60, 27.2))
    ax.text(64.5, 29.4, "pull image", ha="left", va="center", fontsize=9,
            color="#475569", style="italic", zorder=4)
    arrow(ax, (30, 17), (36, 17), "deploy")
    arrow(ax, (67, 18), (73, 18), "REST")

    # ----------------------------------------------------------- monitoring
    box(ax, 34, 0.5, 21, 7, "Prometheus", ["scrapes /metrics every 15s"], C_MON)
    box(ax, 59, 0.5, 23, 7, "Grafana", ["dashboards + alert rules"], C_MON)
    box(ax, 86, 0.5, 12, 7, "Retrain hook", ["POST /retrain"], C_MON, title_size=9)

    arrow(ax, (51.5, 9), (46, 7.7))
    arrow(ax, (55, 4), (59, 4))
    arrow(ax, (82, 4), (86, 4), "alert")

    # alert -> retrain hook -> CI (repository_dispatch), routed above the
    # container registry so no box or label is crossed.
    poly_arrow(ax, [(92, 7.7), (92, 50), (52, 50), (52, 47.2)], color="#b91c1c")
    ax.text(72, 51.2, "repository_dispatch 'retrain'", ha="center", va="bottom",
            fontsize=8, color="#b91c1c", style="italic", zorder=4)

    # retraining loop back into the pipeline
    retrain = FancyArrowPatch((24, 47), (27.5, 72.5), arrowstyle="-|>", mutation_scale=12,
                              linewidth=1.5, color="#b91c1c", zorder=1, linestyle="--")
    ax.add_patch(retrain)
    ax.text(14.5, 60, "retrain.yml\n-> dvc repro", ha="center", va="center",
            fontsize=8, color="#b91c1c", style="italic", zorder=4)

    ax.text(50, -2.2,
            "Retraining loop: drift alert -> POST /retrain -> GitHub repository_dispatch -> retrain.yml -> dvc repro -> MLflow registry -> new deploy",
            ha="center", va="top", fontsize=8.5, color="#b91c1c")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT} and {OUT.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
