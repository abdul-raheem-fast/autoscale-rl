"""Capture UI screenshots with Playwright driving the installed Edge browser.

No browser download is needed: ``channel="msedge"`` uses the system Edge.

Run (after `docker compose up -d` and/or a local uvicorn/streamlit):
    python scripts/capture_screenshots.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("docs/screenshots")
OUT.mkdir(parents=True, exist_ok=True)


def capture_api(page) -> None:
    page.goto("http://127.0.0.1:8000/docs", wait_until="networkidle", timeout=60000)
    page.wait_for_selector("text=AutoScale-RL Policy API", timeout=30000)
    page.screenshot(path=str(OUT / "api_docs.png"), full_page=False)


def capture_ui(page) -> None:
    page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector("text=AutoScale-RL", timeout=60000)
    page.wait_for_timeout(2500)
    button = page.get_by_role("button", name="Predict scaling action")
    if button.count():
        button.first.click()
        page.wait_for_timeout(3000)
    page.screenshot(path=str(OUT / "ui.png"), full_page=False)


def capture_grafana(page) -> None:
    page.goto("http://127.0.0.1:3000/d/autoscale-rl", wait_until="domcontentloaded",
              timeout=60000)
    page.wait_for_selector("text=Requests (last 5m)", timeout=60000)
    page.wait_for_timeout(7000)  # let transient Grafana toasts dismiss
    page.screenshot(path=str(OUT / "grafana.png"), full_page=False)


def capture_prometheus(page) -> None:
    page.goto("http://127.0.0.1:9090/targets", wait_until="domcontentloaded",
              timeout=60000)
    page.wait_for_selector("text=autoscale-api", state="attached", timeout=60000)
    page.wait_for_timeout(2500)
    page.screenshot(path=str(OUT / "prometheus.png"), full_page=False)


def capture_github_actions(page) -> None:
    page.goto("https://github.com/abdul-raheem-fast/autoscale-rl/actions",
              wait_until="domcontentloaded", timeout=90000)
    page.wait_for_timeout(6000)
    page.screenshot(path=str(OUT / "ci_actions.png"), full_page=False)


CAPTURES = {
    "api_docs": capture_api,
    "ui": capture_ui,
    "grafana": capture_grafana,
    "prometheus": capture_prometheus,
    "ci": capture_github_actions,
}


def main() -> None:
    targets = sys.argv[1:] or list(CAPTURES)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1600, "height": 1000},
                                      device_scale_factor=1)
        page = context.new_page()
        for name in targets:
            fn = CAPTURES.get(name)
            if fn is None:
                print(f"unknown capture {name!r}; choose from {list(CAPTURES)}")
                continue
            try:
                fn(page)
                print(f"captured {name} -> {OUT / (name + '.png')}")
            except Exception as exc:  # noqa: BLE001 - one failed page must not stop the rest
                print(f"FAILED {name}: {exc}")
        browser.close()


if __name__ == "__main__":
    main()
