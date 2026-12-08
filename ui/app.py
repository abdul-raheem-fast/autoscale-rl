"""Streamlit console for the AutoScale-RL policy service.

Two tabs:
  * Policy playground — set live service signals, call POST /predict, inspect
    the chosen action and Q-values.
  * Monitoring — readiness/health, PSI/KS drift report, key Prometheus gauges.

Run inside compose (API_URL=http://api:8000) or locally:
    streamlit run ui/app.py
"""
from __future__ import annotations

import os
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st

DEFAULT_API = os.environ.get("API_URL", "http://localhost:8000")
ACTION_PRESENTATION = {
    0: ("scale_down", "↓", "Scale down"),
    1: ("hold", "⏸", "Hold"),
    2: ("scale_up", "↑", "Scale up"),
}
STATUS_LABELS = {"ok": "Healthy", "degraded": "Degraded"}
REQUEST_TIMEOUT = 5.0
PREDICT_TIMEOUT = 10.0
HISTORY_LIMIT = 10


def normalize_api(url: str) -> str:
    url = (url or DEFAULT_API).strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


def api_get(api_url: str, path: str, *, timeout: float = REQUEST_TIMEOUT) -> httpx.Response:
    """GET an API path and raise on non-2xx responses."""
    response = httpx.get(f"{api_url}{path}", timeout=timeout)
    response.raise_for_status()
    return response


def fetch_health(api_url: str) -> dict:
    """Return the parsed /health payload."""
    return api_get(api_url, "/health").json()


def status_label(status: str | None, default: str = "Unknown") -> str:
    return STATUS_LABELS.get(status, default)


def q_value_frame(q_values: list[float]) -> pd.DataFrame:
    """Bar-chart frame: each action's score relative to the worst action."""
    floor = min(q_values)
    return pd.DataFrame(
        {
            "Action": [label for _, _, label in ACTION_PRESENTATION.values()],
            "Relative Q score": [value - floor for value in q_values],
        }
    ).set_index("Action")


def format_uptime(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


st.set_page_config(page_title="AutoScale-RL Console", page_icon="📈", layout="wide")

st.title("📈 AutoScale-RL — Autoscaling Policy Console")
st.caption("Double-DQN policy trained in a container-traffic simulator · served via FastAPI")

with st.sidebar:
    st.header("API")
    api_url = normalize_api(st.text_input("API URL", value=DEFAULT_API))
    if st.button("Check health", use_container_width=True):
        try:
            st.session_state["health"] = fetch_health(api_url)
        except Exception as exc:  # noqa: BLE001 - surface in the UI
            st.session_state["health"] = {"status": "unreachable", "error": str(exc)}
    health = st.session_state.get("health")
    if health:
        status = status_label(health.get("status"), "Unreachable")
        model_info = health.get("model") or {}
        st.metric("API", status)
        st.caption("Policy model: " + ("loaded" if health.get("model_loaded") else "not loaded"))
        if model_info.get("source"):
            st.caption(f"Model: {model_info['source']}")
        if health.get("error"):
            st.caption(f"Health check failed: {health['error']}")
    st.divider()
    st.caption("Docs: [GitHub](https://github.com/abdul-raheem-fast/autoscale-rl) · "
               "[DagsHub](https://dagshub.com/abdul-raheem-fast/autoscale-rl)")

tab_predict, tab_monitor = st.tabs(["🎛 Policy playground", "📊 Monitoring"])

# --------------------------------------------------------------------------
# Policy playground
# --------------------------------------------------------------------------
with tab_predict:
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Service signals")
        request_rate = st.slider("Requests / minute", 0, 500, 60, step=5)
        p95 = st.slider("p95 latency (ms)", 0, 3000, 120, step=10)
        util = st.slider("Utilisation per instance", 0.0, 1.5, 0.55, step=0.05)
        queue = st.slider("Queue length (requests)", 0, 800, 0, step=10)
        instances = st.number_input("Active instances", min_value=1, max_value=64, value=2)
        minute = st.slider("Minute of day", 0, 1439, 780, step=15)
        predict_clicked = st.button("Predict scaling action", type="primary",
                                    use_container_width=True)

    with right:
        st.subheader("Decision")
        if predict_clicked:
            payload = {
                "request_rate": float(request_rate),
                "p95_latency_ms": float(p95),
                "utilization": float(util),
                "queue_length": float(queue),
                "active_instances": int(instances),
                "minute_of_day": int(minute),
            }
            try:
                response = httpx.post(f"{api_url}/predict", json=payload,
                                      timeout=PREDICT_TIMEOUT)
                if response.status_code != 200:
                    st.error(f"API {response.status_code}: {response.text}")
                else:
                    result = response.json()
                    q_values = [float(value) for value in result["q_values"]]
                    action_index = int(result["action"])
                    expected_name, icon, action_label = ACTION_PRESENTATION[action_index]
                    if result["action_name"] != expected_name:
                        st.warning("The API action name does not match its action index.")

                    st.session_state.setdefault("history", []).insert(0, {
                        "Time": datetime.now().astimezone().strftime("%H:%M:%S"),
                        "Decision": f"{icon} {action_label}",
                        "Request rate (req/min)": request_rate,
                        "Selected Q-value": q_values[action_index],
                        "Inference (ms)": result["inference_latency_ms"],
                    })
                    del st.session_state["history"][HISTORY_LIMIT:]

                    st.markdown(f"### {icon} {action_label}")
                    st.caption(f"Inference: {result['inference_latency_ms']:.2f} ms · "
                               f"model: {result['model']['source']}")
                    st.caption(
                        "Q-values are learned reward scores, not probabilities. They can be "
                        "negative; higher is preferred. Bars show each action's score above "
                        "the lowest-scoring action."
                    )
                    st.bar_chart(
                        q_value_frame(q_values),
                        y_label="Q-value advantage vs. lowest action",
                        height=260,
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not reach the API at {api_url}: {exc}")
        else:
            st.info("Set the signals and press **Predict scaling action**.")

        if st.session_state.get("history"):
            st.subheader("Recent decisions")
            st.dataframe(
                pd.DataFrame(st.session_state["history"]),
                use_container_width=True,
                hide_index=True,
                height=260,
                column_config={
                    "Request rate (req/min)": st.column_config.NumberColumn(
                        "Request rate (req/min)", format="%.0f"),
                    "Selected Q-value": st.column_config.NumberColumn(
                        "Selected Q-value", format="%.3f"),
                    "Inference (ms)": st.column_config.NumberColumn(
                        "Inference (ms)", format="%.2f"),
                },
            )

# --------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------
with tab_monitor:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Service health")
        try:
            health = fetch_health(api_url)
            health_status = status_label(health.get("status"))
            model_loaded = bool(health.get("model_loaded"))
            uptime = format_uptime(health.get("uptime_seconds", 0))

            summary = st.columns(3)
            summary[0].metric("API status", health_status)
            summary[1].metric("Policy model", "Loaded" if model_loaded else "Unavailable")
            summary[2].metric("Uptime", uptime)

            model_source = (health.get("model") or {}).get("source")
            if model_source:
                st.caption(f"Model source: {model_source}")
            if not model_loaded:
                st.warning("The policy model is unavailable. Check the API logs for details.")

            environment = health.get("env") or {}
            if environment:
                st.caption("Serving limits")
                limits = st.columns(3)
                limits[0].metric("Maximum instances", environment.get("max_instances", "—"))
                limits[1].metric("Latency target", f"{environment.get('sla_latency_ms', '—')} ms")
                limits[2].metric(
                    "Capacity per instance",
                    f"{environment.get('service_rate_per_instance', '—')} req/min",
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Health check unavailable: {exc}")
    with col2:
        st.subheader("Drift (PSI / KS)")
        try:
            drift = api_get(api_url, "/drift").json()
            if drift.get("status") == "insufficient_data":
                st.warning(f"Collecting data: {drift.get('window')} / "
                           f"{drift.get('min_samples')} decisions in window.")
            else:
                badge = "🚨 DRIFT DETECTED" if drift.get("drift_detected") else "✅ stable"
                st.metric("Status", badge)
                features = drift.get("features", {})
                if features:
                    st.dataframe(pd.DataFrame([
                        {"feature": name, "PSI": values["psi"], "drifted": values["drifted"]}
                        for name, values in features.items()
                    ]).set_index("feature"), use_container_width=True)
                ks = drift.get("ks", {}).get("arrivals")
                if ks:
                    st.caption(f"KS arrivals: D={ks['statistic']} "
                               f"(critical 5% = {ks['critical_5pct']})")
        except Exception as exc:  # noqa: BLE001
            st.error(f"drift endpoint unavailable: {exc}")

    st.divider()
    st.subheader("Prometheus metrics (raw)")
    try:
        text = api_get(api_url, "/metrics").text
        interesting = [line for line in text.splitlines()
                       if line.startswith(("autoscale_", "# HELP autoscale_"))]
        st.code("\n".join(interesting[:80]), language="text")
    except Exception as exc:  # noqa: BLE001
        st.error(f"metrics unavailable: {exc}")
