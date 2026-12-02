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

import httpx
import pandas as pd
import streamlit as st

DEFAULT_API = os.environ.get("API_URL", "http://localhost:8000")


def normalize_api(url: str) -> str:
    url = (url or DEFAULT_API).strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


st.set_page_config(page_title="AutoScale-RL Console", page_icon="📈", layout="wide")

st.title("📈 AutoScale-RL — Autoscaling Policy Console")
st.caption("Double-DQN policy trained in a container-traffic simulator · served via FastAPI")

with st.sidebar:
    st.header("API")
    api_url = normalize_api(st.text_input("API URL", value=DEFAULT_API))
    if st.button("Check health", use_container_width=True):
        try:
            r = httpx.get(f"{api_url}/health", timeout=5)
            st.session_state["health"] = r.json()
        except Exception as exc:  # noqa: BLE001 - surface in the UI
            st.session_state["health"] = {"status": "unreachable", "error": str(exc)}
    health = st.session_state.get("health")
    if health:
        status = health.get("status", "unknown")
        st.metric("Service", status.upper())
        st.write("Model loaded:", health.get("model_loaded"))
        if health.get("model"):
            st.caption(f"source: {health['model'].get('source')}")
        if health.get("env"):
            st.caption(f"SLA: {health['env'].get('sla_latency_ms')} ms · "
                       f"max instances: {health['env'].get('max_instances')}")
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
                response = httpx.post(f"{api_url}/predict", json=payload, timeout=10)
                if response.status_code != 200:
                    st.error(f"API {response.status_code}: {response.text}")
                else:
                    result = response.json()
                    st.session_state.setdefault("history", []).insert(0, {
                        "action": result["action_name"],
                        "q_hold": round(result["q_values"][1], 3),
                        "latency_ms": result["inference_latency_ms"],
                        "rate": request_rate,
                    })
                    icon = {"scale_up": "⬆️", "hold": "⏸", "scale_down": "⬇️"}.get(
                        result["action_name"], "❔")
                    st.metric("Action", f"{icon} {result['action_name']}")
                    st.caption(f"inference: {result['inference_latency_ms']:.2f} ms · "
                               f"model: {result['model']['source']}")
                    q_df = pd.DataFrame({
                        "action": ["scale_down", "hold", "scale_up"],
                        "Q-value": result["q_values"],
                    }).set_index("action")
                    st.bar_chart(q_df, height=260)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not reach the API at {api_url}: {exc}")
        else:
            st.info("Set the signals and press **Predict scaling action**.")

        if st.session_state.get("history"):
            st.subheader("Recent decisions")
            st.dataframe(pd.DataFrame(st.session_state["history"]),
                         use_container_width=True, height=220)

# --------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------
with tab_monitor:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Service health")
        try:
            r = httpx.get(f"{api_url}/health", timeout=5)
            st.json(r.json())
        except Exception as exc:  # noqa: BLE001
            st.error(f"health unavailable: {exc}")
    with col2:
        st.subheader("Drift (PSI / KS)")
        try:
            r = httpx.get(f"{api_url}/drift", timeout=5)
            drift = r.json()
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
        text = httpx.get(f"{api_url}/metrics", timeout=5).text
        interesting = [line for line in text.splitlines()
                       if line.startswith(("autoscale_", "# HELP autoscale_"))]
        st.code("\n".join(interesting[:80]), language="text")
    except Exception as exc:  # noqa: BLE001
        st.error(f"metrics unavailable: {exc}")
