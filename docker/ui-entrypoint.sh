#!/bin/sh
# Streamlit entrypoint for platforms that inject a PORT (Render, Railway, ...).
set -e
exec streamlit run ui/app.py \
  --server.address=0.0.0.0 \
  --server.port="${PORT:-8501}" \
  --server.headless=true \
  --browser.gatherUsageStats=false
