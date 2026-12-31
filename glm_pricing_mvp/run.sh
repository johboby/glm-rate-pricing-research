#!/usr/bin/env bash
# 一键启动本地工作台
set -e
cd "$(dirname "$0")"
python3 -c "import streamlit" 2>/dev/null || pip install -q -r requirements.txt
exec streamlit run app.py --server.headless true --browser.gatherUsageStats false "$@"
