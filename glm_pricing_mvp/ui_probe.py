"""
ui_probe.py —— AppTest 用的 UI 探针（不是产品入口）

通过环境变量 MVP_UI_PAGE 选择渲染某一页，并注入已完成的 session_state，
使 streamlit.testing.v1.AppTest 能在无浏览器下跑通全流程 UI 回归。
"""
import os

import streamlit as st

import app as A
import contract
import engine
import sample_data

PAGE = os.environ.get("MVP_UI_PAGE", "data")

# 构造一份已通过契约校验的中等规模数据
df = sample_data.simulate(6000, seed=20261230, with_posterior_hint=True)
roles = {"exposure": "exposure", "claim_count": "claim_count",
         "total_loss": "total_loss", "policy_id": "policy_id"}
cr = contract.validate(df, roles)
cat = ["region", "vehicle", "age_band"]
base = {c: sample_data.LEVELS[c][0] for c in cat}
config = {"cat_cols": cat, "base_levels": base, "p": 1.5, "seed": 42,
          "test_size": 0.30, "p_grid": [1.1, 1.3, 1.5, 1.7, 1.9],
          "engine": "numpy_irls", "split": "random_row"}

S = st.session_state
if PAGE != "data":
    S.raw = df
    S.contract = cr
    S.roles = roles
    S.snapshot_dir = None
    S.advanced_spec = None
    S.cat_cols = cat
    S.base_levels = base
    S.config = config
    S.confirmed = PAGE not in ("spec",)
    S.warnings = []
    if PAGE in ("fit", "diag", "export"):
        S.result = engine.fit_project(config, cr.df)
    else:
        S.result = None

pages = {"data": A.page_data, "spec": A.page_spec, "fit": A.page_fit,
         "diag": A.page_diag, "export": A.page_export, "notes": A.page_notes}
pages[PAGE]()
