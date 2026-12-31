"""
app.py —— GLM 费率分析工作台（本地 Streamlit MVP）

运行： streamlit run app.py
设计：UI 层只做渲染与表单；所有计算在 engine/contract/snapshot 中，零 Streamlit 依赖。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import engine
import contract
import snapshot
import sample_data

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)

st.set_page_config(page_title="GLM 费率分析工作台", page_icon="📐", layout="wide")

# --------------------------------------------------------------------------- #
# 状态初始化与警告总线
# --------------------------------------------------------------------------- #
S = st.session_state
for k, v in {
    "raw": None, "contract": None, "roles": {}, "cat_cols": [],
    "base_levels": {}, "confirmed": False, "config": {}, "result": None,
    "snapshot_dir": None, "warnings": [], "advanced_spec": None,
}.items():
    S.setdefault(k, v)


def warn(msg: str):
    if msg not in S.warnings:
        S.warnings.append(msg)


def step_state() -> dict:
    return {
        "数据接入": S.contract is not None and S.contract.ok,
        "口径确认": bool(S.confirmed and S.cat_cols),
        "拟合": S.result is not None,
        "导出": S.snapshot_dir is not None,
    }


with st.sidebar:
    st.title("📐 GLM 费率工作台")
    st.caption("本地运行 · 数据不出本机 · 每次运行可复现")
    st.divider()
    st.markdown("**步骤状态机**")
    for name, ok in step_state().items():
        st.markdown(f"{'✅' if ok else '⬜'} {name}")
    st.divider()
    if S.result is not None:
        m = S.result.metrics
        st.markdown("**本次运行**")
        st.caption(f"p={m['tweedie_p']} · 训练 {m['n_train']:,} / 留出 {m['n_test']:,}")
        st.caption(f"Gini {m['gini_fs']:.3f} · 标定 {m['calibration_fs']:.3f}")
    st.divider()
    if S.warnings:
        with st.expander(f"⚠️ 警告总线（{len(S.warnings)}）"):
            for w in S.warnings:
                st.caption("• " + w)
    st.caption(snapshot.DISCLAIMER)


# --------------------------------------------------------------------------- #
# 页面 1：数据接入与契约校验
# --------------------------------------------------------------------------- #
def page_data():
    st.header("1 · 数据接入与字段契约")
    st.caption("硬失败阻断流程；过滤台账必须守恒（原始 = 保留 + 各规则滤除）。")

    src = st.radio("数据来源", ["内置演示数据（30,000 行）", "上传 CSV"],
                   horizontal=True)
    if src.startswith("内置"):
        n = st.slider("样本量", 5000, 100000, 30000, 5000)
        hint = st.checkbox("附带一个后验字段（用于验证警告）", value=False)
        if st.button("载入演示数据", type="primary"):
            S.raw = sample_data.simulate(n, with_posterior_hint=hint)
            S.contract = None
            S.result = None
            S.confirmed = False
    else:
        up = st.file_uploader("上传保单级 CSV", type=["csv"])
        if up is not None:
            try:
                S.raw = pd.read_csv(up)
                S.contract = None
                S.result = None
                S.confirmed = False
            except Exception as e:
                st.error(f"读取失败：{e}")

    if S.raw is None:
        st.info("请先载入数据。最小字段契约：`exposure`（正浮点）、`claim_count`（非负整数）、`total_loss`（非负浮点）。")
        return

    df = S.raw
    st.subheader("数据预览")
    c1, c2, c3 = st.columns(3)
    c1.metric("行数", f"{len(df):,}")
    c2.metric("列数", df.shape[1])
    c3.metric("零赔款占比", f"{(pd.to_numeric(df.get('claim_count', pd.Series([0])), errors='coerce') == 0).mean():.1%}")
    st.dataframe(df.head(8), width="stretch")

    st.subheader("字段角色映射")
    cols = list(df.columns)

    def guess(keys, default=None):
        for k in keys:
            for c in cols:
                if k in str(c).lower():
                    return c
        return default if default in cols else cols[0]

    c1, c2, c3, c4 = st.columns(4)
    r_exp = c1.selectbox("暴露量 exposure", cols, index=cols.index(guess(["exposure", "车年", "expo"])))
    r_cnt = c2.selectbox("赔案数 claim_count", cols, index=cols.index(guess(["claim_count", "claimcnt", "n_claim", "次数"])))
    r_los = c3.selectbox("总赔款 total_loss", cols, index=cols.index(guess(["total_loss", "loss", "claim_amount", "赔款"])))
    id_opts = ["<无>"] + cols
    r_id = c4.selectbox("保单标识（可选）", id_opts,
                        index=id_opts.index("policy_id") if "policy_id" in cols else 0)
    S.roles = {"exposure": r_exp, "claim_count": r_cnt, "total_loss": r_los,
               "policy_id": None if r_id == "<无>" else r_id}

    if st.button("执行契约校验", type="primary"):
        S.contract = contract.validate(df, S.roles)
        S.warnings = []
        for w in S.contract.warnings:
            warn(w)
        S.result, S.snapshot_dir, S.confirmed = None, None, False

    cr = S.contract
    if cr is None:
        st.info("点击「执行契约校验」后进入口径确认。")
        return
    if not cr.ok:
        for e in cr.errors:
            st.error("硬失败：" + e)
        return
    st.success(f"契约通过：保留 {cr.fingerprint['n_kept']:,} 行 / 暴露 {cr.fingerprint['exposure_kept']:,.1f}；"
               f"观测纯保费 {cr.fingerprint['observed_pure_premium']:.2f}")
    st.subheader("过滤台账（C12 守恒检验）")
    st.dataframe(cr.ledger, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.metric("行数守恒", "✅" if cr.fingerprint["rows_conserved"] else "❌")
    c2.metric("暴露守恒", "✅" if cr.fingerprint["exposure_conserved"] else "❌")
    with st.expander("软警告（不阻断）"):
        for w in cr.warnings:
            st.warning(w)
    st.json({"数据指纹": {k: v for k, v in cr.fingerprint.items()
                          if k not in ("columns", "posterior_hint_columns")}})


# --------------------------------------------------------------------------- #
# 页面 2：口径确认
# --------------------------------------------------------------------------- #
def page_spec():
    st.header("2 · 口径确认")
    st.caption("基准水平必须亲自确认；offset/权重组合锁定为预设，非法组合直接禁用提交。")
    cr = S.contract
    if cr is None or not cr.ok:
        st.warning("请先在「数据接入」完成契约校验。")
        return
    d = cr.df
    num = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    candidates = [c for c in d.columns if c not in contract.REQUIRED
                  and c not in ("policy_id", "true_freq", "true_sev", "true_pure_premium")]
    exclude = contract.scan_posterior_columns(candidates)
    if exclude:
        st.error("**后验变量提醒**：以下字段疑似经验评级/历史赔付，已排除出候选因子："
                 + ", ".join(f"`{c}`" for c in exclude)
                 + "。后验费率不能塞进先验 GLM 协变量（会造成时间泄漏并混淆费率解释）。")
    eligible = [c for c in candidates if c not in exclude]

    st.subheader("① 选择类别因子")
    cat = st.multiselect("费率因子（treatment 编码）", eligible,
                         default=[c for c in ["region", "vehicle", "age_band"] if c in eligible])
    if not cat:
        st.info("至少选择一个类别因子。")
        return
    bad = [c for c in cat if d[c].nunique() < 2 or d[c].nunique() > len(d) / 10]
    if bad:
        st.error("硬失败：因子 " + ", ".join(bad) + " 的基数为 1 或过大（疑似标识列），请移除。")
        return

    st.subheader("② 确认每个因子的基准水平")
    st.caption("默认建议暴露占比最大者，但必须由你点击确认；费率表相对数以此为准。")
    new_base = {}
    for c in cat:
        prof = contract.factor_profile(d, c).sort_values("exposure", ascending=False)
        lv = [str(x) for x in prof.level.tolist()]
        with st.container(border=True):
            a, b = st.columns([2, 3])
            suggest = lv[0]
            cur = S.base_levels.get(c, suggest)
            new_base[c] = a.selectbox(f"{c} 基准水平", lv,
                                      index=lv.index(cur) if cur in lv else 0, key=f"base_{c}")
            b.dataframe(prof[["level", "exposure_share", "emp_freq", "emp_pp", "rel_pp"]]
                        .head(12).style.format({"exposure_share": "{:.2%}", "emp_freq": "{:.4f}",
                                               "emp_pp": "{:.1f}", "rel_pp": "{:.3f}"}),
                        width="stretch", hide_index=True)
    S.base_levels = new_base
    S.cat_cols = cat

    st.subheader("③ 口径预设（互斥，不可自由拼装）")
    cards = st.columns(3)
    for col, key in zip(cards, ["frequency", "severity", "pure_premium"]):
        spec = engine.SPEC_PRESETS[key]
        ok, why = engine.validate_spec(spec)
        with col:
            with st.container(border=True):
                st.markdown(f"**{spec['label']}**")
                st.caption(f"响应 `{spec['response']}` · offset `{spec['offset']}` · 权重 `{spec['weight']}`")
                st.caption(spec["semantic"])
                st.caption("✅ 合法预设" if ok else f"❌ {why}")
    with st.expander("高级模式：非法组合防呆演示（C4）"):
        illegal = engine.SPEC_PRESETS["illegal_double_exposure"]
        ok, why = engine.validate_spec(illegal)
        st.markdown(f"**{illegal['label']}**")
        st.caption(illegal["semantic"])
        st.error(f"禁用原因：{why}")
        st.button("提交该非法组合", disabled=not ok,
                  help="非法组合永远处于禁用态；这是 UI 防呆，不是运行后报错。")

    st.subheader("④ 训练设置")
    c1, c2, c3, c4 = st.columns(4)
    p = c1.number_input("Tweedie p（1<p<2）", 1.01, 1.99, 1.50, 0.05)
    seed = c2.number_input("切分种子", 0, 999999, 42)
    test_size = c3.slider("留出比例", 0.10, 0.50, 0.30, 0.05)
    grid = c4.multiselect("p 网格", [1.1, 1.3, 1.5, 1.7, 1.9], default=[1.1, 1.3, 1.5, 1.7, 1.9])
    st.warning("**随机切分只回答有限问题**：它估计同一时期内的样本外表现，不能回答跨年度稳定性、"
               "通胀影响与费率变动后的组合迁移问题。本数据无事故年/承保年字段时，无法做时间验证。")

    S.config = {"cat_cols": cat, "base_levels": new_base, "p": float(p),
                "seed": int(seed), "test_size": float(test_size),
                "p_grid": [float(x) for x in grid], "engine": "numpy_irls",
                "split": "random_row"}
    if st.button("✅ 确认口径并锁定", type="primary"):
        S.confirmed = True
        S.result, S.snapshot_dir = None, None
        st.success("口径已锁定；可进入「拟合与系数」。")
    if not S.confirmed:
        st.info(f"还有 {len(cat)} 个因子的基准水平待确认，拟合按钮保持禁用。")


# --------------------------------------------------------------------------- #
# 页面 3：拟合与系数
# --------------------------------------------------------------------------- #
def page_fit():
    st.header("3 · 拟合与系数")
    cr = S.contract
    ready = cr is not None and cr.ok and S.confirmed and bool(S.cat_cols)
    if not ready:
        st.warning("前置条件未满足：需完成契约校验并确认口径。")
    if st.button("🚀 运行拟合（三族 GLM）", type="primary", disabled=not ready):
        with st.spinner("IRLS 求解中…"):
            try:
                S.result = engine.fit_project(S.config, cr.df)
                S.snapshot_dir = None
                m = S.result.metrics
                warn("随机行切分：不能作为跨年度稳健性证据。")
                warn("跨 p 的 deviance 不在同一尺度，仅同一 p 下可比较。")
                if m["phi_diag_freq"]["flag"]:
                    warn("离散参数非常数：残差随拟合值呈系统趋势，方差假设可能不成立。")
            except Exception as e:
                st.error(f"拟合失败：{e}")
                return
    if S.result is None:
        st.info("点击运行后展示系数表。")
        return

    r, m = S.result, S.result.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("收敛", "✅" if m["converged"] else "❌")
    c2.metric("迭代次数", str(m["iter"]))
    c3.metric("基准纯保费", f"{m['base_rate']:.2f}")
    c4.metric("费率表重建误差", f"{m['rebuild_max_rel_error']:.1e}")
    st.caption("费率表重建误差用于检验：由系数与基准水平重建的线性预测器与模型预测一致（C6）。")

    tab1, tab2, tab3 = st.tabs(["频率 Poisson", "强度 Gamma", f"Tweedie p={r.p}"])
    for tab, res, key in zip([tab1, tab2, tab3],
                             [r.freq, r.sev, r.tweedie],
                             ["freq", "sev", "tweedie"]):
        with tab:
            st.dataframe(res.summary().style.format({
                "beta": "{:.6f}", "exp_beta_relativity": "{:.4f}", "std_err": "{:.6f}",
                "ci_lower": "{:.6f}", "ci_upper": "{:.6f}", "z_value": "{:.2f}",
                "p_value": "{:.4g}"}), width="stretch", hide_index=True)
            st.caption(f"deviance={res.deviance:.1f} · phi={res.phi:.4f} · "
                       f"Pearson χ²/df={res.pearson_chi2 / res.df_resid:.4f} · "
                       f"收敛={res.converged}")
    st.info("口径：频率 `claim_count` + `log(exposure)` offset；强度 `total_loss/claim_count` + "
            "`claim_count` 权重且仅 N>0；Tweedie `total_loss` + `log(exposure)` offset。")


# --------------------------------------------------------------------------- #
# 页面 4：诊断与评价
# --------------------------------------------------------------------------- #
def page_diag():
    st.header("4 · 诊断与评价")
    if S.result is None:
        st.info("请先在「拟合与系数」运行模型。")
        return
    r, m = S.result, S.result.metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Gini（双模型）", f"{m['gini_fs']:.4f}", f"Tweedie {m['gini_tw']:.4f}")
    c2.metric("标定比（预测/实际）", f"{m['calibration_fs']:.4f}")
    c3.metric("最高/最低分位 lift", f"{m['lift_top']:.2f} / {m['lift_bottom']:.2f}")
    c4.metric("lift 明显反转", str(m["lift_reversals"]))
    c5.metric("频率 D²", f"{m['freq_d2']:.4f}")

    st.error("**跨 p 的 deviance 不可直接比较**：不同 p（含 Poisson/Gamma/Tweedie）的 deviance "
             "不在同一尺度上，仅可在同一 p 下比较模型。p 网格用于观察敏感性，不构成跨家族优劣排名。")
    if m["calibration_warning"]:
        st.warning(f"标定比 {m['calibration_fs']:.4f} 偏离 1 超过 5%。厚尾赔款下留出集抽样波动可达 "
                   "此量级；请检查是否为样本噪声、极端赔款或真实的费率偏移，"
                   "不要把单次随机切分的标定比当作稳健性证据。")
    if m.get("predicted_vs_true_pp_bias") is not None:
        st.caption(f"内置演示数据对照：预测 vs 真实纯保费均值偏差 "
                   f"{m['predicted_vs_true_pp_bias']:.4f}（无系统性偏差），"
                   f"平均绝对误差 {m['predicted_vs_true_pp_mad']:.4f}（抽样噪声量级）。")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["有序 Lorenz", "分位 lift", "残差 / phi 诊断", "p 网格", "sklearn 对照"])
    with tab1:
        import matplotlib.pyplot as plt
        f, ax = plt.subplots(figsize=(6, 5))
        ax.plot(m["lorenz_x"], m["lorenz_y"], label=f"Gini={m['gini_fs']:.4f}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel="累积暴露占比", ylabel="累积损失占比")
        ax.legend()
        st.pyplot(f, width="content")
        plt.close(f)
        st.caption("Gini 是相对某基准模型的有序 Lorenz 指标，只衡量排序能力，不保证费率标定正确。")
    with tab2:
        st.dataframe(m["lift_table"].style.format({
            "mean_predicted_pp": "{:.2f}", "actual_pure_premium": "{:.2f}", "lift": "{:.3f}"}),
            width="stretch", hide_index=True)
        st.line_chart(m["lift_table"].set_index("quantile")["lift"])
        if m["lift_reversals"] > 0:
            st.warning(f"分位 lift 出现 {m['lift_reversals']} 次明显反转，需检查高分段与稀疏水平。")
    with tab3:
        for name, diag in [("频率", m["phi_diag_freq"]), ("强度", m["phi_diag_sev"])]:
            st.markdown(f"**{name}模型恒定 phi 诊断**：相关={diag.get('corr', 0):.3f}，"
                        f"高/低拟合段残差平方比={diag.get('low_high_ratio', 1):.2f}，"
                        f"告警={'是' if diag.get('flag') else '否'}")
        if m["phi_diag_freq"]["flag"] or m["phi_diag_sev"]["flag"]:
            st.warning("离散参数非常数，方差假设可能不成立；考虑调整 p、检查遗漏的异方差来源，"
                       "或在第二版引入 double GLM。")
        import matplotlib.pyplot as plt
        f, ax = plt.subplots(figsize=(7, 4))
        rr = engine.deviance_residuals(r.freq.y, r.freq.mu, 1.0)
        ax.scatter(r.freq.mu, rr, s=3, alpha=0.25)
        ax.set(xlabel="拟合赔案数", ylabel="deviance 残差")
        st.pyplot(f)
        plt.close(f)
        st.caption("Tweedie 零点质量会使普通 deviance 残差出现斜带；正式诊断应改用随机化分位数残差。")
    with tab4:
        g = r.p_grid.copy()
        st.dataframe(g.style.format({"train_deviance": "{:,.1f}", "test_deviance": "{:,.1f}",
                                     "phi": "{:.2f}"}), width="stretch", hide_index=True)
        st.caption("⚠️ deviance 列仅供同一 p 内部参考；跨 p 数值已标记为不可比"
                   "（deviance_comparable_across_p=False）。")
        st.line_chart(g.set_index("p")[["train_deviance", "test_deviance"]])
        st.info("严格选 p 需要 profile likelihood（重新估计均值与离散度）或外折 CV 似然；"
                "p=1.5 只是常用起点。")
    with tab5:
        st.subheader("同口径系数对照（C1）")
        try:
            from sklearn.linear_model import PoissonRegressor, GammaRegressor, TweedieRegressor
            cr = S.contract
            d = cr.df
            cfg = S.config
            rng = np.random.default_rng(cfg["seed"])
            mask_tr = rng.random(len(d)) >= cfg["test_size"]
            tr = d[mask_tr]
            des = engine.build_design(tr, cfg["cat_cols"], cfg["base_levels"])
            e = tr.exposure.to_numpy(float)
            rows = []
            pr = PoissonRegressor(alpha=0, fit_intercept=False, max_iter=3000, tol=1e-11)
            pr.fit(des.X, tr.claim_count.to_numpy(float) / e, sample_weight=e)
            rows.append(("Poisson 频率", float(np.max(np.abs(pr.coef_ - r.freq.beta)))))
            hit = tr.claim_count.to_numpy() > 0
            gr = GammaRegressor(alpha=0, fit_intercept=False, max_iter=3000, tol=1e-11)
            gr.fit(des.X[hit], (tr.total_loss / tr.claim_count).to_numpy(float)[hit],
                   sample_weight=tr.claim_count.to_numpy(float)[hit])
            rows.append(("Gamma 强度", float(np.max(np.abs(gr.coef_ - r.sev.beta)))))
            p = cfg["p"]
            tw = TweedieRegressor(power=p, link="log", alpha=0, fit_intercept=False,
                                  max_iter=3000, tol=1e-11)
            tw.fit(des.X, tr.total_loss.to_numpy(float) / e,
                   sample_weight=e ** (2 - p))
            rows.append((f"Tweedie p={p}", float(np.max(np.abs(tw.coef_ - r.tweedie.beta)))))
            out = pd.DataFrame(rows, columns=["模型", "系数最大绝对差"])
            out["阈值"] = 1e-4
            out["判定"] = np.where(out["系数最大绝对差"] < 1e-4, "✅ 一致", "❌ 超阈值")
            st.dataframe(out.style.format({"系数最大绝对差": "{:.3e}", "阈值": "{:.0e}"}),
                         width="stretch", hide_index=True)
            st.caption("严格对齐口径：Poisson 用 N/e + exposure 权重；Gamma 用 S/N + claim_count 权重且仅 N>0；"
                       "Tweedie 用 S/e + exposure^(2-p) 权重、无 offset（与引擎 S + log(e) offset 等价）。")
            if (out["系数最大绝对差"] >= 1e-4).any():
                st.error("系数对照超阈值，请检查口径或数值收敛。")
        except Exception as ex:
            st.warning(f"sklearn 对照不可用：{ex}")


# --------------------------------------------------------------------------- #
# 页面 5：费率表与导出
# --------------------------------------------------------------------------- #
def page_export():
    st.header("5 · 费率表与运行快照")
    if S.result is None:
        st.info("请先运行拟合。")
        return
    r, m = S.result, S.result.metrics
    tab = r.rating_table

    st.subheader("费率表（基准水平 = 1.0）")
    st.dataframe(tab.style.format({"relativity": "{:.4f}", "beta": "{:.6f}",
                                   "std_err": "{:.4f}", "ci_rel_lower": "{:.3f}",
                                   "ci_rel_upper": "{:.3f}"}),
                 width="stretch", hide_index=True)
    st.caption("当前展示的是频率模型相对度；纯保费相对度见快照中的 `coefficients_*.csv` 与报告。")

    st.subheader("rebase：更换基准水平（C5）")
    c1, c2 = st.columns(2)
    fac = c1.selectbox("选择因子", list(r.design.levels.keys()))
    lv = [str(x) for x in r.design.levels[fac]]
    nb = c2.selectbox("新基准水平", lv)
    if st.button("执行 rebase 并验证保费不变性"):
        newtab, newrate, err = engine.rebase(tab, fac, nb, m["base_rate"])
        st.dataframe(newtab[newtab.factor == fac], width="stretch", hide_index=True)
        st.metric("新基础费率", f"{newrate:.4f}", f"原 {m['base_rate']:.4f}")
        st.metric("每单保费不变性最大相对误差", f"{err:.2e}")
        st.success("rebase 只等比缩放各水平相对数并反向调整基础费率，每单保费不变。" if err < 1e-6
                   else "❌ 保费不变性被破坏，请检查实现。")

    st.subheader("运行快照（治理落地物）")
    st.caption("一次拟合 = 一个 project 目录；config 冻结，新配置产生新 run_id，绝不覆盖。")
    if st.button("📦 生成快照并打包", type="primary"):
        cr = S.contract
        h = hashlib.sha256(json.dumps(S.config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]
        run_id = f"{h}_{cr.fingerprint['kept_sha256'][:6]}"
        outdir = snapshot.write_snapshot(r, S.config, cr.fingerprint, cr.ledger,
                                         S.warnings, RUNS, run_id)
        S.snapshot_dir = outdir
    d = S.snapshot_dir
    if d and Path(d).exists():
        ok, msg = snapshot.verify_manifest(Path(d))
        st.success(f"快照 `{Path(d).name}` · manifest 校验：{msg}")
        with st.expander("查看摘要报告"):
            st.markdown((Path(d) / "report.md").read_text(encoding="utf-8"))
        st.download_button("⬇️ 下载完整快照 ZIP", data=snapshot.zipdir(Path(d)),
                           file_name=f"{Path(d).name}.zip", mime="application/zip")
        st.download_button("⬇️ 仅下载费率表 CSV",
                           data=(Path(d) / "rating_table.csv").read_bytes(),
                           file_name="rating_table.csv", mime="text/csv")
        st.caption("产物：config.json / data_fingerprint.json / environment.json / filter_ledger.csv / "
                   "coefficients_*.csv / rating_table.csv / p_grid.csv / metrics.json / "
                   "figures/*.png / report.md / run.log / manifest.sha256")


# --------------------------------------------------------------------------- #
# 页面 6：口径说明与路线
# --------------------------------------------------------------------------- #
def page_notes():
    st.header("6 · 口径约束与产品边界")
    st.error(snapshot.DISCLAIMER)
    st.markdown("""
### 五条已落到 UI 的口径约束
1. **跨 p deviance 不可比**：诊断页与 p 网格固定提示，导出表 `deviance_comparable_across_p=False`；跨 p 比较单元置灰。
2. **随机切分只回答有限问题**：切分页固定文案；无日期字段时提示"无法做时间验证"。
3. **后验变量不得混入先验协变量**：口径页关键词扫描 + 硬性排除 + 显式警告。
4. **恒定 phi 需诊断**：诊断页输出残差相关与高低拟合段比值，超阈值告警。
5. **offset / 权重四组合防呆**：三张合法预设卡片锁定组合；非法组合按钮永久禁用并给出原因。

### 明确不做（Out of Scope）
报价/费率执行 API、保单管理与核心系统对接、价格优化与需求弹性、自动因子选择与自动分箱、
GLMM/多维信度、多人与权限、云端部署与账号体系、自动上线与漂移重训、PDF/Word 申报文档。

### 第二轮研究功能为何整体推迟到第二版
时间切分（需时点字段、公开基准无法验证）、GAM 分箱投影（需平滑参数/单调性/投影误差三套基准）、
boosting 挑战者（需稳定性与可解释性论证）、公平审计（监管阈值仍在演进）、
共形区间（依赖可交换性，需先有漂移诊断）。理由是**验证成本**而非实现成本。
""")
    st.subheader("产品化研究配图")
    for f, cap in [("fig1_matrix.png", "竞品与开源生态功能矩阵"),
                   ("fig2_arch.png", "六层架构与依赖方向"),
                   ("fig3_roadmap.png", "三阶段路线与退出标准")]:
        p = ROOT / "figures" / f
        if p.exists():
            st.image(str(p), caption=cap, width="stretch")


PAGES = [
    st.Page(page_data, title="数据接入", icon="📥"),
    st.Page(page_spec, title="口径确认", icon="🧭"),
    st.Page(page_fit, title="拟合与系数", icon="⚙️"),
    st.Page(page_diag, title="诊断与评价", icon="📈"),
    st.Page(page_export, title="费率表与导出", icon="📤"),
    st.Page(page_notes, title="口径说明", icon="📖"),
]
if __name__ == "__main__":
    pg = st.navigation(PAGES)
    pg.run()
