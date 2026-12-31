"""
selftest.py —— MVP 自动化验收（无需启动 Web UI）

覆盖产品化研究报告第七章的 T/C/R 三类验收项：
    python3 selftest.py [--outdir selftest_out]

C 类为阻断级：任一失败即返回非零退出码。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import contract
import engine
import sample_data
import snapshot

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="selftest_out")
    args = ap.parse_args()
    out = ROOT / args.outdir
    out.mkdir(exist_ok=True)
    rows, lines = [], []

    def check(code, cat, name, ok, detail=""):
        rows.append({"编号": code, "类别": cat, "验收项": name,
                     "结果": "PASS" if ok else "FAIL", "说明": detail})
        lines.append(f"{'PASS' if ok else 'FAIL'} {code:4s} {name}  {detail}")

    # ---------- 数据契约 ----------
    df = sample_data.simulate(12000, seed=777, with_posterior_hint=True)
    roles = {"exposure": "exposure", "claim_count": "claim_count",
             "total_loss": "total_loss", "policy_id": "policy_id"}
    cr = contract.validate(df, roles)
    check("T4", "能跑通", "契约校验通过且无异常栈", cr.ok)
    check("C12", "口径正确", "过滤台账守恒", cr.fingerprint["rows_conserved"] and
          cr.fingerprint["exposure_conserved"], f"n={cr.fingerprint['n_kept']}")
    check("C13", "口径正确", "无日期字段时提示无法时间验证",
          any("无法做时间验证" in w for w in cr.warnings), "")
    check("C14", "口径正确", "后验字段给出警告",
          any("疑似后验" in w for w in cr.warnings),
          f"命中={cr.fingerprint['posterior_hint_columns']}")

    bad = cr.df.copy()
    bad.loc[0, "exposure"] = -1.0
    cr_bad = contract.validate(bad, roles)
    check("T4", "能跑通", "负 exposure 被滤除且给出具体信号",
          cr_bad.ok and any("exposure<=0" in str(x) for x in cr_bad.ledger.rule.tolist()))
    missing = contract.validate(cr.df.drop(columns=["total_loss"]), roles)
    check("T4", "能跑通", "缺列硬失败且不抛栈", not missing.ok and len(missing.errors) > 0)

    # ---------- 口径预设 ----------
    ok_f, _ = engine.validate_spec(engine.SPEC_PRESETS["frequency"])
    ok_s, _ = engine.validate_spec(engine.SPEC_PRESETS["severity"])
    ok_t, _ = engine.validate_spec(engine.SPEC_PRESETS["pure_premium"])
    ok_i, why_i = engine.validate_spec(engine.SPEC_PRESETS["illegal_double_exposure"])
    check("C4", "口径正确", "三合法预设通过、非法组合被禁用",
          ok_f and ok_s and ok_t and not ok_i, why_i[:60])

    cat = ["region", "vehicle", "age_band"]
    base = {c: sample_data.LEVELS[c][0] for c in cat}
    config = {"cat_cols": cat, "base_levels": base, "p": 1.5, "seed": 42,
              "test_size": 0.30, "p_grid": [1.1, 1.3, 1.5, 1.7, 1.9],
              "engine": "numpy_irls", "split": "random_row"}
    des = engine.build_design(cr.df, cat, base)
    check("C5", "口径正确", "基准水平由调用方显式给定",
          all(des.base_levels[c] == base[c] for c in cat))

    # ---------- 拟合 ----------
    r = engine.fit_project(config, cr.df)
    check("T2", "能跑通", "三族 GLM 均收敛", r.metrics["converged"],
          f"iter={r.metrics['iter']}")
    cal = r.metrics["calibration_fs"]
    bias = r.metrics["predicted_vs_true_pp_bias"]
    check("C7", "口径正确", "标定比偏离有告警且模型无系统偏差",
          (abs(cal - 1) <= 0.05 or r.metrics["calibration_warning"]) and
          (bias is None or abs(bias) < 0.05),
          f"标定={cal:.4f} 告警={r.metrics['calibration_warning']} "
          f"预测/真实纯保费均值偏差={bias:.4f}" if bias is not None else "")
    check("C8", "口径正确", "lift 单调性（允许统计波动）",
          r.metrics["lift_top"] > r.metrics["lift_bottom"],
          f"top={r.metrics['lift_top']:.3f} bottom={r.metrics['lift_bottom']:.3f} "
          f"reversals={r.metrics['lift_reversals']}")
    check("C6", "口径正确", "费率表重建预测一致",
          r.metrics["rebuild_max_rel_error"] < 1e-8,
          f"{r.metrics['rebuild_max_rel_error']:.2e}")
    check("C10", "口径正确", "跨 p deviance 标记为不可比",
          bool((~r.p_grid["deviance_comparable_across_p"]).all()))

    # C2 offset 语义：μ = e·exp(η)
    f_res, _, _, off = engine.fit_spec(cr.df, des, engine.SPEC_PRESETS["frequency"])
    mu = np.exp(np.clip(des.X @ f_res.beta + off, -30, 30))
    expect = cr.df.exposure.to_numpy(float) * np.exp(np.clip(des.X @ f_res.beta, -30, 30))
    check("C2", "口径正确", "Poisson offset 语义 μ=e·exp(η)",
          float(np.max(np.abs(mu - expect) / np.maximum(expect, 1e-12))) < 1e-9)
    # 去掉 offset 应显著改变截距（方向符合理论）
    glm_no = engine.TweedieGLM(p=1.0).fit(des.X, cr.df.claim_count.to_numpy(float),
                                          names=des.names)
    check("C2", "口径正确", "去掉 offset 后系数变化符合理论",
          abs(glm_no.beta[0] - f_res.beta[0]) > 0.5,
          f"Δ截距={glm_no.beta[0] - f_res.beta[0]:.3f}")

    # C3 Gamma 权重与样本范围
    s_res, mask, w, _ = engine.fit_spec(cr.df, des, engine.SPEC_PRESETS["severity"])
    check("C3", "口径正确", "Gamma 仅 N>0 且以 claim_count 加权",
          bool((mask == (cr.df.claim_count.to_numpy() > 0)).all()) and
          np.allclose(w, cr.df.claim_count.to_numpy(float)[mask]))

    # C5 rebase 不变量
    newtab, newrate, err = engine.rebase(r.rating_table, "region", "C", r.metrics["base_rate"])
    check("C5", "口径正确", "rebase 后每单保费不变", err < 1e-6, f"{err:.2e}")

    # C9 p 网格可复现
    r2 = engine.fit_project(config, cr.df)
    check("C9", "口径正确", "p 网格与系数可复现",
          np.allclose(r.p_grid.test_deviance.to_numpy(), r2.p_grid.test_deviance.to_numpy(),
                      rtol=1e-10))
    check("R1", "可复现", "同 config+同数据两次运行系数一致",
          float(np.max(np.abs(r.freq.beta - r2.freq.beta))) < 1e-6)

    # C1 sklearn 对照
    try:
        from sklearn.linear_model import PoissonRegressor, GammaRegressor, TweedieRegressor
        rng = np.random.default_rng(config["seed"])
        tr = cr.df[rng.random(len(cr.df)) >= config["test_size"]]
        dtr = engine.build_design(tr, cat, base)
        e = tr.exposure.to_numpy(float)
        pr = PoissonRegressor(alpha=0, fit_intercept=False, max_iter=3000, tol=1e-11)
        pr.fit(dtr.X, tr.claim_count.to_numpy(float) / e, sample_weight=e)
        d1 = float(np.max(np.abs(pr.coef_ - r.freq.beta)))
        hit = tr.claim_count.to_numpy() > 0
        gr = GammaRegressor(alpha=0, fit_intercept=False, max_iter=3000, tol=1e-11)
        gr.fit(dtr.X[hit], (tr.total_loss / tr.claim_count).to_numpy(float)[hit],
               sample_weight=tr.claim_count.to_numpy(float)[hit])
        d2 = float(np.max(np.abs(gr.coef_ - r.sev.beta)))
        tw = TweedieRegressor(power=config["p"], link="log", alpha=0,
                              fit_intercept=False, max_iter=3000, tol=1e-11)
        tw.fit(dtr.X, tr.total_loss.to_numpy(float) / e, sample_weight=e ** (2 - config["p"]))
        d3 = float(np.max(np.abs(tw.coef_ - r.tweedie.beta)))
        check("C1", "口径正确", "与 sklearn 同口径系数对照",
              max(d1, d2, d3) < 1e-4, f"Poisson={d1:.2e} Gamma={d2:.2e} Tweedie={d3:.2e}")
    except Exception as ex:
        check("C1", "口径正确", "与 sklearn 同口径系数对照", False, f"跳过：{ex}")

    # C11 构造异方差数据触发 phi 告警
    het = sample_data.simulate(20000, seed=99)
    rng = np.random.default_rng(7)
    x = het.true_sev.to_numpy() / het.true_sev.mean()
    k = np.where(x > 1.15, 0.15, np.where(x < 0.98, 8.0, 1.0))
    het["total_loss"] = het.total_loss.to_numpy() * rng.gamma(k, 1 / k)
    r_het = engine.fit_project(dict(config), contract.validate(het, roles).df)
    check("C11", "口径正确", "构造异方差数据触发 phi 诊断、正常数据不误报",
          r_het.metrics["phi_diag_sev"]["flag"] and
          not r.metrics["phi_diag_freq"]["flag"] and not r.metrics["phi_diag_sev"]["flag"],
          f"het_rho={r_het.metrics['phi_diag_sev']['trend_rho']:.2f} "
          f"ratio={r_het.metrics['phi_diag_sev']['low_high_ratio']:.2f}")

    # ---------- 快照 ----------
    run_id = "selftest_run"
    snap = snapshot.write_snapshot(r, config, cr.fingerprint, cr.ledger,
                                   cr.warnings, out, run_id)
    needed = ["config.json", "data_fingerprint.json", "environment.json", "filter_ledger.csv",
              "coefficients_frequency.csv", "coefficients_severity.csv",
              "coefficients_tweedie.csv", "rating_table.csv", "p_grid.csv", "metrics.json",
              "figures/diagnostics.png", "figures/relativities.png", "report.md",
              "run.log", "manifest.sha256"]
    check("T3", "能跑通", "导出产物齐全", all((snap / f).exists() for f in needed))
    ok_m, msg = snapshot.verify_manifest(snap)
    check("R2", "可复现", "快照哈希清单校验", ok_m, msg)
    report = (snap / "report.md").read_text(encoding="utf-8")
    check("R3", "可复现", "报告头部嵌入 config 短哈希", "配置短哈希" in report)
    check("T5", "能跑通", "快照一次重跑成功",
          snapshot.write_snapshot(r2, config, cr.fingerprint, cr.ledger, cr.warnings,
                                  out, "selftest_rerun").exists())
    z = snapshot.zipdir(snap)
    check("T3", "能跑通", "ZIP 可生成", len(z) > 1000, f"{len(z)} bytes")

    # ---------- 汇总 ----------
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out / "selftest_results.csv", index=False, float_format="%.4g")
    (out / "selftest_report.txt").write_text("\n".join(lines) + "\n\n" +
                                             out_df.to_string(index=False) + "\n", encoding="utf-8")
    print("\n".join(lines))
    n_fail = int((out_df["结果"] == "FAIL").sum())
    c_fail = int(((out_df["类别"] == "口径正确") & (out_df["结果"] == "FAIL")).sum())
    print(f"\n合计 {len(out_df) - n_fail}/{len(out_df)} 通过；C 类阻断项失败 {c_fail} 条")
    return 1 if (n_fail > 0 or c_fail > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
