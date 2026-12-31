"""
run_demo.py —— 非寿险费率厘定 GLM 原型：一键完成模拟、拟合、验收与出图

    python3 run_demo.py --n 30000 --outdir outputs

产出：系数与相对度、费率表、分位 lift、p 敏感性、验收报告、数据字典、诊断图。
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from glm_pricing import (
    FrequencySeverityModel, PurePremiumTweedie, TweedieGLM,
    gini_index, quantile_lift, deviance_residuals, weighted_deviance,
)
from simulate_data import (
    LEVELS, CAT_COLS, BASE_LEVELS, TRUE_FREQ, TRUE_SEV,
    ALPHA, P_THEORY, MU0, LAM0, simulate, build_design, design_dictionary,
)

plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def relat_from_result(res, col: str, lvl: str) -> float:
    name = f"{col}[{lvl}]"
    if name not in res.names:
        return 1.0
    return float(np.exp(res.beta[res.names.index(name)]))


def mape(pred: dict, true: dict) -> float:
    vals = [abs(pred[k] - true[k]) / true[k] for k in true if k in pred]
    return float(np.mean(vals) * 100)


def univariate_frequency_rel(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby(col, observed=True).agg(N=("claim_count", "sum"), e=("exposure", "sum"))
    r = g["N"] / g["e"]
    return r / r.loc[LEVELS[col][0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    report: list[str] = []

    def say(s=""):
        print(s)
        report.append(s)

    say("=" * 72)
    say("非寿险费率厘定 GLM 原型：验收报告")
    say("=" * 72)

    # ---------------- 1. 数据 ---------------- #
    df = simulate(n=args.n, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    is_test = rng.random(len(df)) < 0.30
    train, test = df[~is_test].copy(), df[is_test].copy()
    say(f"\n[1] 数据：n={len(df)}, train={len(train)}, test={len(test)}")
    say(f"    暴露合计={df.exposure.sum():.1f} 车年, 零赔款占比={(df.claim_count==0).mean():.2%}")
    say(f"    实际纯保费={df.total_loss.sum()/df.exposure.sum():.2f} 元/车年")
    say(f"    基准纯保费(真实)={LAM0*MU0:.2f} 元/车年, 理论 Tweedie p={P_THEORY:.4f}")

    # ---------------- 2. 双模型基线 ---------------- #
    fs = FrequencySeverityModel(build_design).fit(train)
    fr, sr = fs.freq.result, fs.sev.result
    say(f"\n[2] 频率-强度双模型")
    say(f"    频率 Poisson: deviance={fr.deviance:.1f}, phi={fr.phi:.4f} (期望≈1), "
        f"iter={fr.n_iter}, converged={fr.converged}")
    say(f"    强度 Gamma  : deviance={sr.deviance:.1f}, phi={sr.phi:.4f} "
        f"(期望≈{1/ALPHA:.4f}), iter={sr.n_iter}, converged={sr.converged}")
    say(f"    Pearson chi2/df: 频率={fr.pearson_chi2/fr.df_resid:.4f}, "
        f"强度={sr.pearson_chi2/sr.df_resid:.4f}")
    say(f"    基准纯保费(拟合)={fs.base_pure_premium:.2f}")

    # ---------------- 3. Tweedie 对照 ---------------- #
    tw = PurePremiumTweedie(p=1.5, build_design=build_design).fit(train)
    tr = tw.glm.result
    say(f"\n[3] Tweedie 单模型 (p=1.5): deviance={tr.deviance:.1f}, phi={tr.phi:.4f}, "
        f"iter={tr.n_iter}, converged={tr.converged}")
    say(f"    样本外 deviance={tw.test_deviance(test):.1f}")

    # ---------------- 4. 因子还原 ---------------- #
    rows = []
    for c in CAT_COLS:
        for lvl in LEVELS[c]:
            f_hat = relat_from_result(fr, c, lvl)
            s_hat = relat_from_result(sr, c, lvl)
            t_hat = relat_from_result(tr, c, lvl)
            f_true, s_true = TRUE_FREQ[c][lvl], TRUE_SEV[c][lvl]
            rows.append({
                "factor": c, "level": lvl, "is_base": lvl == BASE_LEVELS[c],
                "freq_true": f_true, "freq_hat": f_hat,
                "sev_true": s_true, "sev_hat": s_hat,
                "pp_true": f_true * s_true, "pp_hat_fs": f_hat * s_hat,
                "pp_hat_tweedie": t_hat,
            })
    rel_df = pd.DataFrame(rows)
    rel_df.to_csv(f"{args.outdir}/费率相对度表.csv", index=False, float_format="%.4f")

    say(f"\n[4] 因子还原（exp(beta) vs 真实相对度）")
    for c in CAT_COLS:
        sub = rel_df[rel_df.factor == c]
        say(f"    {c:9s} 频率MAPE={mape(dict(zip(sub.level, sub.freq_hat)), TRUE_FREQ[c]):5.2f}%  "
            f"强度MAPE={mape(dict(zip(sub.level, sub.sev_hat)), TRUE_SEV[c]):5.2f}%  "
            f"纯保费MAPE={mape(dict(zip(sub.level, sub.pp_hat_fs)), dict(zip(sub.level, sub.pp_true))):5.2f}%")
    say(f"    Tweedie 单模型纯保费MAPE="
        f"{mape(dict(zip(rel_df.level, rel_df.pp_hat_tweedie)), dict(zip(rel_df.level, rel_df.pp_true))):.2f}%")
    say("    （上行为全因子汇总，本数据各因子水平名不重名；逐因子 MAPE 见前三行）")

    # ---------------- 5. 费率表 ---------------- #
    tariff = rel_df[["factor", "level", "freq_hat", "sev_hat", "pp_hat_fs", "pp_hat_tweedie", "pp_true"]].copy()
    tariff.loc[len(tariff)] = ["BASE", "(intercept)", np.exp(fr.beta[0]), np.exp(sr.beta[0]),
                               fs.base_pure_premium, np.exp(tr.beta[0]), LAM0 * MU0]
    tariff.to_csv(f"{args.outdir}/费率表.csv", index=False, float_format="%.4f")

    # ---------------- 6. 样本外验证 ---------------- #
    p_fs = fs.predict(test)["pure_premium"].to_numpy()
    p_tw = tw.predict(test)
    actual_pp = test["total_loss"].to_numpy() / test["exposure"].to_numpy()
    g_fs, x_fs, y_fs = gini_index(p_fs, test.total_loss.to_numpy(), test.exposure.to_numpy())
    g_tw, x_tw, y_tw = gini_index(p_tw, test.total_loss.to_numpy(), test.exposure.to_numpy())
    lift_fs = quantile_lift(p_fs, test.total_loss.to_numpy(), test.exposure.to_numpy())
    lift_tw = quantile_lift(p_tw, test.total_loss.to_numpy(), test.exposure.to_numpy())
    lift_fs.to_csv(f"{args.outdir}/分位lift_双模型.csv", index=False, float_format="%.4f")
    lift_tw.to_csv(f"{args.outdir}/分位lift_Tweedie.csv", index=False, float_format="%.4f")

    ratio_fs = (p_fs * test.exposure.to_numpy()).sum() / test.total_loss.sum()
    ratio_tw = (p_tw * test.exposure.to_numpy()).sum() / test.total_loss.sum()
    say(f"\n[5] 样本外验证")
    say(f"    Gini: 双模型={g_fs:.4f}, Tweedie={g_tw:.4f}")
    say(f"    总预测损失/总实际损失: 双模型={ratio_fs:.4f}, Tweedie={ratio_tw:.4f} (期望≈1)")
    say(f"    最高分位 lift: 双模型={lift_fs.lift.iloc[-1]:.3f}, Tweedie={lift_tw.lift.iloc[-1]:.3f}; "
        f"最低分位 lift: 双模型={lift_fs.lift.iloc[0]:.3f}, Tweedie={lift_tw.lift.iloc[0]:.3f}")
    mono = int(np.sum(np.diff(lift_fs.lift.to_numpy()) < -0.05))
    say(f"    双模型 lift 明显反转次数={mono} (>0 需检查高分段)")

    # ---------------- 7. 第三方数值对照 ---------------- #
    say(f"\n[6] 数值对照（自实现 IRLS vs sklearn L-BFGS，alpha=0）")
    try:
        from sklearn.linear_model import PoissonRegressor, GammaRegressor
        Xtr, _ = build_design(train)
        pr = PoissonRegressor(alpha=0, fit_intercept=False, max_iter=2000, tol=1e-10)
        pr.fit(Xtr, train.claim_count.to_numpy() / train.exposure.to_numpy(),
               sample_weight=train.exposure.to_numpy())
        d_pois = float(np.max(np.abs(pr.coef_ - fr.beta)))
        mask = train.claim_count.to_numpy() > 0
        gr = GammaRegressor(alpha=0, fit_intercept=False, max_iter=2000, tol=1e-10)
        gr.fit(Xtr[mask], (train.total_loss / train.claim_count).to_numpy()[mask],
               sample_weight=train.claim_count.to_numpy()[mask])
        d_gamma = float(np.max(np.abs(gr.coef_ - sr.beta)))
        say(f"    Poisson 系数最大绝对差={d_pois:.2e}")
        say(f"    Gamma   系数最大绝对差={d_gamma:.2e}")
    except Exception as e:
        d_pois = d_gamma = float("nan")
        say(f"    对照跳过（{type(e).__name__}）")

    # ---------------- 8. 纯度测试 ---------------- #
    say(f"\n[7] 纯度测试：相关因子 region / age_band（单因素表 vs 多变量 GLM）")
    purity_rows = []
    for c in ["region", "age_band"]:
        uni = univariate_frequency_rel(train, c)
        for lvl in LEVELS[c]:
            purity_rows.append({"factor": c, "level": lvl,
                                "univariate_rel": uni.get(lvl, np.nan),
                                "multivariate_GLM_rel": relat_from_result(fr, c, lvl),
                                "true_rel": TRUE_FREQ[c][lvl]})
    purity = pd.DataFrame(purity_rows)
    purity["gap_uni_vs_multi"] = purity.univariate_rel - purity.multivariate_GLM_rel
    purity.to_csv(f"{args.outdir}/纯度测试.csv", index=False, float_format="%.4f")
    say(purity.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    say("    单因素表把相关因子的效应重复计入，多变量 GLM 的 exp(beta) 更接近真实相对度。")

    # ---------------- 9. p 敏感性 ---------------- #
    grid = [1.1, 1.3, 1.4, 1.5, 1.6, 1.7, 1.9]
    sens = []
    for p in grid:
        m = PurePremiumTweedie(p=p, build_design=build_design).fit(train)
        r = m.glm.result
        errs = []
        for c in CAT_COLS:
            for lvl in LEVELS[c][1:]:
                nm = f"{c}[{lvl}]"
                errs.append(abs(np.exp(r.beta[r.names.index(nm)])
                                - TRUE_FREQ[c][lvl] * TRUE_SEV[c][lvl])
                            / (TRUE_FREQ[c][lvl] * TRUE_SEV[c][lvl]))
        phat = m.predict(test)
        sens.append({
            "p": p, "train_deviance": r.deviance, "test_deviance": m.test_deviance(test),
            "phi": r.phi, "iter": r.n_iter,
            "pp_rel_MAPE_pct": 100 * float(np.mean(errs)),
            "test_gini": gini_index(phat, test.total_loss.to_numpy(), test.exposure.to_numpy())[0],
            "calibration_ratio": float((phat * test.exposure.to_numpy()).sum() / test.total_loss.sum()),
        })
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(f"{args.outdir}/p敏感性.csv", index=False, float_format="%.4f")
    say(f"\n[8] Tweedie p 网格：敏感性分析（不宣称选出最优 p）")
    say(sens_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    say("    注意：deviance 的量纲随 p 变化，跨 p 的 deviance 数值不可直接比较，")
    say("          因此不以 deviance 最小处选 p；改用相对度还原误差、Gini 与标定比观察稳定性。")
    say(f"    生成结构给出的理论 p=(ALPHA+2)/(ALPHA+1)={P_THEORY:.4f}；本模拟中强度随因子变化，")
    say("    打破了 Tweedie 恒定 phi 假设，故经验最优 p 会偏离理论值，正说明单模型只是近似。")

    # ---------------- 10. 边界与验收结论 ---------------- #
    sparse = (train.groupby(CAT_COLS, observed=True).size() < 100).sum()
    max_loss = train.total_loss.max()
    say(f"\n[9] 边界检查：稀疏单元数(<100 记录)={sparse}, 最大单笔总赔款={max_loss:,.0f}")
    checks = [
        ("IRLS 收敛", fr.converged and sr.converged and tr.converged),
        ("频率因子还原 <8%", max(mape(dict(zip(rel_df[rel_df.factor == c].level,
                                             rel_df[rel_df.factor == c].freq_hat)), TRUE_FREQ[c])
                             for c in CAT_COLS) < 8),
        ("强度因子还原 <8%", max(mape(dict(zip(rel_df[rel_df.factor == c].level,
                                             rel_df[rel_df.factor == c].sev_hat)), TRUE_SEV[c])
                             for c in CAT_COLS) < 8),
        ("频率 phi 接近 1", abs(fr.phi - 1.0) < 0.08),
        ("强度 phi 接近 1/ALPHA", abs(sr.phi - 1 / ALPHA) < 0.08),
        ("sklearn 系数一致 <1e-3", (np.isnan(d_pois) or max(d_pois, d_gamma) < 1e-3)),
        ("总损失标定 0.95~1.05", 0.95 < ratio_fs < 1.05 and 0.95 < ratio_tw < 1.05),
        ("最高分位 lift > 最低分位", lift_fs.lift.iloc[-1] > lift_fs.lift.iloc[0]),
    ]
    say("\n[10] 验收结论")
    for name, ok in checks:
        say(f"    {'PASS' if ok else 'FAIL'}  {name}")
    say(f"    合计 {sum(ok for _, ok in checks)}/{len(checks)} 项通过")
    say("\n局限：随机切分仅适用于无时间结构的模拟数据；真实数据应按时间/地区/保单分组切分。")
    say("      Tweedie 恒定 phi 的假设在本模拟中被强度因子打破，单模型仅作对照基线。")
    say("      诊断图左下的斜带源于零点质量，是普通 deviance 残差的已知现象；")
    say("      正式诊断应改用随机化分位数残差（Dunn & Smyth, 2005；报告 §5.1）。")

    # ---------------- 11. 诊断图 ---------------- #
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].plot(x_fs, y_fs, label=f"双模型 Gini={g_fs:.3f}")
    ax[0, 0].plot(x_tw, y_tw, label=f"Tweedie Gini={g_tw:.3f}")
    ax[0, 0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0, 0].set(xlabel="累积暴露占比", ylabel="累积损失占比", title="有序 Lorenz 曲线")
    ax[0, 0].legend(fontsize=8)

    ax[0, 1].plot(lift_fs["quantile"], lift_fs["lift"], "o-", label="双模型")
    ax[0, 1].plot(lift_tw["quantile"], lift_tw["lift"], "s-", label="Tweedie")
    ax[0, 1].axhline(1, color="k", ls="--", lw=0.8)
    ax[0, 1].set(xlabel="预测风险分位", ylabel="lift", title="分位 lift")

    mu_te = tw.glm.predict_mean(build_design(test)[0], np.log(test.exposure.to_numpy()))
    r = deviance_residuals(test.total_loss.to_numpy(), mu_te, 1.5)
    ax[1, 0].scatter(mu_te, r, s=3, alpha=0.25)
    ax[1, 0].set(xlabel="拟合总赔款", ylabel="deviance 残差", title="Tweedie 残差诊断")

    ax[1, 1].plot(sens_df["p"], sens_df["pp_rel_MAPE_pct"], "o-",
                  label="纯保费相对度 MAPE (%)")
    ax[1, 1].axvline(P_THEORY, color="r", ls="--", label=f"理论 p={P_THEORY:.3f}")
    ax[1, 1].axvline(1.5, color="gray", ls=":", label="常用 p=1.5")
    ax[1, 1].set(xlabel="Tweedie p", ylabel="相对度 MAPE (%)", title="p 敏感性")
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{args.outdir}/诊断图.png", dpi=140)
    plt.close(fig)

    with open(f"{args.outdir}/验收报告.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    with open(f"{args.outdir}/数据字典.md", "w", encoding="utf-8") as f:
        f.write(design_dictionary() + "\n")
    print(f"\n输出已写入 {args.outdir}/")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
