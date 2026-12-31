"""
engine.py —— MVP 模型层 + 口径层 + 评价层（零 Streamlit 依赖）

不变契约（迁移 FastAPI 时不得破坏）：
    fit_project(config: dict, df: DataFrame) -> Result
    系数符号与 exp(beta) 相对度口径、unit deviance 定义、Lorenz/Gini、
    标定比分子分母、导出 CSV 列顺序。

在前两轮原型基础上通用化：treatment 编码与基准水平由调用方显式给定，
不再写死 region/vehicle/age_band。IRLS 实现与已通过 sklearn 对照的原版一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

_EPS = 1e-300


# ============================================================================ #
# 偏差与 IRLS
# ============================================================================ #
def unit_deviance(y: np.ndarray, mu: np.ndarray, p: float) -> np.ndarray:
    """Tweedie 单位偏差 d(y,mu)（含因子 2，不含权重 omega）。"""
    y = np.asarray(y, float)
    mu = np.clip(np.asarray(mu, float), 1e-12, None)

    if abs(p - 1.0) < 1e-8:
        out = -2.0 * (y - mu)
        pos = y > 0
        out[pos] += 2.0 * y[pos] * np.log(y[pos] / mu[pos])
        return out
    if abs(p - 2.0) < 1e-8:
        out = 2.0 * (y / mu - 1.0)
        pos = y > 0
        out[pos] -= 2.0 * np.log(y[pos] / mu[pos])
        out[~pos] = np.inf
        return out

    a, b = 2.0 - p, 1.0 - p
    out = np.empty_like(y)
    pos = y > 0
    out[~pos] = mu[~pos] ** a / a
    yp, mp = y[pos], mu[pos]
    out[pos] = yp ** a / (b * a) - yp * mp ** b / b + mp ** a / a
    return 2.0 * out


def weighted_deviance(y, mu, p, weights=None) -> float:
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, float)
    return float(np.dot(w, unit_deviance(y, mu, p)))


@dataclass
class GLMResult:
    beta: np.ndarray
    se: np.ndarray
    names: list[str]
    p: float
    phi: float
    deviance: float
    pearson_chi2: float
    df_resid: int
    n_iter: int
    converged: bool
    W_final: np.ndarray
    mu: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    offset: np.ndarray
    X: np.ndarray

    def summary(self, alpha: float = 0.05) -> pd.DataFrame:
        z = np.divide(self.beta, self.se, out=np.zeros_like(self.beta), where=self.se > 0)
        q = norm.ppf(1 - alpha / 2)
        return pd.DataFrame({
            "term": self.names,
            "beta": self.beta,
            "exp_beta_relativity": np.exp(self.beta),
            "std_err": self.se,
            "ci_lower": self.beta - q * self.se,
            "ci_upper": self.beta + q * self.se,
            "z_value": z,
            "p_value": 2.0 * norm.sf(np.abs(z)),
        })


class TweedieGLM:
    """log-link Tweedie GLM：Var(Y)=phi*mu^p/omega，IRLS + 半步回退。"""

    def __init__(self, p: float = 1.5, tol: float = 1e-9,
                 max_iter: int = 200, ridge: float = 1e-10):
        self.p, self.tol, self.max_iter, self.ridge = float(p), tol, max_iter, ridge
        self.result: GLMResult | None = None

    def fit(self, X, y, offset=None, weights=None, names=None) -> GLMResult:
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, k = X.shape
        off = np.zeros(n) if offset is None else np.asarray(offset, float)
        w = np.ones(n) if weights is None else np.asarray(weights, float)
        if np.any(w <= 0):
            raise ValueError("weights (omega) 必须为正")
        if self.p <= 1.0 + 1e-8 and np.any(y < 0):
            raise ValueError("Poisson 响应不能为负")
        if abs(self.p - 2.0) < 1e-8 and np.any(y <= 0):
            raise ValueError("Gamma 模型不能包含 y<=0 的样本，请仅用 N>0 样本")
        names = names or [f"x{j}" for j in range(k)]

        beta = np.zeros(k)
        if np.allclose(X[:, 0], 1.0):
            scale = np.average(y / np.exp(off), weights=w) if offset is not None \
                else np.average(y, weights=w)
            beta[0] = np.log(max(scale, 1e-6))

        mu = np.exp(np.clip(X @ beta + off, -30, 30))
        dev = weighted_deviance(y, mu, self.p, w)
        converged, n_iter = False, 0

        for it in range(1, self.max_iter + 1):
            dev_old = dev
            W = w * mu ** (2.0 - self.p)
            z = X @ beta + (y - mu) / mu
            XtW = X.T * W
            A = XtW @ X + self.ridge * np.eye(k)
            b = XtW @ z
            try:
                beta_new = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                beta_new = np.linalg.lstsq(A, b, rcond=None)[0]

            step = 1.0
            for _ in range(25):
                cand = beta + step * (beta_new - beta)
                mu_c = np.exp(np.clip(X @ cand + off, -30, 30))
                dev_c = weighted_deviance(y, mu_c, self.p, w)
                if np.isfinite(dev_c) and dev_c <= dev + 1e-10 * (abs(dev) + 1.0):
                    break
                step *= 0.5
            else:
                cand, mu_c, dev_c = beta.copy(), mu.copy(), dev

            delta = np.max(np.abs(cand - beta))
            beta, mu, dev = cand, mu_c, dev_c
            n_iter = it
            if delta < self.tol or abs(dev_old - dev_c) < self.tol * (abs(dev_old) + 1.0):
                converged = True
                break

        V = mu ** self.p
        chi2 = float(np.dot(w, (y - mu) ** 2 / V))
        df_resid = max(n - k, 1)
        phi = chi2 / df_resid
        W_final = w * mu ** (2.0 - self.p)
        cov = np.linalg.pinv(X.T @ (X * W_final[:, None]) + self.ridge * np.eye(k))
        se = np.sqrt(np.maximum(np.diag(cov) * phi, 0.0))

        self.result = GLMResult(
            beta=beta, se=se, names=list(names), p=self.p, phi=phi,
            deviance=dev, pearson_chi2=chi2, df_resid=df_resid,
            n_iter=n_iter, converged=converged, W_final=W_final,
            mu=mu, y=y, weights=w, offset=off, X=X,
        )
        return self.result

    def predict_linear(self, X) -> np.ndarray:
        if self.result is None:
            raise RuntimeError("请先 fit")
        return np.asarray(X, float) @ self.result.beta

    def predict_mean(self, X, offset=None) -> np.ndarray:
        if self.result is None:
            raise RuntimeError("请先 fit")
        X = np.asarray(X, float)
        off = np.zeros(X.shape[0]) if offset is None else np.asarray(offset, float)
        return np.exp(np.clip(X @ self.result.beta + off, -30, 30))


# ============================================================================ #
# 口径层：显式 treatment 编码、基准水平、合法组合
# ============================================================================ #
@dataclass
class Design:
    X: np.ndarray
    names: list[str]
    levels: dict[str, list[str]]      # 每因子的全部水平（基准水平在首位）
    base_levels: dict[str, str]
    term_map: dict[str, tuple[str, str]]  # 项名 -> (因子, 水平)


def build_design(df: pd.DataFrame, cat_cols: list[str],
                 base_levels: dict[str, str]) -> Design:
    """treatment 编码：基准水平必须来自调用方，绝不自行推断默认基准。"""
    cols, names, levels, term_map = [np.ones(len(df))], ["(intercept)"], {}, {}
    for c in cat_cols:
        if c not in base_levels:
            raise ValueError(f"因子 {c} 的基准水平未确认")
        lv = [str(v) for v in pd.unique(df[c].astype(str))]
        base = str(base_levels[c])
        if base not in lv:
            raise ValueError(f"因子 {c} 的基准水平 {base} 不在数据中")
        ordered = [base] + sorted(x for x in lv if x != base)
        levels[c] = ordered
        cat = pd.Categorical(df[c].astype(str), categories=ordered)
        for lvl in ordered[1:]:
            names.append(f"{c}[{lvl}]")
            cols.append((cat == lvl).astype(float))
            term_map[f"{c}[{lvl}]"] = (c, lvl)
    return Design(np.column_stack(cols), names, levels, base_levels, term_map)


# 四种口径预设；illegal 项用于 UI 防呆（命中即禁用提交）
SPEC_PRESETS = {
    "frequency": {
        "label": "频率（Poisson）", "p": 1.0, "response": "claim_count",
        "offset": "log_exposure", "weight": "none", "sample": "all",
        "semantic": "μ = exposure·exp(x'β)；暴露以 log offset 进入线性预测器，系数固定为 1。",
    },
    "severity": {
        "label": "强度（Gamma）", "p": 2.0, "response": "loss_per_claim",
        "offset": "none", "weight": "claim_count", "sample": "n_positive",
        "semantic": "仅在 N>0 样本上拟合案均赔款，以 claim_count 加权；Gamma 不支持 y=0。",
    },
    "pure_premium": {
        "label": "纯保费（Tweedie，总赔款）", "p": None, "response": "total_loss",
        "offset": "log_exposure", "weight": "none", "sample": "all",
        "semantic": "响应为 total_loss，log(exposure) offset；1<p<2 原生处理零点质量。",
    },
    "illegal_double_exposure": {
        "label": "（非法示例）频率比 + offset + 暴露权重", "p": 1.0,
        "response": "count_per_exposure", "offset": "log_exposure",
        "weight": "exposure", "sample": "all", "illegal": True,
        "semantic": "offset 与权重重复计入暴露，属非法组合，不得提交。",
    },
}


def validate_spec(spec: dict) -> tuple[bool, str]:
    """返回 (是否合法, 原因)。UI 用它决定按钮禁用态。"""
    off, w, resp = spec.get("offset"), spec.get("weight"), spec.get("response")
    if resp == "count_per_exposure" and off == "log_exposure" and w == "exposure":
        return False, "offset 与权重重复计入暴露：对 N/e 再用 log(e) offset 会二次缩放。"
    if resp == "loss_per_claim" and spec.get("sample") != "n_positive":
        return False, "Gamma 强度模型必须仅在 claim_count>0 的样本上拟合。"
    if resp == "loss_per_claim" and w != "claim_count":
        return False, "案均赔款应以 claim_count 作为先验权重。"
    if resp == "claim_count" and off != "log_exposure":
        return False, "赔案数响应必须以 log(exposure) 为 offset（或改用 N/e + exposure 权重）。"
    return True, ""


def response_vector(df: pd.DataFrame, spec: dict) -> np.ndarray:
    r = spec["response"]
    if r == "claim_count":
        return df["claim_count"].to_numpy(float)
    if r == "loss_per_claim":
        return (df["total_loss"] / df["claim_count"]).to_numpy(float)
    if r == "total_loss":
        return df["total_loss"].to_numpy(float)
    if r == "count_per_exposure":
        return (df["claim_count"] / df["exposure"]).to_numpy(float)
    raise ValueError(f"未知响应 {r}")


def fit_spec(df: pd.DataFrame, design: Design, spec: dict, p: float | None = None):
    """按口径预设拟合，返回 (GLMResult, 使用的样本掩码, 权重, offset)。"""
    ok, why = validate_spec(spec)
    if not ok:
        raise ValueError(why)
    mask = (df["claim_count"].to_numpy() > 0) if spec["sample"] == "n_positive" \
        else np.ones(len(df), bool)
    d = df[mask]
    X = design.X[mask]
    y = response_vector(d, spec)
    off = np.log(d["exposure"].to_numpy(float)) if spec["offset"] == "log_exposure" else None
    w = None
    if spec["weight"] == "claim_count":
        w = d["claim_count"].to_numpy(float)
    elif spec["weight"] == "exposure":
        w = d["exposure"].to_numpy(float)
    pp = spec["p"] if spec["p"] is not None else (p or 1.5)
    glm = TweedieGLM(p=pp)
    res = glm.fit(X, y, offset=off, weights=w, names=design.names)
    return res, mask, w, off


# ============================================================================ #
# 评价层
# ============================================================================ #
def gini_index(pred_pp, loss, exposure) -> tuple[float, np.ndarray, np.ndarray]:
    order = np.argsort(pred_pp)
    e, l = np.asarray(exposure, float)[order], np.asarray(loss, float)[order]
    x = np.concatenate([[0.0], np.cumsum(e) / e.sum()])
    y = np.concatenate([[0.0], np.cumsum(l) / max(l.sum(), _EPS)])
    return 1.0 - 2.0 * float(np.trapezoid(y, x)), x, y


def quantile_lift(pred_pp, loss, exposure, n_bins: int = 10) -> pd.DataFrame:
    order = np.argsort(pred_pp)
    idx = np.array_split(order, n_bins)
    overall = np.sum(loss) / np.sum(exposure)
    rows = []
    for q, ii in enumerate(idx, 1):
        pp = float(np.sum(np.asarray(loss)[ii]) / np.sum(np.asarray(exposure)[ii]))
        rows.append({"quantile": q, "n": len(ii),
                     "mean_predicted_pp": float(np.mean(np.asarray(pred_pp)[ii])),
                     "actual_pure_premium": pp, "lift": pp / overall})
    return pd.DataFrame(rows)


def deviance_residuals(y, mu, p, weights=None) -> np.ndarray:
    w = np.ones_like(np.asarray(y, float)) if weights is None else np.asarray(weights, float)
    return np.sign(np.asarray(y, float) - np.asarray(mu, float)) * np.sqrt(
        np.maximum(w * unit_deviance(y, mu, p), 0))


def d2_score(y, mu, p, weights=None) -> float:
    """解释偏差比例 1 - D(model)/D(null)；同一 p 内可比，跨 p 不可比。"""
    w = np.ones_like(np.asarray(y, float)) if weights is None else np.asarray(weights, float)
    mu0 = float(np.average(y, weights=w))
    d_null = weighted_deviance(y, np.full_like(np.asarray(y, float), mu0), p, w)
    return 1.0 - weighted_deviance(y, mu, p, w) / d_null


def phi_diagnostics(res: GLMResult) -> dict:
    """恒定 phi 的诊断信号（C11）。

    用拟合值分位分组后的 Pearson 残差平方**截尾均值**（去掉组内最高 5%）做趋势检验，
    兼顾 Poisson 零点质量与厚尾赔款：理论上 E[(y-mu)^2/V(mu)] = phi 应恒定。
    返回分组趋势 rho、首尾比与告警；有效组不足时明确不告警。
    """
    from scipy.stats import spearmanr
    pearson_sq = (res.y - res.mu) ** 2 / res.mu ** res.p
    fitted = np.log(np.maximum(res.mu, 1e-12))
    keep = np.isfinite(pearson_sq) & np.isfinite(fitted)
    if keep.sum() < 30:
        return {"corr": 0.0, "trend_rho": 0.0, "low_high_ratio": 1.0,
                "flag": False, "n": int(keep.sum()), "group_medians": []}
    f, q = fitted[keep], pearson_sq[keep]
    cuts = np.quantile(f, np.linspace(0, 1, 11))
    cuts = np.unique(cuts)
    idx = np.clip(np.searchsorted(cuts[1:-1], f, side="right"), 0, len(cuts) - 2)
    means = []
    for j in range(len(cuts) - 1):
        v = q[idx == j]
        if len(v) < 5:
            means.append(np.nan)
            continue
        # Poisson 赔案数有界，用完整均值才等于 φ；
        # Gamma/Tweedie 厚尾赔款用截尾均值抑制单笔大案。
        if abs(res.p - 1.0) < 1e-8:
            means.append(float(v.mean()))
        else:
            v = np.sort(v)[:max(3, int(len(v) * 0.95))]
            means.append(float(v.mean()))
    means = np.array(means)
    valid = np.isfinite(means)
    rho = float(spearmanr(np.arange(len(means))[valid], means[valid]).statistic) \
        if valid.sum() >= 5 else 0.0
    ratio = float(means[valid][-1] / max(means[valid][0], _EPS)) \
        if valid.sum() >= 5 else 1.0
    return {"corr": float(np.corrcoef(f, q)[0, 1]), "trend_rho": rho,
            "low_high_ratio": ratio, "group_means": means.tolist(),
            "flag": bool(valid.sum() >= 5 and abs(rho) > 0.5 and
                         (ratio > 2.0 or ratio < 0.5)),
            "n": int(keep.sum())}


# ============================================================================ #
# 费率表与 rebase
# ============================================================================ #
def rating_table(design: Design, res: GLMResult) -> pd.DataFrame:
    rows = []
    for c, levels in design.levels.items():
        for lvl in levels:
            nm = f"{c}[{lvl}]"
            rel = 1.0 if nm not in res.names else float(np.exp(res.beta[res.names.index(nm)]))
            se = 0.0 if nm not in res.names else float(res.se[res.names.index(nm)])
            rows.append({"factor": c, "level": lvl, "is_base": lvl == design.base_levels[c],
                         "relativity": rel, "beta": 0.0 if lvl == design.base_levels[c]
                         else float(res.beta[res.names.index(nm)]),
                         "std_err": se, "ci_rel_lower": np.exp(-1.96 * se) if rel else 1.0,
                         "ci_rel_upper": np.exp(1.96 * se)})
    return pd.DataFrame(rows)


def rebase(table: pd.DataFrame, factor: str, new_base: str,
           base_rate: float) -> tuple[pd.DataFrame, float, float]:
    """更换基准水平；返回 (新表, 新基础费率, 保费不变性最大相对误差)。

    不变量：prod(rel') * base_rate' = prod(rel) * base_rate。
    """
    sub = table[table.factor == factor].set_index("level")
    if new_base not in sub.index:
        raise ValueError("新基准水平不存在")
    r_new = float(sub.loc[new_base, "relativity"])
    out = table.copy()
    m = out.factor == factor
    out.loc[m, "relativity"] = out.loc[m, "relativity"] / r_new
    out.loc[m, "is_base"] = out.loc[m, "level"] == new_base
    new_base_rate = base_rate * r_new

    # 随机组合验证不变量
    rng = np.random.default_rng(0)
    err = 0.0
    for f in table.factor.unique():
        lv = table[table.factor == f].level.tolist()
        for _ in range(50):
            combo = {g: rng.choice(table[table.factor == g].level.tolist())
                     for g in table.factor.unique()}
            old = base_rate * np.prod([float(table[(table.factor == g) &
                                                    (table.level == v)].relativity.iloc[0])
                                       for g, v in combo.items()])
            new = new_base_rate * np.prod([float(out[(out.factor == g) &
                                                      (out.level == v)].relativity.iloc[0])
                                           for g, v in combo.items()])
            err = max(err, abs(old - new) / max(abs(old), _EPS))
    return out, new_base_rate, float(err)


def predict_from_table(df: pd.DataFrame, table: pd.DataFrame,
                       base_rate: float) -> np.ndarray:
    """由费率表重建每单纯保费（C6：与模型预测一致性检验用）。"""
    out = np.full(len(df), base_rate)
    for c in table.factor.unique():
        m = table.factor == c
        mp = dict(zip(table[m].level, table[m].relativity))
        out *= df[c].astype(str).map(mp).fillna(1.0).to_numpy(float)
    return out


# ============================================================================ #
# 不变契约入口：fit_project
# ============================================================================ #
@dataclass
class ProjectResult:
    design: Design
    freq: GLMResult
    sev: GLMResult
    tweedie: GLMResult
    p: float
    split: dict
    metrics: dict
    rating_table: pd.DataFrame
    p_grid: pd.DataFrame
    fig_paths: list[str] = field(default_factory=list)


def fit_project(config: dict, df: pd.DataFrame) -> ProjectResult:
    """纯函数：同一 config + 同一数据 => 同一系数与指标（R1 合约）。

    config 必需键：cat_cols, base_levels, p, seed, test_size, p_grid
    """
    cat = list(config["cat_cols"])
    design = build_design(df, cat, dict(config["base_levels"]))
    rng = np.random.default_rng(int(config.get("seed", 42)))
    is_test = rng.random(len(df)) < float(config.get("test_size", 0.30))
    train, test = df[~is_test].copy(), df[is_test].copy()
    dtr = build_design(train, cat, dict(config["base_levels"]))
    dte = build_design(test, cat, dict(config["base_levels"]))

    f_spec = SPEC_PRESETS["frequency"]
    s_spec = SPEC_PRESETS["severity"]
    f_res, _, _, _ = fit_spec(train, dtr, f_spec)
    s_res, _, _, _ = fit_spec(train, dtr, s_spec)

    p = float(config.get("p", 1.5))
    tw_spec = SPEC_PRESETS["pure_premium"]
    tw_res, _, _, _ = fit_spec(train, dtr, tw_spec, p=p)

    # 样本外预测（单位暴露纯保费）
    pred_fs = (np.exp(np.clip(dte.X @ f_res.beta, -30, 30))
               * np.exp(np.clip(dte.X @ s_res.beta, -30, 30)))
    pred_tw = np.exp(np.clip(dte.X @ tw_res.beta, -30, 30))
    loss, expo = test.total_loss.to_numpy(float), test.exposure.to_numpy(float)

    g_fs, x_fs, y_fs = gini_index(pred_fs, loss, expo)
    g_tw, _, _ = gini_index(pred_tw, loss, expo)
    lift = quantile_lift(pred_fs, loss, expo)
    tab = rating_table(design, f_res)
    base_rate = float(np.exp(f_res.beta[0] + s_res.beta[0]))
    rebuilt = predict_from_table(test, _combine_pp_table(design, f_res, s_res), base_rate)

    metrics = {
        "n_train": len(train), "n_test": len(test),
        "freq_deviance": f_res.deviance, "freq_phi": f_res.phi,
        "freq_d2": d2_score(f_res.y, f_res.mu, 1.0),
        "sev_deviance": s_res.deviance, "sev_phi": s_res.phi,
        "sev_d2": d2_score(s_res.y, s_res.mu, 2.0, s_res.weights),
        "tweedie_deviance": tw_res.deviance, "tweedie_phi": tw_res.phi,
        "tweedie_p": p,
        "gini_fs": g_fs, "gini_tw": g_tw,
        "calibration_fs": float((pred_fs * expo).sum() / max(loss.sum(), _EPS)),
        "calibration_tw": float((pred_tw * expo).sum() / max(loss.sum(), _EPS)),
        "calibration_warning": bool(abs(float((pred_fs * expo).sum() /
                                              max(loss.sum(), _EPS)) - 1.0) > 0.05),
        # 无系统性偏差看均值偏差；平均绝对误差仅作抽样噪声参考
        "predicted_vs_true_pp_bias": float(
            np.mean(pred_fs - test.true_pure_premium.to_numpy(float))
            / max(np.mean(test.true_pure_premium.to_numpy(float)), _EPS))
        if "true_pure_premium" in test.columns else None,
        "predicted_vs_true_pp_mad": float(
            np.mean(np.abs(pred_fs - test.true_pure_premium.to_numpy(float)))
            / max(np.mean(test.true_pure_premium.to_numpy(float)), _EPS))
        if "true_pure_premium" in test.columns else None,
        "lift_top": float(lift.lift.iloc[-1]), "lift_bottom": float(lift.lift.iloc[0]),
        "lift_reversals": int(np.sum(np.diff(lift.lift.to_numpy()) < -0.05)),
        "base_rate": base_rate,
        "rebuild_max_rel_error": float(np.max(np.abs(rebuilt - pred_fs) /
                                              np.maximum(pred_fs, _EPS))),
        "phi_diag_freq": phi_diagnostics(f_res),
        "phi_diag_sev": phi_diagnostics(s_res),
        "lorenz_x": x_fs.tolist(), "lorenz_y": y_fs.tolist(),
        "lift_table": lift,
        "converged": bool(f_res.converged and s_res.converged and tw_res.converged),
        "iter": {"freq": f_res.n_iter, "sev": s_res.n_iter, "tweedie": tw_res.n_iter},
    }

    grid = []
    for pp in config.get("p_grid", [1.1, 1.3, 1.5, 1.7, 1.9]):
        r, _, _, _ = fit_spec(train, dtr, tw_spec, p=float(pp))
        mu_te = np.exp(np.clip(dte.X @ r.beta + np.log(expo), -30, 30))
        grid.append({"p": float(pp), "train_deviance": r.deviance,
                     "test_deviance": weighted_deviance(loss, mu_te, float(pp)),
                     "phi": r.phi, "iter": r.n_iter,
                     "deviance_comparable_across_p": False})
    return ProjectResult(
        design=design, freq=f_res, sev=s_res, tweedie=tw_res, p=p,
        split={"seed": int(config.get("seed", 42)),
               "test_size": float(config.get("test_size", 0.30)),
               "kind": "random_row", "n_train": len(train), "n_test": len(test)},
        metrics=metrics, rating_table=tab, p_grid=pd.DataFrame(grid),
    )


def _combine_pp_table(design: Design, f: GLMResult, s: GLMResult) -> pd.DataFrame:
    t = rating_table(design, f)
    t["relativity"] = 1.0
    for i, row in t.iterrows():
        nm = f"{row['factor']}[{row['level']}]"
        rf = 1.0 if nm not in f.names else float(np.exp(f.beta[f.names.index(nm)]))
        rs = 1.0 if nm not in s.names else float(np.exp(s.beta[s.names.index(nm)]))
        t.at[i, "relativity"] = rf * rs
    return t
