"""
glm_pricing.py —— 非寿险费率厘定的小型 GLM 核心库（纯 NumPy/Pandas）

统一用 IRLS 求解 Tweedie 族 GLM（log link）：
    Var(Y_i) = phi * mu_i**p / omega_i
    eta_i    = x_i^T beta + offset_i
    mu_i     = exp(eta_i)

    p = 1 : Poisson（赔案数 / 频率）
    p = 2 : Gamma（案均赔款 / 强度）
    1<p<2: 复合 Poisson-Gamma（总赔款 / 纯保费）

IRLS 工作响应与权重（log link, dmu/deta = mu）：
    W_i = omega_i / (V(mu_i) * (deta/dmu)^2) = omega_i * mu_i**(2-p)
    z_i = x_i^T beta + (y_i - mu_i) / mu_i
    beta <- (X'WX)^{-1} X'Wz

phi 是公共尺度，不影响 beta 更新；拟合后用 Pearson chi2/(n-k) 估计，
用于系数标准误。所有公式与报告《非寿险费率厘定GLM研究报告》第 3、4 节一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

_EPS = 1e-300


# --------------------------------------------------------------------------- #
# 偏差（unit deviance）
# --------------------------------------------------------------------------- #
def unit_deviance(y: np.ndarray, mu: np.ndarray, p: float) -> np.ndarray:
    """Tweedie 单位偏差 d(y,mu)，已含因子 2；不含权重 omega。

    p=1     : 2[y log(y/mu) - (y-mu)]                      (Poisson)
    p=2     : 2[y/mu - 1 - log(y/mu)]                      (Gamma)
    1<p<2   : 2[y^{2-p}/((1-p)(2-p)) - y mu^{1-p}/(1-p) + mu^{2-p}/(2-p)]
    """
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    mu = np.clip(mu, 1e-12, None)

    if abs(p - 1.0) < 1e-8:
        out = -2.0 * (y - mu)
        pos = y > 0
        out[pos] += 2.0 * y[pos] * np.log(y[pos] / mu[pos])
        return out

    if abs(p - 2.0) < 1e-8:
        out = 2.0 * (y / mu - 1.0)
        pos = y > 0
        out[pos] -= 2.0 * np.log(y[pos] / mu[pos])
        out[~pos] = np.inf  # Gamma 不支持 y=0；强度模型仅用 N>0 样本
        return out

    a, b = 2.0 - p, 1.0 - p  # a>0, b<0
    out = np.empty_like(y)
    pos = y > 0
    # y=0 时 y^a=0, y*mu^b=0，只剩 mu^a/a
    out[~pos] = mu[~pos] ** a / a
    yp, mp = y[pos], mu[pos]
    out[pos] = (yp ** a) / (b * a) - yp * (mp ** b) / b + (mp ** a) / a
    return 2.0 * out


def weighted_deviance(y, mu, p, weights=None) -> float:
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, float)
    return float(np.dot(w, unit_deviance(y, mu, p)))


# --------------------------------------------------------------------------- #
# GLM 拟合结果
# --------------------------------------------------------------------------- #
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

    @property
    def aic_approx(self) -> float:
        """近似 AIC = deviance + 2k（仅作同分布内的粗略比较，不作跨 p 似然比检验）。"""
        return self.deviance + 2.0 * len(self.beta)

    def summary(self) -> pd.DataFrame:
        z = np.divide(self.beta, self.se, out=np.zeros_like(self.beta), where=self.se > 0)
        return pd.DataFrame(
            {
                "term": self.names,
                "beta": self.beta,
                "exp_beta_relativity": np.exp(self.beta),
                "std_err": self.se,
                "z_value": z,
                "p_value": 2.0 * norm.sf(np.abs(z)),
            }
        )


class TweedieGLM:
    """log-link Tweedie GLM，IRLS 求解；支持 offset 与先验权重 omega。"""

    def __init__(self, p: float = 1.5, tol: float = 1e-9,
                 max_iter: int = 200, ridge: float = 1e-10):
        self.p = float(p)
        self.tol = tol
        self.max_iter = max_iter
        self.ridge = ridge
        self.result: GLMResult | None = None

    # ------------------------------------------------------------------ #
    def fit(self, X, y, offset=None, weights=None, names=None) -> GLMResult:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, k = X.shape
        off = np.zeros(n) if offset is None else np.asarray(offset, float)
        w = np.ones(n) if weights is None else np.asarray(weights, float)
        if np.any(w <= 0):
            raise ValueError("weights (omega) 必须为正")
        if self.p <= 1.0 - 1e-8 and np.any(y < 0):
            raise ValueError("Poisson 响应不能为负")
        if abs(self.p - 2.0) < 1e-8 and np.any(y <= 0):
            raise ValueError("Gamma 模型不能包含 y<=0 的样本，请先过滤 N>0")

        names = names or [f"x{j}" for j in range(k)]

        # 初值：截距取加权响应均值的对数，其余为 0
        beta = np.zeros(k)
        if np.allclose(X[:, 0], 1.0):
            scale = np.average(y / np.exp(off), weights=w) if offset is not None \
                else np.average(y, weights=w)
            beta[0] = np.log(max(scale, 1e-6))

        eta = X @ beta + off
        mu = np.exp(np.clip(eta, -30, 30))
        dev = weighted_deviance(y, mu, self.p, w)
        converged = False
        n_iter = 0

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

            # 半步回退，保证偏差下降
            step = 1.0
            for _ in range(25):
                cand = beta + step * (beta_new - beta)
                eta_c = X @ cand + off
                mu_c = np.exp(np.clip(eta_c, -30, 30))
                dev_c = weighted_deviance(y, mu_c, self.p, w)
                if np.isfinite(dev_c) and dev_c <= dev + 1e-10 * (abs(dev) + 1.0):
                    break
                step *= 0.5
            else:
                cand, mu_c, dev_c = beta.copy(), mu.copy(), dev

            delta = np.max(np.abs(cand - beta))
            beta, mu, dev, eta = cand, mu_c, dev_c, X @ cand + off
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

    # ------------------------------------------------------------------ #
    def predict_mean(self, X, offset=None) -> np.ndarray:
        """E[Y | x, offset] = exp(X beta + offset)。"""
        if self.result is None:
            raise RuntimeError("请先 fit")
        X = np.asarray(X, float)
        off = np.zeros(X.shape[0]) if offset is None else np.asarray(offset, float)
        return np.exp(np.clip(X @ self.result.beta + off, -30, 30))

    def predict_linear(self, X) -> np.ndarray:
        """单位暴露下的 eta = X beta（不含 offset）。"""
        if self.result is None:
            raise RuntimeError("请先 fit")
        return np.asarray(X, float) @ self.result.beta


# --------------------------------------------------------------------------- #
# 定价模型封装
# --------------------------------------------------------------------------- #
class FrequencySeverityModel:
    """频率-强度双模型基线。

    频率: p=1,  y=claim_count, offset=log(exposure), omega=1,      全量样本
    强度: p=2,  y=total_loss/claim_count, omega=claim_count,       仅 N>0 样本
    """

    def __init__(self, build_design):
        self.build_design = build_design
        self.freq: TweedieGLM | None = None
        self.sev: TweedieGLM | None = None

    def fit(self, df: pd.DataFrame):
        X, names = self.build_design(df)
        self.freq = TweedieGLM(p=1.0)
        self.freq.fit(
            X, df["claim_count"].to_numpy(), offset=np.log(df["exposure"].to_numpy()),
            names=names,
        )
        mask = df["claim_count"].to_numpy() > 0
        self.sev = TweedieGLM(p=2.0)
        self.sev.fit(
            X[mask], (df["total_loss"] / df["claim_count"]).to_numpy()[mask],
            weights=df["claim_count"].to_numpy()[mask], names=names,
        )
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X, _ = self.build_design(df)
        freq = self.freq.predict_linear(X)          # 单位暴露频率
        freq = np.exp(np.clip(freq, -30, 30))
        sev = np.exp(np.clip(self.sev.predict_linear(X), -30, 30))
        return pd.DataFrame({"freq": freq, "sev": sev, "pure_premium": freq * sev})

    @property
    def base_pure_premium(self) -> float:
        return float(np.exp(self.freq.result.beta[0] + self.sev.result.beta[0]))


class PurePremiumTweedie:
    """Tweedie 单模型（响应 = 总赔款 S，offset = log e，omega = 1）。

    等价于 "y=S/e 且 omega=e^{2-p}、无 offset" 的写法；
    刻意避免 "S/e 再乘 offset" 的重复缩放陷阱。
    """

    def __init__(self, p: float = 1.5, build_design=None):
        self.p = p
        self.build_design = build_design
        self.glm: TweedieGLM | None = None

    def fit(self, df: pd.DataFrame):
        X, names = self.build_design(df)
        self.glm = TweedieGLM(p=self.p)
        self.glm.fit(
            X, df["total_loss"].to_numpy(), offset=np.log(df["exposure"].to_numpy()),
            names=names,
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = self.build_design(df)
        return np.exp(np.clip(self.glm.predict_linear(X), -30, 30))

    def test_deviance(self, df: pd.DataFrame) -> float:
        X, _ = self.build_design(df)
        mu = self.glm.predict_mean(X, np.log(df["exposure"].to_numpy()))
        return weighted_deviance(df["total_loss"].to_numpy(), mu, self.p)


# --------------------------------------------------------------------------- #
# 验证指标
# --------------------------------------------------------------------------- #
def gini_index(pred_pp: np.ndarray, loss: np.ndarray, exposure: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """有序 Lorenz 曲线与 Gini 指数（Frees, Meyers & Cummins）。"""
    order = np.argsort(pred_pp)
    e = np.asarray(exposure, float)[order]
    l = np.asarray(loss, float)[order]
    x = np.concatenate([[0.0], np.cumsum(e) / e.sum()])
    y = np.concatenate([[0.0], np.cumsum(l) / max(l.sum(), _EPS)])
    auc = float(np.trapezoid(y, x))
    return 1.0 - 2.0 * auc, x, y


def quantile_lift(pred_pp, loss, exposure, n_bins: int = 10) -> pd.DataFrame:
    """按预测风险分位分组的 lift（ exposures 分位近似用等记录数分位）。"""
    order = np.argsort(pred_pp)
    idx = np.array_split(order, n_bins)
    overall = np.sum(loss) / np.sum(exposure)
    rows = []
    for q, ii in enumerate(idx, 1):
        pp = float(np.sum(np.asarray(loss)[ii]) / np.sum(np.asarray(exposure)[ii]))
        rows.append({
            "quantile": q,
            "n": len(ii),
            "mean_predicted_pp": float(np.mean(np.asarray(pred_pp)[ii])),
            "actual_pure_premium": pp,
            "lift": pp / overall,
        })
    return pd.DataFrame(rows)


def deviance_residuals(y, mu, p, weights=None) -> np.ndarray:
    w = np.ones_like(np.asarray(y, float)) if weights is None else np.asarray(weights, float)
    d = unit_deviance(y, mu, p)
    return np.sign(np.asarray(y, float) - np.asarray(mu, float)) * np.sqrt(np.maximum(w * d, 0))
