"""
simulate_data.py —— 已知真实费率因子的车险组合模拟 + 显式类别编码

生成过程（与研究报告 §6.1 一致）：
    e_i      ~ U(0.1, 1.0)
    lambda_i = LAM0 * prod(TRUE_FREQ[factor])
    N_i      ~ Poisson(lambda_i * e_i)
    mu_i^s   = MU0   * prod(TRUE_SEV[factor])
    C_ik     ~ Gamma(shape=ALPHA, scale=mu_i^s / ALPHA)
    S_i      = sum_{k=1}^{N_i} C_ik        (N_i=0 时 S_i=0)

因此 S_i | N_i>0 服从 Gamma(ALPHA*N_i, scale=mu_i^s/ALPHA)，
可向量化生成；对应的 Tweedie 理论幂参数 p=(ALPHA+2)/(ALPHA+1)=4/3。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = {
    "region": ["A", "B", "C"],                       # 第一个为基准水平
    "vehicle": ["sedan", "suv", "sport"],
    "age_band": ["25-34", "18-24", "35-54", "55+"],
}
CAT_COLS = list(LEVELS)
BASE_LEVELS = {c: lv[0] for c, lv in LEVELS.items()}

TRUE_FREQ = {
    "region": {"A": 1.00, "B": 1.35, "C": 0.80},
    "vehicle": {"sedan": 1.00, "suv": 1.10, "sport": 1.60},
    "age_band": {"25-34": 1.00, "18-24": 1.70, "35-54": 0.75, "55+": 0.90},
}
# 故意让部分因子方向与频率相反（18-24 高频低损、C 区低频高损、55+ 低频高损），
# 用于展示 Tweedie 单模型的结构局限。
TRUE_SEV = {
    "region": {"A": 1.00, "B": 1.15, "C": 1.30},
    "vehicle": {"sedan": 1.00, "suv": 1.25, "sport": 1.10},
    "age_band": {"25-34": 1.00, "18-24": 0.95, "35-54": 1.05, "55+": 1.20},
}

LAM0 = 0.12        # 基准每车年频率
MU0 = 6000.0       # 基准案均赔款
ALPHA = 2.0        # 单次赔款 Gamma shape；理论 Tweedie p = 4/3
P_THEORY = (ALPHA + 2.0) / (ALPHA + 1.0)

# region 与 age_band 相关：不同地区的年龄结构不同（用于"纯度测试"）
AGE_PROBS = {
    "A": [0.35, 0.15, 0.35, 0.15],
    "B": [0.25, 0.30, 0.30, 0.15],
    "C": [0.20, 0.40, 0.25, 0.15],
}


def _rel(df: pd.DataFrame, table: dict) -> np.ndarray:
    out = np.ones(len(df))
    for c in CAT_COLS:
        out *= df[c].map(table[c]).to_numpy()
    return out


def simulate(n: int = 30000, seed: int = 20261230) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    e = rng.uniform(0.1, 1.0, n)
    region = rng.choice(LEVELS["region"], n, p=[0.40, 0.35, 0.25])
    vehicle = rng.choice(LEVELS["vehicle"], n, p=[0.50, 0.35, 0.15])
    age = np.empty(n, dtype=object)
    for r, probs in AGE_PROBS.items():
        m = region == r
        age[m] = rng.choice(LEVELS["age_band"], int(m.sum()), p=probs)

    df = pd.DataFrame({
        "exposure": e, "region": region, "vehicle": vehicle, "age_band": age,
    })
    lam = LAM0 * _rel(df, TRUE_FREQ)
    sev = MU0 * _rel(df, TRUE_SEV)

    N = rng.poisson(lam * e)
    S = np.zeros(n)
    hit = N > 0
    # 向量化：S_i ~ Gamma(ALPHA*N_i, scale = sev_i/ALPHA)
    S[hit] = rng.gamma(ALPHA * N[hit], sev[hit] / ALPHA)

    df["claim_count"] = N
    df["total_loss"] = S
    df["true_freq"] = lam
    df["true_sev"] = sev
    df["true_pure_premium"] = lam * sev
    return df


def build_design(df: pd.DataFrame):
    """显式基准水平的 treatment 编码，返回 (X, names)。

    第一列为截距；每个类别变量的第一个 LEVELS 水平为基准，不生成哑变量。
    """
    cols = [np.ones(len(df))]
    names = ["(intercept)"]
    for c in CAT_COLS:
        cat = pd.Categorical(df[c], categories=LEVELS[c])
        if cat.isna().any():
            raise ValueError(f"{c} 含未登记水平，请检查 LEVELS")
        for lvl in LEVELS[c][1:]:
            cols.append((cat == lvl).astype(float))
            names.append(f"{c}[{lvl}]")
    return np.column_stack(cols), names


def design_dictionary() -> str:
    lines = [
        "# 数据字典（口径不可互换）",
        "",
        "| 项目 | 口径 |",
        "|---|---|",
        "| 响应（频率模型） | claim_count，offset=log(exposure)，omega=1，全量样本 |",
        "| 响应（强度模型） | total_loss/claim_count，omega=claim_count，仅 claim_count>0 |",
        "| 响应（Tweedie） | total_loss，offset=log(exposure)，omega=1，全量样本 |",
        "| 类别基准水平 | " + ", ".join(f"{c}={LEVELS[c][0]}" for c in CAT_COLS) + " |",
        "| 编码 | treatment 哑变量，截距列显式加入 |",
        "| 暴露单位 | 车年 e∈[0.1,1.0] |",
        f"| 理论 Tweedie p | (ALPHA+2)/(ALPHA+1) = {P_THEORY:.4f} |",
        f"| Gamma 离散度 phi | 1/ALPHA = {1/ALPHA:.4f} |",
        "",
        "Tweedie 单模型亦可写成 y=total_loss/exposure、omega=exposure^(2-p)、无 offset；",
        "本实现选前者以保持数值稳定，并避免对 S/e 再用 offset 造成重复缩放。",
    ]
    return "\n".join(lines)
