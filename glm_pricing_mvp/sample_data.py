"""内置演示数据：已知真实费率因子的保单级模拟（用于无 CSV 时体验 MVP）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = {
    "region": ["A", "B", "C"],
    "vehicle": ["sedan", "suv", "sport"],
    "age_band": ["25-34", "18-24", "35-54", "55+"],
}
TRUE_FREQ = {
    "region": {"A": 1.00, "B": 1.35, "C": 0.80},
    "vehicle": {"sedan": 1.00, "suv": 1.10, "sport": 1.60},
    "age_band": {"25-34": 1.00, "18-24": 1.70, "35-54": 0.75, "55+": 0.90},
}
TRUE_SEV = {
    "region": {"A": 1.00, "B": 1.15, "C": 1.30},
    "vehicle": {"sedan": 1.00, "suv": 1.25, "sport": 1.10},
    "age_band": {"25-34": 1.00, "18-24": 0.95, "35-54": 1.05, "55+": 1.20},
}
LAM0, MU0, ALPHA = 0.12, 6000.0, 2.0
P_THEORY = (ALPHA + 2) / (ALPHA + 1)
AGE_PROBS = {"A": [0.35, 0.15, 0.35, 0.15], "B": [0.25, 0.30, 0.30, 0.15],
             "C": [0.20, 0.40, 0.25, 0.15]}


def simulate(n: int = 30000, seed: int = 20261230,
             with_posterior_hint: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    e = rng.uniform(0.1, 1.0, n)
    region = rng.choice(LEVELS["region"], n, p=[0.40, 0.35, 0.25])
    vehicle = rng.choice(LEVELS["vehicle"], n, p=[0.50, 0.35, 0.15])
    age = np.empty(n, dtype=object)
    for r, probs in AGE_PROBS.items():
        m = region == r
        age[m] = rng.choice(LEVELS["age_band"], int(m.sum()), p=probs)
    df = pd.DataFrame({"policy_id": [f"P{i:06d}" for i in range(n)],
                       "exposure": e, "region": region, "vehicle": vehicle,
                       "age_band": age})
    lam, sev = np.full(n, LAM0), np.full(n, MU0)
    for c in LEVELS:
        lam *= df[c].map(TRUE_FREQ[c]).to_numpy()
        sev *= df[c].map(TRUE_SEV[c]).to_numpy()
    N = rng.poisson(lam * e)
    S = np.zeros(n)
    hit = N > 0
    S[hit] = rng.gamma(ALPHA * N[hit], sev[hit] / ALPHA)
    df["claim_count"] = N
    df["total_loss"] = S
    if with_posterior_hint:
        df["ncd_level"] = rng.integers(0, 5, n)  # 故意放入后验字段，用于验证警告
    df["true_freq"] = lam
    df["true_sev"] = sev
    df["true_pure_premium"] = lam * sev
    return df


def truth_relativity(factor: str, level: str, part: str = "freq") -> float:
    return (TRUE_FREQ if part == "freq" else TRUE_SEV)[factor][level]
