"""
contract.py —— 数据层：字段契约校验、行过滤台账、数据指纹、后验变量扫描

硬失败阻断流程；软警告只提示。过滤台账满足守恒：原始 = 保留 + 各规则滤除。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED = ["exposure", "claim_count", "total_loss"]
POSTERIOR_HINTS = [
    "ncd", "bonus", "malus", "bm_", "claim_history", "prev_claim", "prior_claim",
    "past_claim", "hist_loss", "claims_last", "no_claim", "experience_rating",
    "后验", "历史赔", "上年赔", "无赔款", "续保等级",
]


@dataclass
class ContractResult:
    ok: bool
    df: pd.DataFrame | None
    errors: list[str]
    warnings: list[str]
    ledger: pd.DataFrame
    fingerprint: dict


def scan_posterior_columns(cols) -> list[str]:
    hits = []
    for c in cols:
        lc = str(c).lower()
        if any(h in lc for h in POSTERIOR_HINTS):
            hits.append(str(c))
    return hits


def validate(df: pd.DataFrame, roles: dict) -> ContractResult:
    """roles: {'exposure':..., 'claim_count':..., 'total_loss':..., 'policy_id':...|None}

    所有失败信号具体到"列名 + 行号范围 + 建议动作"，不抛未捕获异常栈。
    """
    errors, warnings = [], []
    d = df.copy()
    for k in REQUIRED:
        if roles.get(k) not in d.columns:
            errors.append(f"缺少必需列 `{k}`（当前角色映射为 {roles.get(k)}）；请在口径页指定正确字段。")

    ledger_rows = []

    def record(rule, n, expo, loss, action):
        ledger_rows.append({"rule": rule, "rows_dropped": int(n),
                            "exposure_dropped": float(expo), "loss_dropped": float(loss),
                            "suggested_action": action})

    if errors:
        return ContractResult(False, None, errors, warnings, pd.DataFrame(ledger_rows), {})

    d = d.rename(columns={roles["exposure"]: "exposure",
                          roles["claim_count"]: "claim_count",
                          roles["total_loss"]: "total_loss"})
    if roles.get("policy_id"):
        d = d.rename(columns={roles["policy_id"]: "policy_id"})

    n0 = len(d)
    for c in REQUIRED:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    e0, l0 = float(d.exposure.sum(skipna=True)), float(d.total_loss.sum(skipna=True))

    # --- 硬失败型规则（滤除行，但记录台账） ---
    bad_exp = d.exposure.isna() | (d.exposure <= 0)
    if bad_exp.any():
        rows = np.flatnonzero(bad_exp.to_numpy())[:5].tolist()
        record("exposure<=0 或非数值", bad_exp.sum(),
               float(d.loc[bad_exp, "exposure"].sum(skipna=True)),
               float(d.loc[bad_exp, "total_loss"].sum(skipna=True)),
               f"检查行号 {rows}；若 0 表示整年未承保，确认应删除还是补录")
        d = d[~bad_exp]
        warnings.append(f"exposure 非法行 {int(bad_exp.sum())} 条已滤除；请确认是否为整年未承保。")

    bad_n = d.claim_count.isna() | (d.claim_count < 0) | (d.claim_count % 1 != 0)
    if bad_n.any():
        rows = np.flatnonzero(bad_n.to_numpy())[:5].tolist()
        record("claim_count 负值/非整数/缺失", bad_n.sum(),
               float(d.loc[bad_n, "exposure"].sum()), float(d.loc[bad_n, "total_loss"].sum()),
               f"检查行号 {rows}；赔案数必须是非负整数")
        d = d[~bad_n]
        warnings.append(f"claim_count 非法行 {int(bad_n.sum())} 条已滤除。")

    bad_l = d.total_loss.isna() | (d.total_loss < 0)
    if bad_l.any():
        rows = np.flatnonzero(bad_l.to_numpy())[:5].tolist()
        record("total_loss 负值/缺失", bad_l.sum(),
               float(d.loc[bad_l, "exposure"].sum()), float(d.loc[bad_l, "total_loss"].sum(skipna=True)),
               f"检查行号 {rows}；赔款额不能为负")
        d = d[~bad_l]
        warnings.append(f"total_loss 非法行 {int(bad_l.sum())} 条已滤除。")

    # --- 软警告型规则 ---
    if (d.exposure > 1).any():
        warnings.append(f"存在 {int((d.exposure > 1).sum())} 行 exposure>1；请确认是否已按年化口径折算。")
    if (d.claim_count > 4).any():
        warnings.append(f"存在 {int((d.claim_count > 4).sum())} 行 claim_count>4；检查是否为极端赔付或数据重复。")
    zero_mismatch = ((d.claim_count > 0) & (d.total_loss == 0)) | \
                    ((d.claim_count == 0) & (d.total_loss > 0))
    if zero_mismatch.any():
        warnings.append(f"{int(zero_mismatch.sum())} 行 claim_count 与 total_loss 的零值不一致；"
                        "可能是未结案、免赔额或口径错配。")
    if "policy_id" in d.columns and d.policy_id.duplicated().any():
        errors.append("policy_id 声明为标识但存在重复；分组切分与逐单对账将失效，请先去重或改选标识列。")
    if "policy_id" not in d.columns:
        warnings.append("未提供 policy_id：无法做逐单对账与分组切分；随机行切分可能泄漏同一保单信息。")

    hinted = scan_posterior_columns([c for c in df.columns])
    if hinted:
        warnings.append("疑似后验（经验评级）字段：" + ", ".join(hinted) +
                        "；这些字段不得作为先验定价协变量混入候选因子。")

    # 时间字段检测（C13）
    date_like = [str(c) for c in df.columns
                 if re.search(r"date|year|period|accident|underwrit|时间|日期|年度|年", str(c), re.I)]
    warnings.append(("检测到疑似时间字段：" + ", ".join(date_like) + "；如有事故年/承保年，"
                     "建议用时间切分验证跨年度稳定性。") if date_like else
                    "本数据无时间字段，无法做时间验证；若用于申报论证，请补充按事故年/承保年的数据。")

    # 守恒台账
    ledger = pd.DataFrame(ledger_rows) if ledger_rows else pd.DataFrame(
        columns=["rule", "rows_dropped", "exposure_dropped", "loss_dropped", "suggested_action"])
    e_keep, l_keep = float(d.exposure.sum()), float(d.total_loss.sum())
    ledger.loc[len(ledger)] = {"rule": "保留（建模样本）", "rows_dropped": len(d),
                               "exposure_dropped": e_keep, "loss_dropped": l_keep,
                               "suggested_action": "—"}
    ok = len(errors) == 0 and len(d) > 0
    if not ok and len(d) == 0:
        errors.append("过滤后无有效样本，无法建模。")

    # 数据指纹
    fp = {
        "n_raw": int(n0), "n_kept": int(len(d)), "n_cols": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "raw_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:16],
        "kept_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(d, index=True).values.tobytes()).hexdigest()[:16],
        "exposure_raw": round(e0, 4), "exposure_kept": round(e_keep, 4),
        "loss_raw": round(l0, 4), "loss_kept": round(l_keep, 4),
        "rows_conserved": bool(n0 == len(d) + int(ledger[ledger.rule != "保留（建模样本）"].rows_dropped.sum())),
        "exposure_conserved": bool(abs(e0 - e_keep -
                                      ledger[ledger.rule != "保留（建模样本）"].exposure_dropped.sum()) < 1e-4),
        "zero_claim_share": float((d.claim_count == 0).mean()),
        "observed_pure_premium": float(l_keep / max(e_keep, 1e-12)),
        "has_date_field": bool(date_like),
        "posterior_hint_columns": hinted,
    }
    return ContractResult(ok, d.reset_index(drop=True), errors, warnings, ledger, fp)


def factor_profile(df: pd.DataFrame, c: str) -> pd.DataFrame:
    """单因子经验画像：暴露占比、经验频率、经验案均、经验纯保费、相对度。"""
    g = df.groupby(c, observed=True).agg(
        n=("exposure", "size"), exposure=("exposure", "sum"),
        claims=("claim_count", "sum"), loss=("total_loss", "sum"))
    g["exposure_share"] = g.exposure / g.exposure.sum()
    g["emp_freq"] = g.claims / g.exposure
    g["emp_sev"] = np.where(g.claims > 0, g.loss / g.claims.replace(0, np.nan), 0)
    g["emp_pp"] = g.loss / g.exposure
    g["rel_pp"] = g.emp_pp / g.emp_pp.mean()
    return g.reset_index().rename(columns={c: "level"})


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
