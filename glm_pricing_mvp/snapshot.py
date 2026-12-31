"""
snapshot.py —— 导出层：project 目录、诊断图、摘要报告、哈希清单与 zip 打包

快照不可变、派生可重算：每次成功拟合产生新的 run_id，绝不覆盖旧目录。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import sys
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import engine
from contract import json_default

plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DISCLAIMER = ("本工具为本地运行的 GLM 费率分析工作台，不是费率执行系统，"
              "不做合规判定，也不生成可直接提交的申报材料。")


def environment() -> dict:
    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def make_figures(res: engine.ProjectResult, outdir: Path) -> list[str]:
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    m = res.metrics
    paths = []

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].plot(m["lorenz_x"], m["lorenz_y"], label=f"Gini={m['gini_fs']:.3f}")
    ax[0, 0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0, 0].set(xlabel="累积暴露占比", ylabel="累积损失占比", title="有序 Lorenz 曲线")
    ax[0, 0].legend(fontsize=8)

    lift = m["lift_table"]
    ax[0, 1].plot(lift["quantile"], lift["lift"], "o-")
    ax[0, 1].axhline(1, color="k", ls="--", lw=0.8)
    ax[0, 1].set(xlabel="预测风险分位", ylabel="lift", title="分位 lift")

    r = engine.deviance_residuals(res.freq.y, res.freq.mu, 1.0)
    ax[1, 0].scatter(res.freq.mu, r, s=3, alpha=0.25)
    ax[1, 0].set(xlabel="拟合赔案数", ylabel="deviance 残差", title="频率模型残差诊断")

    g = res.p_grid
    ax[1, 1].plot(g["p"], g["test_deviance"], "o-", color="gray", label="deviance（跨 p 不可比，仅示意）")
    ax[1, 1].axvline(res.p, color="r", ls="--", label=f"当前 p={res.p}")
    ax[1, 1].set(xlabel="Tweedie p", ylabel="样本外 deviance", title="p 网格敏感性")
    ax[1, 1].legend(fontsize=8)
    fig.suptitle("口径提示：跨 p 的 deviance 不在同一尺度，仅同一 p 下可比较", fontsize=9, color="gray")
    fig.tight_layout()
    p1 = figdir / "diagnostics.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    paths.append(str(p1))

    fig, ax = plt.subplots(figsize=(9, 4))
    t = res.rating_table
    for c in t.factor.unique():
        sub = t[t.factor == c]
        ax.plot(sub.level.astype(str), sub.relativity, "o-", label=c)
    ax.axhline(1, color="k", ls="--", lw=0.8)
    ax.set(ylabel="exp(β) 相对度", title="费率因子相对度（基准水平=1.0）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = figdir / "relativities.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    paths.append(str(p2))
    return paths


def write_snapshot(res: engine.ProjectResult, config: dict, fingerprint: dict,
                   ledger: pd.DataFrame, warnings: list[str],
                   root: Path, run_id: str) -> Path:
    outdir = root / f"project_{run_id}"
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True)

    cfg = dict(config)
    cfg["_run_id"] = run_id
    cfg["_disclaimer"] = DISCLAIMER
    (outdir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
    (outdir / "data_fingerprint.json").write_text(
        json.dumps(fingerprint, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
    (outdir / "environment.json").write_text(
        json.dumps(environment(), ensure_ascii=False, indent=2), encoding="utf-8")
    ledger.to_csv(outdir / "filter_ledger.csv", index=False)

    res.freq.summary().to_csv(outdir / "coefficients_frequency.csv", index=False, float_format="%.8f")
    res.sev.summary().to_csv(outdir / "coefficients_severity.csv", index=False, float_format="%.8f")
    res.tweedie.summary().to_csv(outdir / "coefficients_tweedie.csv", index=False, float_format="%.8f")
    res.rating_table.to_csv(outdir / "rating_table.csv", index=False, float_format="%.8f")
    res.p_grid.to_csv(outdir / "p_grid.csv", index=False, float_format="%.8f")

    metric_out = {k: v for k, v in res.metrics.items()
                  if k not in ("lift_table", "lorenz_x", "lorenz_y")}
    (outdir / "metrics.json").write_text(
        json.dumps(metric_out, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")

    fig_paths = make_figures(res, outdir)
    report = build_report(res, config, fingerprint, warnings)
    (outdir / "report.md").write_text(report, encoding="utf-8")
    (outdir / "run.log").write_text(
        "\n".join([f"run_id={run_id}", f"converged={res.metrics['converged']}",
                   f"iter={res.metrics['iter']}", "engine=numpy_irls",
                   f"split={res.split}"] + [f"WARN: {w}" for w in warnings]) + "\n",
        encoding="utf-8")

    # 哈希清单（不含 manifest 自身）
    lines = []
    for f in sorted(outdir.rglob("*")):
        if f.is_file() and f.name != "manifest.sha256":
            lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(outdir)}")
    (outdir / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    res.fig_paths = fig_paths
    return outdir


def build_report(res: engine.ProjectResult, config: dict,
                 fingerprint: dict, warnings: list[str]) -> str:
    m = res.metrics
    cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False,
                                        default=json_default).encode()).hexdigest()[:8]
    lines = [
        "# GLM 费率分析运行摘要", "", f"> 配置短哈希 `{cfg_hash}` ｜ 运行口径：随机行切分（seed={res.split['seed']}）", "",
        f"> {DISCLAIMER}", "",
        "## 1. 数据与切分", "",
        f"- 原始 {fingerprint.get('n_raw')} 行 / 建模 {fingerprint.get('n_kept')} 行；"
        f"零赔款占比 {fingerprint.get('zero_claim_share', 0):.2%}",
        f"- 训练 {m['n_train']} 行 / 留出 {m['n_test']} 行；观测纯保费 "
        f"{fingerprint.get('observed_pure_premium', 0):.2f} 元/暴露单位",
        "- 随机切分估计的是同一时期内的样本外表现，不能回答跨年度稳定性、通胀影响与组合迁移问题。",
        "", "## 2. 模型与收敛", "",
        f"- 频率 Poisson：deviance={m['freq_deviance']:.1f}，phi={m['freq_phi']:.4f}，D²={m['freq_d2']:.4f}",
        f"- 强度 Gamma：deviance={m['sev_deviance']:.1f}，phi={m['sev_phi']:.4f}，D²={m['sev_d2']:.4f}",
        f"- Tweedie（p={m['tweedie_p']}）：deviance={m['tweedie_deviance']:.1f}，phi={m['tweedie_phi']:.4f}",
        f"- 收敛={m['converged']}；迭代={m['iter']}",
        "", "## 3. 样本外评价", "",
        f"- Gini：双模型 {m['gini_fs']:.4f}，Tweedie {m['gini_tw']:.4f}",
        f"- 标定比（预测/实际）：双模型 {m['calibration_fs']:.4f}，Tweedie {m['calibration_tw']:.4f}",
        f"- 分位 lift：最高 {m['lift_top']:.3f}，最低 {m['lift_bottom']:.3f}；"
        f"明显反转 {m['lift_reversals']} 次",
        f"- 费率表重建预测最大相对误差 {m['rebuild_max_rel_error']:.2e}（应≈0）",
        "", "## 4. 口径约束（固定声明）", "",
        "1. 不同 p（含 Poisson/Gamma/Tweedie）的 deviance 不在同一尺度，仅同一 p 下可比较。",
        "2. p 网格用于观察 p 敏感性，不构成跨家族模型优劣排名；严格选 p 需 profile likelihood / CV 似然。",
        "3. 恒定 phi 是业务假设，需看残差 vs 拟合值与各因子；"
        f"本次频率模型离散度诊断 flag={m['phi_diag_freq'].get('flag')}。",
        "4. Bonus-Malus、历史赔款等后验变量不得混入先验定价协变量。",
        "5. 本工具不做合规判定；公平审计、GAM 投影、boosting 挑战者、时间切分均未在 MVP 内实现。",
        "", "## 5. 警告", "",
    ]
    lines += [f"- {w}" for w in (warnings or ["无"])]
    lines += ["", "## 6. 产物", "",
              "`config.json` / `data_fingerprint.json` / `environment.json` / `filter_ledger.csv` / "
              "`coefficients_*.csv` / `rating_table.csv` / `p_grid.csv` / `metrics.json` / "
              "`figures/*.png` / `report.md` / `run.log` / `manifest.sha256`"]
    return "\n".join(lines) + "\n"


def zipdir(outdir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(outdir.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(outdir.parent))
    return buf.getvalue()


def verify_manifest(outdir: Path) -> tuple[bool, str]:
    mf = outdir / "manifest.sha256"
    if not mf.exists():
        return False, "manifest 缺失"
    for line in mf.read_text(encoding="utf-8").strip().splitlines():
        h, rel = line.split("  ", 1)
        f = outdir / rel
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != h:
            return False, f"校验失败: {rel}"
    return True, "全部文件哈希一致"
