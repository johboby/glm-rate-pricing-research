"""
cli.py —— 无 UI 一键重跑（迁移 FastAPI 时与 HTTP 共用同一 fit_project 契约）

    python3 cli.py --config runs/project_x/config.json --data policy.csv --out runs/replay

从快照的 config.json 读取口径，重新拟合并生成新快照；打印与旧快照的系数差异。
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
import snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="快照中的 config.json")
    ap.add_argument("--data", required=True, help="原始保单级 CSV")
    ap.add_argument("--out", default="runs", help="新快照输出根目录")
    ap.add_argument("--run-id", default="cli_replay")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    df = pd.read_csv(args.data)
    roles = {k: k for k in contract.REQUIRED}
    roles["policy_id"] = "policy_id" if "policy_id" in df.columns else None
    cr = contract.validate(df, roles)
    if not cr.ok:
        print("契约校验失败：" + "；".join(cr.errors))
        return 1
    res = engine.fit_project(cfg, cr.df)
    outdir = snapshot.write_snapshot(res, cfg, cr.fingerprint, cr.ledger,
                                     cr.warnings, Path(args.out), args.run_id)
    ok, msg = snapshot.verify_manifest(outdir)

    old = Path(args.config).parent / "coefficients_frequency.csv"
    diff = None
    if old.exists():
        a = pd.read_csv(old)["beta"].to_numpy()
        b = res.freq.summary()["beta"].to_numpy()
        diff = float(np.max(np.abs(a - b))) if len(a) == len(b) else float("nan")
    print(f"重跑完成：{outdir}")
    print(f"manifest: {msg}")
    print(f"收敛={res.metrics['converged']} 迭代={res.metrics['iter']}")
    print(f"与原快照频率系数最大差={diff}")
    print(f"Gini={res.metrics['gini_fs']:.4f} 标定比={res.metrics['calibration_fs']:.4f}")
    if not ok:
        return 1
    if diff is not None and not np.isnan(diff) and diff > 1e-6:
        print("警告：系数差异超过 1e-6，请检查数据版本或 config 是否一致")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
