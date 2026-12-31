"""
app_test.py —— UI 层回归测试（streamlit.testing.v1.AppTest，无需浏览器）

    python3 app_test.py

覆盖：六个页面渲染无异常、关键口径文案存在、按钮禁用态、拟合/导出交互。
"""
from __future__ import annotations

import os
import sys

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.abspath(__file__))


def probe(page: str, timeout: int = 180) -> AppTest:
    os.environ["MVP_UI_PAGE"] = page
    at = AppTest.from_file(os.path.join(ROOT, "ui_probe.py"), default_timeout=timeout)
    at.run()
    return at


def btn(at: AppTest, label: str):
    for b in at.button:
        if b.label == label:
            return b
    return None


def main():
    rows = []

    def check(name, ok, detail=""):
        rows.append((name, "PASS" if ok else "FAIL", detail))
        print(f"{'PASS' if ok else 'FAIL'} {name}  {detail}")

    # --- 数据接入页：默认状态 + 载入 + 契约校验 ---
    at = probe("data")
    check("首页渲染无异常", not at.exception, str([e.value for e in at.exception]))
    check("展示字段契约说明", any("最小字段契约" in x.value for x in at.info))
    b = btn(at, "载入演示数据")
    check("载入按钮存在", b is not None)
    b.click().run()
    check("载入后无异常", not at.exception, str([e.value for e in at.exception]))
    b = btn(at, "执行契约校验")
    check("契约校验按钮存在", b is not None)
    b.click().run()
    check("契约通过后有成功提示", any("契约通过" in s.value for s in at.success),
          str([s.value[:50] for s in at.success]))
    check("过滤台账可见", any("过滤台账" in h.value for h in at.subheader))

    # --- 口径确认页 ---
    at = probe("spec")
    check("口径页渲染无异常", not at.exception, str([e.value for e in at.exception]))
    check("后验变量警告落地", any("后验变量提醒" in e.value for e in at.error))
    check("非法组合禁用态", any(b.disabled for b in at.button),
          f"buttons={[(b.label, b.disabled) for b in at.button]}")
    check("随机切分口径文案", any("随机切分只回答有限问题" in w.value for w in at.warning))
    b = btn(at, "✅ 确认口径并锁定")
    if b:
        b.click().run()
    check("确认口径可点击且成功", any("口径已锁定" in s.value for s in at.success))

    # --- 拟合页 ---
    at = probe("fit")
    check("拟合页渲染无异常", not at.exception, str([e.value for e in at.exception]))
    b = btn(at, "🚀 运行拟合（三族 GLM）")
    check("拟合按钮可用（前置条件已满足）", b is not None and not b.disabled)
    if b:
        b.click().run()
    check("拟合后无异常", not at.exception, str([e.value for e in at.exception]))
    check("产出收敛指标", any(m.label == "收敛" for m in at.metric),
          f"metrics={[m.label for m in at.metric]}")

    # --- 诊断页 ---
    at = probe("diag")
    check("诊断页渲染无异常", not at.exception, str([e.value for e in at.exception]))
    check("跨 p deviance 不可比提示", any("跨 p 的 deviance 不可直接比较" in e.value for e in at.error))
    check("Gini/标定指标", any(m.label.startswith("Gini") for m in at.metric))

    # --- 导出页 ---
    at = probe("export")
    check("导出页渲染无异常", not at.exception, str([e.value for e in at.exception]))
    b = btn(at, "📦 生成快照并打包")
    if b:
        b.click().run()
    check("快照生成成功", any("manifest 校验" in s.value for s in at.success),
          str([s.value[:60] for s in at.success]))
    check("ZIP 下载按钮出现", len(at.get("download_button")) > 0 or
          any("下载完整快照 ZIP" in str(x) for x in at.get("button") + at.get("markdown")),
          "")

    # --- 口径说明页 ---
    at = probe("notes")
    check("说明页渲染无异常", not at.exception, str([e.value for e in at.exception]))
    check("产品边界声明", any("不做合规判定" in e.value for e in at.error))

    n_fail = sum(1 for _, r, _ in rows if r == "FAIL")
    summary = f"合计 {len(rows)-n_fail}/{len(rows)} 通过"
    print(f"\n{summary}")
    out = os.path.join(ROOT, "selftest_out", "app_test_report.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(f"{r:4s} {n}  {d}" for n, r, d in rows) + "\n\n" + summary + "\n")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
