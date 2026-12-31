# GLM 费率分析工作台 · MVP

本地运行的非寿险费率厘定分析工作台。精算师上传保单级 CSV，显式确认字段口径与基准水平，
一次跑通 **Poisson 频率 + Gamma 强度 + Tweedie 纯保费** 三族 GLM，拿到系数表、费率表、
诊断图与可复现的运行快照。

> 本工具是分析工作台，不是费率执行系统，**不做合规判定**，也不生成可直接提交的申报材料。

## 快速开始

```bash
pip install -r requirements.txt
streamlit run app.py          # 或 ./run.sh
# Docker: docker build -t glm-mvp . && docker run -p 8501:8501 glm-mvp
```

打开 `http://localhost:8501`。无 CSV 时选「内置演示数据」，30 秒可走完全流程。
也可用 `example_policy.csv`（12,000 行）体验上传。

## 六步工作流

| 页面 | 做什么 | 关键防呆 |
|---|---|---|
| 1 数据接入 | 载入/上传、字段角色映射、契约校验 | 缺列/负值硬失败；过滤台账守恒；后验字段与无日期字段提示 |
| 2 口径确认 | 选因子、**亲自确认基准水平**、选口径预设、设 p/种子 | 非法 offset+权重组合按钮永久禁用；后验变量排除出候选因子 |
| 3 拟合与系数 | 三族 IRLS 拟合、系数/SE/CI/exp(β) | 未确认口径时拟合按钮禁用；收敛与迭代次数可见 |
| 4 诊断与评价 | Gini/Lorenz、分位 lift、phi 诊断、p 网格、sklearn 对照 | 跨 p deviance 固定置灰提示；标定偏离告警 |
| 5 费率表与导出 | 相对度表、rebase、快照 ZIP | rebase 自动验证"每单保费不变"；快照含哈希清单 |
| 6 口径说明 | 五条约束、不做清单、路线图配图 | 产品边界固定声明 |

## 架构（六层，依赖单向向下）

```
展示层 app.py (Streamlit 多页，零计算)
   ↓
应用层：步骤状态机 + 警告总线
   ↓
评价层 engine.py：deviance/D²/Gini/lift/phi 诊断
   ↓
模型层 engine.py：纯 NumPy IRLS（Poisson/Gamma/Tweedie）
   ↓
口径层 engine.py：treatment 编码、基准水平、offset/权重四组合
   ↓
数据层 contract.py：CSV、类型推断、行过滤台账、指纹
   ↘ 导出层 snapshot.py：project 目录、图、报告、manifest
```

`engine.py` / `contract.py` / `snapshot.py` **零 Streamlit 依赖**。`engine.fit_project(config, df)`
是不变契约入口，`cli.py` 与未来的 FastAPI 共用它。

## 口径约束（已做成运行时行为，不只在文档里）

1. **跨 p 的 deviance 不可比**：诊断页与 p 网格固定提示，导出 `p_grid.csv` 带
   `deviance_comparable_across_p=False`；仅 Gini、标定比、分位 lift 作跨模型可比指标。
2. **随机切分只回答有限问题**：固定文案；无事故年/承保年字段时提示"无法做时间验证"。
3. **后验变量不得混入先验协变量**：口径页关键词扫描 + 硬性排除 + 显式警告
   （勾选"附带一个后验字段"可看到 `ncd_level` 被拦下）。
4. **恒定 phi 需诊断**：按拟合值分组的 Pearson 残差截尾均值趋势检验，超阈值告警；
   Poisson 用完整均值避免零点质量误报。
5. **offset/权重四组合防呆**：三张合法预设卡片锁定组合；非法组合禁用并说明原因。

四种口径预设（不可互换）：

| 目标 | 响应 | offset | 权重 | 样本 |
|---|---|---|---|---|
| 频率 Poisson | `claim_count` | `log(exposure)` | 无 | 全部 |
| 强度 Gamma | `total_loss/claim_count` | 无 | `claim_count` | 仅 N>0 |
| 纯保费 Tweedie | `total_loss` | `log(exposure)` | 无 | 全部 |
| （非法） | `claim_count/exposure` | `log(exposure)` | `exposure` | — |

## 运行快照

一次成功拟合 = 一个 `runs/project_<hash>_<datafp>/` 目录，config 冻结，新配置产生新 run_id：

```
config.json  data_fingerprint.json  environment.json  filter_ledger.csv
coefficients_{frequency,severity,tweedie}.csv  rating_table.csv  p_grid.csv
metrics.json  figures/{diagnostics,relativities}.png  report.md  run.log
manifest.sha256
```

可在 UI 一键下载 ZIP；也可用 CLI 无界面重跑：

```bash
python3 cli.py --config runs/project_x/config.json --data example_policy.csv --out runs/replay
```

CLI 会打印与原快照的系数最大差（应 < 1e-6）。

## 验收

```bash
python3 selftest.py    # 引擎/产物：26 项（T 能跑通 / C 口径正确 / R 可复现）
python3 app_test.py    # UI 全流程：24 项（AppTest 无浏览器）
```

两类结果写入 `selftest_out/`。C 类为阻断级，任一失败即非零退出码。
关键数值：三族 IRLS 均 5 步收敛；与 sklearn 同口径系数最大差 4.9e-6；
费率表重建误差 1.5e-15；rebase 保费不变性 2.6e-16；同 config 重跑系数差 < 1e-6。

## 明确不做（MVP Out of Scope）

报价/费率执行 API、保单管理与核心系统对接、价格优化与需求弹性、自动因子选择与自动分箱、
GLMM/多维信度、多人与权限、云端部署与账号体系、自动上线与漂移重训、PDF/Word 申报文档。

第二轮研究中的时间切分、GAM 分箱投影、boosting 挑战者、公平审计、共形区间**整体推迟到
第二版**：理由是验证成本而非实现成本（详见产品化研究报告）。

## 文件

| 文件 | 作用 |
|---|---|
| `app.py` | Streamlit 六页 UI 与状态机 |
| `engine.py` | IRLS、口径层、评价层、`fit_project` 不变契约 |
| `contract.py` | 字段契约、过滤台账、数据指纹、后验字段扫描 |
| `snapshot.py` | 快照、诊断图、摘要报告、哈希清单 |
| `sample_data.py` / `example_policy.csv` | 内置演示数据 |
| `cli.py` | 无 UI 一键重跑 |
| `selftest.py` / `app_test.py` / `ui_probe.py` | 自动化验收 |
| `figures/` | 产品化研究报告的 3 张配图 |

方法、文献、PRD、竞品功能矩阵与路线图见配套的三份研究报告。
