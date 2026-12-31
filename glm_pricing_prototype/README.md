# 非寿险费率厘定 GLM 小型原型（Python）

与《非寿险费率厘定GLM研究报告.md》配套的可运行实现。目标不是复刻生产系统，
而是把**频率-强度双模型基线**与 **Tweedie 纯保费单模型**两条路径跑通，并证明
"口径正确 + 能还原已知费率因子 + 与第三方实现数值一致"。

## 快速开始

```bash
python3 run_demo.py --n 30000 --outdir outputs
```

依赖：`numpy`、`pandas`、`scipy`、`matplotlib`，数值对照环节可选 `scikit-learn`。
核心 IRLS 不依赖 `statsmodels` / `sklearn`，可单独使用。

## 文件

| 文件 | 作用 |
|---|---|
| `glm_pricing.py` | Tweedie-GLM 核心：unit deviance、IRLS、系数标准误、双模型/Tweedie 封装、Gini/lift |
| `simulate_data.py` | 已知真实费率因子的组合模拟、显式基准水平编码、数据字典 |
| `run_demo.py` | 一键：模拟 → 拟合 → 因子还原 → 样本外验证 → 数值对照 → 纯度测试 → p 敏感性 → 出图 |
| `outputs/` | 验收报告、系数与相对度、费率表、lift、纯度测试、p 敏感性、数据字典、诊断图 |

## 模型与公式

指数散布族 `Var(Y_i)=φ·μ_i^p/ω_i`，log link `η_i=x_i'β+offset_i=log μ_i`。

**IRLS**（`dμ/dη=μ`）：

```
W_i = ω_i · μ_i^(2-p)
z_i = x_i'β + (y_i-μ_i)/μ_i
β  <- (X'WX + λI)^(-1) X'Wz       # λ=1e-10 仅防奇异，配合半步回退
```

**单位偏差**（`D = Σ ω_i d(y_i,μ_i)`）：

```
p=1   : 2[y log(y/μ) - (y-μ)]
p=2   : 2[y/μ - 1 - log(y/μ)]
1<p<2 : 2[y^(2-p)/((1-p)(2-p)) - y·μ^(1-p)/(1-p) + μ^(2-p)/(2-p)]
```

**尺度与推断**：`φ̂ = Pearson χ²/(n-k)`，`cov(β̂)=φ̂ (X'WX)^(-1)`，正态近似 z 检验。

### 四种口径（不可互换）

| 模型 | 响应 | offset | 权重 ω | 样本 |
|---|---|---|---|---|
| Poisson 频率 | `claim_count` | `log(exposure)` | 1 | 全量 |
| Poisson 频率（等价写法） | `claim_count/exposure` | 无 | `exposure` | 全量 |
| Gamma 强度 | `total_loss/claim_count` | 无 | `claim_count` | 仅 `N>0` |
| Tweedie 纯保费 | `total_loss` | `log(exposure)` | 1 | 全量 |

Tweedie 亦可写成 `y=total_loss/exposure`、`ω=exposure^(2-p)`、无 offset；本实现选前者
（数值更稳），并刻意避免"`S/e` 再乘 offset"的重复缩放。类别用 `pd.Categorical` 显式
指定基准水平（region=A、vehicle=sedan、age_band=25-34），截距列显式加入设计矩阵。

## 模拟数据的真实结构

```
e_i ~ U(0.1,1.0)
λ_i = 0.12 · Π TRUE_FREQ[factor]            # 每车年频率
N_i ~ Poisson(λ_i e_i)
μ_i = 6000 · Π TRUE_SEV[factor]              # 案均赔款
C_ik ~ Gamma(shape=2.0, scale=μ_i/2.0),  S_i = Σ C_ik
```

部分因子方向与频率相反（18-24 高频低损、C 区低频高损），用于展示单模型局限；
`region` 与 `age_band` 的生成分布相关，用于"纯度测试"（单因素表 vs 多变量 GLM）。
理论 Tweedie 幂参数 `p=(α+2)/(α+1)=4/3`，理论 Gamma `φ=1/α=0.5`。

## 验收项

1. IRLS 收敛；
2. 频率/强度 `exp(β̂)` 还原真实相对度，逐因子 MAPE < 8%；
3. `φ̂` 频率≈1、强度≈0.5；
4. 与 `sklearn` 的 `PoissonRegressor` / `GammaRegressor`（`alpha=0`）系数最大绝对差 < 1e-3；
5. 样本外总预测损失/总实际损失落在 0.95~1.05；
6. Gini、分位 lift 单调性、有序 Lorenz 曲线；
7. 纯度测试：相关因子下多元 GLM 相对度更接近真实值；
8. p 网格敏感性：观察相对度误差、Gini、标定比随 p 的稳定性。

> deviance 的量纲随 p 变化，**跨 p 的 deviance 数值不可直接比较**；严格选 p 需要
> profile likelihood（Dunn & Smyth 2005 的 Tweedie 密度级数）或 CV deviance。
> 本原型不宣称选出最优 p，只做敏感性与结构局限的演示。

## 换成真实数据

准备与 `simulate()` 同列名的 DataFrame：`exposure`、类别因子、`claim_count`、
`total_loss`。然后：

```python
from glm_pricing import FrequencySeverityModel, PurePremiumTweedie
from simulate_data import build_design, LEVELS, CAT_COLS  # 按需改 LEVELS 与基准水平

fs = FrequencySeverityModel(build_design).fit(train_df)
tariff = fs.predict(new_business_df)          # freq / sev / pure_premium
tw = PurePremiumTweedie(p=1.5, build_design=build_design).fit(train_df)
```

务必先统一暴露口径（车年/保单年）、剔除或截断极端赔款、检查类别稀疏水平，
并按时间/地区/保单分组切分训练测试集，而不是随机切分。

## 已知局限

- 随机切分仅适用于无时间结构的模拟数据；
- Tweedie 恒定 `φ` 的假设被"强度随因子变化"的生成结构打破，单模型仅作对照基线；
- 未实现负二项/过离散、GAM 分箱、正则化、随机效应与信度调整、公平性审查；
- 未做大案截断、限额与通胀调整，真实业务需另行处理。

方法与文献详见配套研究报告。
