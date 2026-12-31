# GLM 费率分析运行摘要

> 配置短哈希 `2ca8f931` ｜ 运行口径：随机行切分（seed=42）

> 本工具为本地运行的 GLM 费率分析工作台，不是费率执行系统，不做合规判定，也不生成可直接提交的申报材料。

## 1. 数据与切分

- 原始 12000 行 / 建模 12000 行；零赔款占比 92.07%
- 训练 8356 行 / 留出 3644 行；观测纯保费 1148.65 元/暴露单位
- 随机切分估计的是同一时期内的样本外表现，不能回答跨年度稳定性、通胀影响与组合迁移问题。

## 2. 模型与收敛

- 频率 Poisson：deviance=3434.1，phi=1.0497，D²=0.0841
- 强度 Gamma：deviance=331.0，phi=0.4239，D²=0.0359
- Tweedie（p=1.5）：deviance=1163867.4，phi=496.4014
- 收敛=True；迭代={'freq': 5, 'sev': 5, 'tweedie': 5}

## 3. 样本外评价

- Gini：双模型 0.2086，Tweedie 0.2101
- 标定比（预测/实际）：双模型 1.2125，Tweedie 1.2210
- 分位 lift：最高 1.809，最低 0.565；明显反转 3 次
- 费率表重建预测最大相对误差 1.51e-15（应≈0）

## 4. 口径约束（固定声明）

1. 不同 p（含 Poisson/Gamma/Tweedie）的 deviance 不在同一尺度，仅同一 p 下可比较。
2. p 网格用于观察 p 敏感性，不构成跨家族模型优劣排名；严格选 p 需 profile likelihood / CV 似然。
3. 恒定 phi 是业务假设，需看残差 vs 拟合值与各因子；本次频率模型离散度诊断 flag=False。
4. Bonus-Malus、历史赔款等后验变量不得混入先验定价协变量。
5. 本工具不做合规判定；公平审计、GAM 投影、boosting 挑战者、时间切分均未在 MVP 内实现。

## 5. 警告

- 疑似后验（经验评级）字段：ncd_level；这些字段不得作为先验定价协变量混入候选因子。
- 本数据无时间字段，无法做时间验证；若用于申报论证，请补充按事故年/承保年的数据。

## 6. 产物

`config.json` / `data_fingerprint.json` / `environment.json` / `filter_ledger.csv` / `coefficients_*.csv` / `rating_table.csv` / `p_grid.csv` / `metrics.json` / `figures/*.png` / `report.md` / `run.log` / `manifest.sha256`
