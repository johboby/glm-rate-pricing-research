# 非寿险（财产与意外险）费率厘定中的 GLM：频率-强度拆分模型与 Tweedie 纯保费模型研究报告

## 摘要：双模型仍是费率厘定的基准，Tweedie 的价值在于简化部署而非替代拆解

非寿险定价的核心对象不是“赔多少”，而是**单位暴露的期望损失**，即纯保费。GLM 之所以成为行业基准工具，是因为它把非正态的赔款数据、对数联结的乘法费率结构以及暴露量校正纳入同一个可解释框架。Nelder & Wedderburn (1972) 确立了“随机成分—系统成分—联结函数”的三部结构，方差函数为 $V(\mu)$，从而把正态分布、Poisson、Gamma 等模型统一进 IRLS 算法。[1]

在实务中，纯保费有两条主流建模路径：

- **频率-强度拆分模型**：Poisson（或负二项）频率模型与 Gamma（或逆高斯）强度模型相乘；
- **Tweedie 复合泊松-伽马单模型**：直接对总赔款建模。当幂参数 $1<p<2$ 时，Tweedie 分布包含 $Y=0$ 的点质量与正半轴的连续密度，能够直接表达“不出险与出险损失”的混合结构。[3][8]

两条路径不是简单的替代关系。双模型天然对应费率表、核保分析和“为什么贵”的业务解释；Tweedie 单模型则具有部署简单、训练目标直接、能够使用全量样本等优势。但普通 Tweedie GLM 隐含频率与强度同向变动，单一 $p$ 与 $\phi$ 会强制两者按固定比例联动。因此，若风险因子对频率与强度存在相反影响，双模型仍是更稳妥的基准。[7][10]

对小型 Python 原型，最重要的不是追求“完整机器学习流程”，而是先保证统计口径正确：频率模型使用 `offset=log(exposure)`；强度模型仅在理赔样本上拟合，并以赔案数为权重；Tweedie 模型以总赔款为响应、暴露为权重或等效的 offset。实现 IRLS 时应优先在 $\eta$ 尺度更新，使用 `log1p`、`expm1`、对数空间求幂以及数值稳定的 Tweedie 偏差。通过模拟已知费率因子，检验原型能否还原真实相对度，是比单纯查看收敛率更有效的验收方法。

## 1. 定价目标是单位暴露纯保费，模型选择首先是业务口径选择

**非寿险定价中的响应变量具有混合型、右偏和暴露异质三重特征。模型选择的第一原则不是拟合优度，而是先明确响应口径、暴露单位及其与频率、强度的关系。**

设保单 $i$ 的暴露为 $e_i>0$，观察期内赔案数为 $N_i$，总赔款为 $S_i=\sum_{k=1}^{N_i}C_{ik}$。当 $N_i=0$ 时约定 $S_i=0$。纯保费定义为：

$$
\mathrm{PP}_i=E[S_i\mid x_i,e_i]/e_i.
$$

若频率与强度在给定协变量后条件独立，则可分解为：

$$
\mathrm{PP}_i=E[N_i\mid x_i,e_i]/e_i\cdot E[C\mid x_i,N_i>0].
$$

CAS Monograph 5 将 claim frequency、claim severity、pure premium 和 loss ratio 列为 P&C 定价的四类典型目标，并指出 log-link GLM 的乘法结构最便于转化为费率表。[10]

这意味着，建模前必须先回答三个问题：响应究竟是赔案数、赔款总额，还是二者的比值；暴露量究竟是车年、保单年、工资额还是保额；模型输出要服务于预测、费率申报，还是作为业务解释工具。它们不能互换，也不能在模型训练后通过简单缩放补救。

**GLM 的稳定之处在于把分布假设与线性预测分离。**

Nelder & Wedderburn 的指数散布形式可写为：

$$
f(y;\theta,\phi)=\exp\left\{\frac{y\theta-b(\theta)}{\phi/\omega}+c(y,\phi,\omega)\right\},
$$

其中 $\mu=E[Y]=b'(\theta)$，$\mathrm{Var}(Y)=\phi V(\mu)/\omega$。GLM 由三部分构成：

1. 随机成分，指定分布和方差函数 $V(\mu)$；
2. 系统成分，指定线性预测 $\eta=x^\top\beta$；
3. 联结函数，满足 $g(\mu)=\eta$。[1][9]

频率、强度与总损失对应的常用设定如下。

| 建模对象 | 典型分布 | 方差函数 | 常用联结 | 核心口径 |
|---|---|---|---|---|
| 赔案数 | Poisson | $V(\mu)=\mu$ | log | 需要暴露量 offset |
| 平均单次赔款 | Gamma | $V(\mu)=\mu^2$ | log | 仅在赔案数大于零的样本上拟合 |
| 总损失或纯保费 | Tweedie，$1<p<2$ | $V(\mu)=\mu^p$ | log | 可直接使用包含零赔款的样本 |

```mermaid
flowchart LR
    E[暴露 e、费率因子 x] --> F[Poisson 频率\nlog μ=η+log e]
    E --> S[Gamma 强度\nlog μ=η]
    F --> P[PP = f × s]
    S --> P
    E --> T[Tweedie 纯保费\nlog μ=η+log e]
    T --> R[费率相对度与费率表]
    P --> R
```

*图 1：双模型与 Tweedie 单模型的建模路径。图中格式在本环境无法渲染时，请以章节内公式为准；实现口径来自 CAS Monograph 5 与 Jørgensen/de Souza、Smyth/Jørgensen 文献。*

本报告将“经典共识”与“较新研究”明确区分。经典共识包括：Poisson-log 频率、Gamma-log 强度、Tweedie $1<p<2$ 复合泊松-伽马、log-link 对应乘法费率结构、暴露量 offset 与权重口径。较新方向则包括双 GLM 的离散度建模、GAM 分箱、梯度提升、频率-强度相关性和正则化。后者不应被表述为已取代经典 GLM。

## 2. Tweedie 的数学基础稳定，但参数可辨识性与尾部假设仍有边界

**Tweedie 模型的理论优势来自幂方差函数与复合泊松-伽马表示，但这些性质并不意味着 $p$、$\phi$ 与尾部行为可以被数据无条件识别。模型是否适合纯保费建模，仍取决于样本量、零赔款比例和大案处理口径。**

### 2.1 GLM 的三部结构把分布选择转化为方差函数与联结函数选择

**GLM 的关键不是把响应变量简单取对数，而是对联均值建模。暴露量通过 offset 改变期望，而不是被当作普通协变量估计系数。**

指数族的标准形式为：

$$
f(y_i;\theta_i,\phi)=\exp\left\{\frac{y_i\theta_i-b(\theta_i)}{a_i(\phi)}+c(y_i,\phi)\right\}.
$$

由 $E[Y_i]=b'(\theta_i)=\mu_i$ 与 $\mathrm{Var}(Y_i)=b''(\theta_i)a_i(\phi)=\phi V(\mu_i)/\omega_i$ 可导出常见分布。

| 模型 | 典型方差设定 | 常用联结 | 定价角色 |
|---|---:|---|---|
| Poisson | $\mathrm{Var}(Y)=\mu$ | log | 赔案数或频率 |
| Gamma | $\mathrm{Var}(Y)=\phi\mu^2$ | log | 正赔款强度 |
| 逆高斯 | $V(\mu)=\mu^3$ | log | 重尾强度候选 |

联结函数 $g(\mu_i)=\eta_i=x_i^\top\beta$ 只作用于均值。因此，“loglink GLM”与“对响应取对数后做线性回归”是两种模型，不能混用。[1][9]

**暴露量进入模型的位置由响应口径决定。**

- 若响应为赔案数 $N_i$，采用 Poisson-log，则：

  $$
  \log E[N_i]=\eta_i+\log e_i.
  $$

  此时 $\log e_i$ 是 offset，系数固定为 1，不参与估计。

- 若响应为频率 $N_i/e_i$，则模型不写 offset，而通常以 $e_i$ 作为权重，以降低低暴露记录对方差估计的影响。

CAS 指出，这两种写法在 Poisson 或过 dispersedd Poisson 设定下对预测和相对度等价，但对负二项未必等价。[10] 因此，如果数据存在明显过离散并改用负二项，不能继续假定“频率加权”与“赔数 offset”完全等价。

### 2.2 Tweedie 同时表达零赔款点质量与正赔款连续密度

**$1<p<2$ 的 Tweedie 分布是纯保费建模的核心区间，因为它同时具备零点质量和正半轴连续密度。但它把频率与强度压缩进同一个均值方程，解释力也随之下降。**

Tweedie 族是满足 $V(\mu)=\mu^p$ 的指数散布模型。$p=0,1,2,3$ 分别对应正态、Poisson、Gamma 与逆高斯；当 $1<p<2$ 时，分布可表示为复合泊松-伽马：随机变量

$$
Y=\sum_{k=1}^{N}C_k,\qquad N\sim \mathrm{Poisson}(\lambda),\qquad C_k\stackrel{iid}{\sim}\Gamma(\alpha,\gamma)
$$

既有 $\Pr(Y=0)=e^{-\lambda}$ 的点质量，也在 $y>0$ 上具有连续密度。[3][7]

Tweedie 参数与复合泊松-伽马参数之间存在以下互换关系：

| 转换方向 | 关系式 |
|---|---|
| 由 Tweedie 参数求复合泊松-伽马参数 | $\displaystyle \lambda=\frac{\mu^{2-p}}{\phi(2-p)}$ |
|  | $\displaystyle \alpha=\frac{2-p}{p-1}$ |
|  | $\displaystyle \gamma=\phi(p-1)\mu^{p-1}$ |
| 由复合泊松-伽马参数求 Tweedie 参数 | $\displaystyle p=\frac{\alpha+2}{\alpha+1}$ |
|  | $\displaystyle \mu=\lambda\alpha\gamma$ |
|  | $\displaystyle \phi=\frac{\lambda^{1-p}(\alpha\gamma)^{2-p}}{2-p}$ |

上述参数化与 CAS、Jørgensen 讲义一致。[7][10]

由此可以得到一个重要判断：普通 Tweedie GLM 只给 $\mu_i$ 一个线性预测子，而 $\phi$ 和 $p$ 通常设为常数。它隐含同一因子对频率与强度的影响方向一致，并假设两者具有固定的相对比例。Smyth & Jørgensen (2002) 提出的 double GLM 进一步对离散度建模，缓解了这一限制，但并未消除单均值方程的结构约束。[7]

![Tweedie p 参数区间](figures/fig_tweedie_p.png)

*图 2：幂参数 $p$ 决定 Tweedie 的适用目标；$1<p<2$ 为复合泊松-伽马，适合同时含零赔款与正赔款的纯保费建模。数据来源：Jørgensen (1987)、Dunn & Smyth (2005)、Goldburd et al. (CAS Monograph 5)。*

### 2.3 文献演进已经从“能否建模”转向“如何放松单一均值结构”

**原始文献解决的是 Tweedie 能否纳入 GLM 框架，后续精算教材把它转化为费率工具，较新研究则集中处理频率-强度相关性和离散度异质性。研究重点已经不是 Tweedie 是否可用，而是其结构假设何时会失真。**

| 时期 | 文献与出处线索 | 对定价模型的贡献 | 本报告中的定位 |
|---|---|---|---|
| 1972 | Nelder & Wedderburn, *Generalized Linear Models*, JRSS-A | 统一指数族、联结函数与 IRLS | 理论起点 [1] |
| 1987 | Jørgensen, *Exponential Dispersion Models*, JRSS-B | 系统建立 EDM 与小离散渐近理论 | Tweedie 理论基础 |
| 1994 | Jørgensen & de Souza, *Fitting Tweedie’s Compound Poisson Model to Insurance Claims Data*, Scand. Actuarial J. | 将复合泊松-伽马直接用于风险保费 tariff | 纯保费建模起点 [7] |
| 2002 | Smyth & Jørgensen, *Fitting Tweedie’s Compound Poisson Model to Insurance Claims Data: Dispersion Modelling*, ASTIN Bulletin | 对 $\phi$ 建立第二 GLM | 处理离散度异质性 [7] |
| 2005 | Dunn & Smyth, *Series Evaluation of Tweedie Exponential Dispersion Model Densities*, Statistics and Computing | 级数与数值方法计算 Tweedie 密度 | 使完整似然与 $p$ 估计更可行 [3] |
| 2007 | Denuit et al., *Actuarial Modelling of Claim Counts*, Wiley | 赔案数、风险分类、BMS、信度 | 车险先验/后验定价教材 [11] |
| 2010 | Ohlsson & Johansson, *Non-Life Insurance Pricing with GLM*, Springer | 非寿险 GLM 定价标准流程 | 实务基准 [6] |
| 2010/2025修订 | Goldburd 等，CAS Monograph 5 | offset、权重、分布和费率方案 | 行业操作手册 [10] |
| 2018/2021 | Henckaerts 等，GAM/树模型/提升方法相关论文 | 数据驱动分箱、GAM 与 boosting 比较 | 较新扩展，不替代 GLM 基准 [12] |

## 3. GLM 的工程价值在于把费率口径转化为可复现的乘法结构

**GLM 在定价中的核心价值不是“模型更复杂”，而是能够同时处理暴露差异、多因子相关和费率表约束。频率模型、强度模型与 Tweedie 模型在结构上高度统一，差异主要来自响应口径和权重设置。**

### 3.1 双模型把风险差异拆为出险频率与赔款规模

**频率与强度应分别建模，原因不只是统计分布不同，更因为两者对应不同的业务行动。频率影响风控与核保，强度影响理赔、限额和巨灾安排。**

设 $x_i$ 为费率因子向量，频率模型设为：

$$
N_i\sim \mathrm{Pois}(\lambda_i e_i),\qquad \log\lambda_i=x_i^\top\beta^{(f)}.
$$

可改写为：

$$
\log E[N_i]=x_i^\top\beta^{(f)}+\log e_i.
$$

因此，实现时把 $\log e_i$ 作为 offset。若存在过离散，可采用 quasi-Poisson 或负二项；Denuit 等将 Poisson、混合 Poisson、零膨胀和 hurdle 模型放在风险分类背景下讨论。[11]

强度模型仅在 $N_i>0$ 的样本上拟合。令 $\bar C_i=S_i/N_i$，则：

$$
\bar C_i\sim\Gamma(\mu^{(s)}_i,\phi^{(s)}),\qquad \log\mu^{(s)}_i=x_i^\top\beta^{(s)}.
$$

Gamma 的对数似然为：

$$
\ell_i=\frac{1}{\phi}\left(-\frac{y_i}{\mu_i}-\log\mu_i\right)+c(y_i,\phi).
$$

当记录代表平均单次赔款时，以 $N_i$ 作为权重；如果每条记录本身已经是一条赔案，则无需再按赔案数加权。也就是说，“平均赔款加权重”与“逐赔款建模”是两种数据组织方式，不能在同一样本上重复加权。

最终得到：

$$
\widehat{\mathrm{PP}}_i=
\exp(x_i^\top\beta^{(f)})\cdot
\exp(x_i^\top\beta^{(s)}).
$$

由于两个模型均采用 log-link，总纯保费仍保持乘法形式：

$$
\widehat{\mathrm{PP}}_i
=
\exp\!\left[(\beta^{(f)}_0+\beta^{(s)}_0)+x_i^\top(\beta^{(f)}+\beta^{(s)})\right].
$$

**这一结构直接对应费率表。**

若以参照水平为基准，类别 $j$ 的频率相对度为 $r^{(f)}_j=\exp(\beta^{(f)}_j)$，强度相对度为 $r^{(s)}_j=\exp(\beta^{(s)}_j)$，总相对度为两者乘积。连续变量若不做分箱，只会给出斜率；若申报材料需要离散费率表，可先参考 GAM 平滑曲线，再将其分箱为类别变量。Henckaerts 等提出的“GAM 平滑—分箱—可解释 GLM”路径，正是针对这一实务需求。[12]

![双模型与Tweedie路径](figures/fig_two_paths.png)

*图 3：双模型路径保留频率、强度拆解；Tweedie 路径直接输出纯保费。数据来源：Ohlsson & Johansson (2010)、Goldburd 等 (CAS Monograph 5)。*

### 3.2 Tweedie 简化了训练与部署，但把频率-强度联动假设隐藏在单一均值方程中

**Tweedie 更适合把纯保费预测做简单、做稳定；双模型更适合把风险来源说清楚。若业务部门需要分别监控出险率与案均赔款，单模型的信息压缩会成为实际缺陷。**

Tweedie 的设定为：

$$
S_i/e_i\sim \mathrm{Tw}_p(\mu_i,\phi/w_i),\qquad
\log\mu_i=x_i^\top\beta^{(t)}+\log e_i,
$$

或等价地把 $S_i$ 作为响应、$\log e_i$ 作为 offset，并以 $e_i$ 加权。CAS Monograph 5 指出，这种方法适合目标就是纯保费、希望用一个模型完成训练且不需要分别监控频率与强度的场景；其代价是无法识别某个变量究竟通过频率还是强度影响纯保费。[10]

与原频率-强度模型相比，Tweedie 的优势与约束可以归纳如下。

| 比较维度 | 频率-强度双模型 | Tweedie 单模型 |
|---|---|---|
| 训练对象 | 两个模型 | 一个模型 |
| 解释能力 | 可分别解释频率与强度 | 只能直接解释总纯保费 |
| 对相反方向效应的处理 | 可分别估计 | 单一均值方程难以表达 |
| 极端赔款处理 | 可在强度模型中单独截断或分层 | 容易影响 $p$、$\phi$ 与整体均值 |
| 部署与监控 | 需要维护两条流程 | 流程更简单 |
| 更适合的任务 | 费率解释、因子治理、业务监控 | 纯保费预测及轻量原型 |

Smyth & Jørgensen (2002) 的 double GLM 允许对 $\phi_i$ 建模。其思路是把单元 deviance $d_i$ 近似视为 $\phi_i\chi^2_1$，再用 Gamma-log 模型拟合 $d_i$。这是处理“某类风险不仅均值更高、波动也更大”的经典扩展；由于 $\beta$ 与 $\gamma$ 近似正交，均值模型与离散模型可以交替估计。[7]

### 3.3 费率算法必须把模型输出与费用、利润和监管调整分开

**GLM 输出的是期望损失，不是最终保费。若把费用、利润或监管约束直接混入模型响应，模型系数将失去纯风险解释。**

推荐流程如下：

1. 定义暴露、赔款发生期、报案或结案口径、限额及免赔额；
2. 整理频率表与强度表，检查每类暴露与赔案数；
3. 完成单因素分析，但只将其作为探索，不能据此直接叠加相对度；
4. 同时拟合多变量 GLM，处理类别变量基准水平和稀疏水平；
5. 通过诊断、交叉验证和业务合理性检验选择模型；
6. 把 $\exp(\beta)$ 转为相对度，完成平滑、合并与封顶；
7. 使用 $\mathrm{PP}\times\mathrm{LCM}+\text{固定费用}$ 得到技术保费。

Ohlsson & Johansson 的流程以及 CAS 的 offset 章节均强调：先验费率来自可观测特征，后验调整则与 NCD/BMS、信度或经验费率相接；二者不能相互替代。[6][10][11]

## 4. IRLS、偏差与数值稳定性的实现细节决定小型原型是否可信

**GLM 原型最容易出错的环节通常不是算法无法收敛，而是 offset、权重、类别基准和退化样本处理错误。实现时应把统计口径写成明确约束，而不是依赖高阶接口隐式处理。**

### 4.1 统一 IRLS 可覆盖 Poisson、Gamma 与 Tweedie

**所有分布可以共用同一套 IRLS 骨架，差异集中在方差函数、links 导数和初始化。先在 $\eta$ 尺度更新，再映射到 $\mu$，比直接更新 $\mu$ 更稳定。**

设 $\eta_i=g(\mu_i)=x_i^\top\beta$。令：

$$
V_i=V(\mu_i),\qquad
g'_i=\left.\frac{dg}{d\mu}\right|_{\mu_i},\qquad
W_i=\frac{\omega_i}{V_i(g'_i)^2}.
$$

工作响应为：

$$
z_i=\eta_i+(y_i-\mu_i)g'_i.
$$

每次迭代求解加权最小二乘问题：

$$
\beta^{(k+1)}
=\arg\min_\beta\sum_i W_i(z_i-x_i^\top\beta)^2
=(X^\top W X)^{-1}X^\top Wz.
$$

该统一形式与 Fisher scoring 等价。[1][9]

对 log-link，有 $g(\mu)=\log\mu$、$g'=1/\mu$，因此：

$$
W_i=\omega_i\frac{\mu_i^2}{V(\mu_i)},\qquad
z_i=\log\mu_i+\frac{y_i-\mu_i}{\mu_i}.
$$

各分布的工作权重如下。

| 分布 | $V(\mu)$ | log-link 下的工作权重 |
|---|---:|---:|
| Poisson | $\mu$ | $\omega_i\mu_i$ |
| Gamma | $\mu^2$ | $\omega_i$ |
| Tweedie | $\mu^p$ | $\omega_i\mu_i^{2-p}$ |

一般 Tweedie 的 $\theta$、$\kappa$ 无闭式表达，IRLS 只使用均值—方差关系即可更新 $\beta$；若需要完整似然或估计 $p$，则必须借助级数、傅里叶反演或鞍点近似。[3]

**推荐伪代码如下：**

```text
输入: y, X, exposure e, family, link=log, tol=1e-8, max_iter=100
若 family=Tweedie: 固定 p ∈ (1,2), φ 待估
初始化:
    μ = clip(y, 下限)
    η = log(μ)
    β = 0（或使用加权最小二乘初始化）
循环 k = 1..max_iter:
    μ = exp(η)
    η, μ 做数值裁剪，避免溢出或下溢
    g' = 1 / μ
    V = μ^p（Poisson 时 p=1；Gamma 时 p=2）
    W = e * μ^2 / V
    z = η + (y - μ) * g'
    β_new = solve(Xᵀ diag(W) X, Xᵀ diag(W) z)
    η_new = X β_new + offset
    若 ||β_new-β|| 或 deviance 变化小于 tol，则停止
估计 φ = Pearson χ² / (n-p) 或采用偏差/似然估计
输出: β、标准误、φ、deviance、残差
```

### 4.2 模型比较必须在同一响应与同一暴露口径下进行

**AIC、BIC 和 deviance 不能脱离似然口径比较。频率—强度双模型与 Tweedie 单模型即使都以纯保费为最终目标，也不能直接比较绝对 AIC 或 deviance。**

模型拟合常用以下指标：

$$
\mathrm{AIC}=-2\ell+2k,\qquad
\mathrm{BIC}=-2\ell+k\log n.
$$

其中 $k$ 为参数个数，完整似然可得时才能使用。对于仅基于准似然的 quasi-Poisson，AIC 没有定义。

Deviance 定义为饱和模型与当前模型的对数似然差：

$$
D=2\phi\{\ell(y;y)-\ell(\hat\mu;y)\}.
$$

Poisson 与 Gamma 的单元 deviance 分别为：

$$
d_i^{(P)}=2\left[y_i\log\frac{y_i}{\mu_i}-(y_i-\mu_i)\right],
$$

$$
d_i^{(G)}=2\left[-\log\frac{y_i}{\mu_i}+\frac{y_i-\mu_i}{\mu_i}\right].
$$

Tweedie 的 $d_i$ 可采用数值稳定的通用表达式，即从 unit deviance 推导的实现形式，而不应在 $p$ 接近 1 时直接用朴素幂运算。

Pearson 统计量为：

$$
\chi^2_P=\sum_i\frac{(y_i-\hat\mu_i)^2\phi}{V(\hat\mu_i)}.
$$

Poisson 过离散可通过 $\hat\phi=\chi^2_P/(n-k)$ 判断；若 $\hat\phi$ 明显大于 1，可考虑过 dispersedd Poisson、负二项或随机效应。

| 指标 | 用途 | 不可混用的边界 |
|---|---|---|
| deviance | 嵌套比较、残差、收敛监控 | 不同分布或不同响应的绝对值不可直接比较 |
| Pearson $\chi^2$ | 过离散与离散度估计 | 小样本、极端值下不稳定 |
| AIC/BIC | 完整似然模型选择 | 准似然下不适用 |
| Wald $z$ 值 | 检查单系数显著性 | 稀疏水平下不如似然比稳健 |
| 似然比检验 | 嵌套模型比较 | 边界参数如 $p$ 时不宜机械使用 |

### 4.3 数值稳定性的优先级应高于算法炫技

**小型原型最常见的失败并非 IRLS 数学错误，而是零值、极端赔款、完全共线列和指标口径混淆。稳定性控制应作为默认配置，而不是训练失败后的补救。**

- 所有概率、幂和除法运算在 log/exp 空间完成，使用 `log1p`、`expm1` 和 `np.clip`。
- 对 $\eta$ 设上下界，例如 $[-30,30]$；对 $\mu$ 采用正下限，避免 $\mu^2/\mu^p$ 溢出。
- 稀疏类别哑变量使用 `dtype=float64`，并删除全零列和完全共线列。
- 对稀疏设计矩阵优先尝试 `scipy.sparse.linalg.spsolve` 或 LSMR。
- 当 $(X^\top WX)$ 接近奇异时，返回明确警告，不能静默加入大岭参数，否则结果可能被 regularization 改变而未被察觉。
- 对 $p$ 使用网格外循环并检查 profile deviance 曲面。
- 需要似然时，优先调用成熟的 R `tweedie`/`statmod` 数值方法；纯 Python 小型原型可以只拟合均值，不声称获得“精确完整 MLE”。[3][8]

## 5. 模型验证必须同时覆盖统计排序、校准、稳定性与业务合理性

**模型验证不能只看训练误差或显著性。一个可用模型必须同时满足统计预测能力、样本外稳定性、因子单调性和监管可解释性，其中任何一项失败都不足以直接上线。**

### 5.1 残差与排序指标应分工使用

**残差用于发现局部失效，Gini 与 lift 用于评估排序能力，交叉验证用于检查样本外稳定性。三者回答的是不同问题，不能相互替代。**

deviance 残差定义为：

$$
r_i^D=\mathrm{sgn}(y_i-\hat\mu_i)\sqrt{d_i}.
$$

Pearson 残差定义为：

$$
r_i^P=\frac{y_i-\hat\mu_i}{\sqrt{\phi V(\hat\mu_i)}}.
$$

应绘制以下诊断图：

- 残差对拟合值；
- 残差对暴露量；
- 残差对每个费率因子；
- QQ 图与随机化分位数残差图。

Tweedie 在零点附近存在点质量，普通残差图容易出现斜带，更适合使用随机化 quantile residuals。[3]

**Gini 与 lift 衡量模型排序能力，但不保证费率标定正确。**

将记录按预测风险分数排序，绘制累积损失与累积暴露的 Lorenz 曲线。两条曲线之间的面积越大，模型的区分能力越强。Frees、Meyers 与 Cummins 提出的有序 Lorenz 曲线及 Gini 指数，可用于比较费率方案与损失经验之间的分离程度。[13]

分位数 lift 的做法是：按预测分位分组后，计算

$$
\text{lift}_q=\frac{\overline{\mathrm{loss}}_q}{\overline{\mathrm{loss}}}.
$$

若模型校准良好，最高分位 lift 应显著高于 1，最低分位应显著低于 1，且曲线不应单调性反复。它比单一 Gini 更容易暴露“高分段反转”等业务不可接受的问题。

交叉验证应按时间、地区或保单分组切分。随机切分容易让同一保单的多年记录同时进入训练集与测试集，从而高估模型性能。

### 5.2 常见陷阱本质上是数据口径、模型约束和监管边界被混淆

**大多数定价失误不是“模型不够先进”，而是把不同口径的数据直接拼接，或把统计拟合结果未经业务约束直接转化为费率。**

| 陷阱 | 表现形式 | 处理方法 |
|---|---|---|
| 暴露量口径错误 | 使用保单行数代替车年；部分年度暴露大于 1；截断与退保处理不一致 | 明确 exposure 定义，统一缩放规则；频率 offset 与权重不能混用 |
| 零赔案处理错误 | 把 Gamma 用到 $S_i=0$；在强度模型中加入零赔款记录 | 频率模型或 Tweedie 使用全量样本；强度模型仅使用 $N>0$ |
| 极端赔款 | 大案主导 deviance 与 $p$；案均赔款剧烈波动 | 分层或截断，单独建模巨灾，调整限额，进行稳健敏感性分析 |
| 多重共线性 | 车型与车价、地区与邮编高度相关；常识方向与系数相反 | 检查 VIF 和条件数，合并水平或做约束，不能机械删除显著变量 |
| 外推 | 新车型、新地区或罕见组合的 $\exp(\beta)$ 失控 | 设置可信度边界、封顶及平滑规则 |
| Tweedie $p$ 误选 | 固定 $p=1.5$ 后即视为模型最优 | 以 profile likelihood、CV deviance 和零赔款比例做敏感性分析 |
| 频率-强度相关性 | NCD 可能使频率下降、案均赔款上升 | 使用双模型、依赖模型或加入赔案数协变量 |
| 先验暴露与信度 | 稀疏单元系数不稳定；把历史赔付重复计入 | 合并水平、使用信度、GLMM 或经验贝叶斯后验调整 |
| 替代变量与合规 | 邮编等变量可能代理受保护属性 | 开展公平性审查和监管审查，不能只依据预测性能决策 |

其中，前四类主要影响统计有效性；后三类则同时影响监管可接受性。即使模型在样本外 deviance 上表现良好，也不能绕开这些约束。

## 6. 小型 Python 原型应先验证口径正确性，再逐步扩展模型复杂度

**可运行原型应遵循“先双模型基线、再 Tweedie 对照、最后扩展”的顺序。第一版的目标不是完整复现生产系统，而是验证数据口径、因子还原能力和样本外评估是否可信。**

### 6.1 原型数据应模拟真实定价结构，而不是只生成连续特征

**模拟数据必须明确真实频率、强度、暴露和因子相对度。若模拟过程本身混淆赔案数与平均赔款，后续再精巧的拟合也无法验证实现是否正确。**

建议采用以下接口：

```python
# 仅接口示意，不依赖 statsmodels
class PoissonGamma:
    def fit(self, X, claim_count, exposure, cat_cols): ...
    def predict_frequency(self, X): ...     # 每单位暴露
    def predict_severity(self, X): ...      # 每次赔款
    def predict_pure_premium(self, X): ...

class TweedieGLM:
    def __init__(self, p=1.5): ...
    def fit(self, X, total_loss, exposure, cat_cols): ...
    def predict_pure_premium(self, X): ...
```

模拟生成过程可设为：

1. 生成 $e_i\sim U(0.1,1.0)$；
2. 生成类别因子，例如地区 A/B/C、车种、年龄组，并设定真实相对度；
3. 设真实频率：

   $$
   \lambda_i=\lambda_0 r^{f}_{\text{region}}r^{f}_{\text{vehicle}};
   $$

4. 生成赔案数：

   $$
   N_i\sim\mathrm{Poisson}(\lambda_i e_i);
   $$

5. 设真实强度：

   $$
   \mu^s_i=\mu_0 r^{s}_{\text{region}}r^{s}_{\text{vehicle}};
   $$

6. 生成每笔赔款 $C_{ik}\sim\Gamma(\alpha,\mu^s_i/\alpha)$，并汇总为总赔款 $S_i$。

为检验 Tweedie 的适用边界，还可以额外加入“NCD 降低频率但提高案均赔款”的反相关场景。若 Tweedie 在该场景下仍能给出合理的总纯保费预测，但无法解释频率与强度的相反方向，这正说明单模型的局限，而不是实现错误。

### 6.2 类别编码、offset 与基准水平必须显式化

**原型应显式控制基准水平，避免把“第一个字母顺序类别”隐式设为参照。部署阶段的因子表也应直接从参数与编码映射生成，而不是依赖模型接口的默认打印。**

类别变量建议使用 `pandas.Categorical(..., categories=[...])` 明确基准水平；也可使用 `patsy` 风格的 `C(region, Treatment(reference='A'))`。

| 模型 | 响应 | offset | 权重 | 训练样本 |
|---|---|---|---|---|
| Poisson 赔数模型 | $N$ | $\log e$ | 无 | 全量样本 |
| Poisson 频率模型 | $N/e$ | 无 | $e$ | 全量样本 |
| Gamma 强度模型 | $S/N$ | 无 | $N$ | 仅 $N>0$ |
| Tweedie 纯保费模型 | $S/e$ | $\log e$ | $e$ | 全量样本 |

这四种组合不能互换。特别需要避免以下错误：频率模型同时加入 offset 和权重却未理解其等价条件；强度模型把零赔款保留为 $y=0$ 后直接拟合 Gamma；Tweedie 对 $S/e$ 使用 offset 的同时再次错误缩放响应。

### 6.3 验收应围绕“真实因子可还原”而非单纯收敛

**第一优先级是验证模型能否恢复模拟设定中的真实相对度；第二优先级才是检查收敛速度或训练误差。若因子还原失败，即使损失曲线下降，也不能认为实现正确。**

建议按以下顺序验收：

1. **因子还原**：检查频率模型中的 $\exp(\hat\beta)$ 是否接近真实频率相对度；检查强度模型中的 $\exp(\hat\beta)$ 是否接近真实强度相对度；比较双模型乘积与 Tweedie 输出的纯保费相对度。
2. **综合测试**：在隐藏测试集上检查总预测损失与总实际损失的比例、按因子交叉表的平均偏差、Gini 和分位 lift。
3. **数值测试**：与 `statsmodels` 或 `sklearn.TweedieRegressor` 对比系数和 deviance；对不依赖第三方实现的手写 IRLS，检查其是否随容差缩小而稳定收敛。
4. **纯度测试**：在模拟中构造两个相关因子，确认多变量 GLM 不会像单因素表那样重复计算相对度。
5. **边界测试**：检查高 $p$、低暴露、零赔款比例较高、极端赔款和稀疏类别下，程序是否能给出明确警告，而不是静默返回异常结果。

### 6.4 第一版的工作范围应刻意收窄

**最小可用原型应只覆盖一个清晰目标：把双模型基线与 Tweedie 对照跑通。GAM、GBM、正则化和复杂信度模型不应进入第一版。**

1. 使用纯 NumPy/Pandas 实现 Poisson-log、Gamma-log 和 Tweedie-log 的 IRLS；
2. 固定 $p=1.5$，再对 $p\in\{1.1,1.3,\ldots,1.9\}$ 做 profile deviance 网格搜索；
3. 输出系数表、$\exp(\beta)$ 相对度、标准误、deviance、Pearson $\chi^2$ 和分位 lift；
4. 将类别基准水平、offset、权重和训练样本过滤条件写入数据字典；
5. 第二版再加入 L2 正则、H2O/glum 风格坐标下降或 GAM 分箱参考；
6. 模型交付后再开展偏差公平性与监管审查。

## 7. 进阶方向的价值主要在于放松固定结构，但不应削弱 GLM 的审计优势

**下一步研究的重点不是用黑箱模型替换 GLM，而是在保留 GLM 可解释结构的前提下，放松平滑性、离散度恒定和频率-强度独立等假设。**

### 7.1 GAM 适合分箱参考，GBM 适合作为预测上限

**GAM 更容易进入可申报的费率表，GBM 更适合衡量非线性预测上限。两者的角色不同，不能直接以单一损失函数决定Deployment方案。**

Henckaerts 等将 GAM 平滑作为数据驱动分箱工具，再比较 GLM、GAM、树与 boosting 的频率和强度表现。其研究发现，GBM 通常在样本外 deviance 上领先，但 GLM/GAM 更易于解释并转化为 tariff。[12]

因此，可把 GAM 平滑曲线用于检查连续变量是否应分箱，再以分箱后的类别进入 GLM。GBM 更适合作为预测性能上限或残差修正工具；若直接部署，则必须配套 SHAP、部分依赖或ALE等解释工具，并接受其解释性和监管接受度弱于 GLM 的事实。

### 7.2 空间、信度与 GLMM 用于处理未观测异质性

**当同地区、同保单或同一被保险人存在相关性时，独立同分布 GLM 的残差与标准误会失真。解决路径是引入空间结构、随机效应或信度调整，而不是无限增加类别哑变量。**

Denuit 等系统讨论了地理定价、混合 Poisson、信度和 BMS。对纵向保单数据，可在频率方程中加入保单或驾驶人随机效应，或使用 Poisson-Gamma 共轭结构得到信度调整。后验费率不应被简单塞入先验 GLM 的协变量中，否则会混淆风险特征与历史经验。

### 7.3 正则化与 $p$ 估计属于模型精细化，不应成为第一版目标

**正则化和联合估计 $p$ 都有明确用途，但也会增加实现、解释和验证成本。在基础口径尚未验证前，不应将其作为原型主线。**

- **正则化 GLM**：$(X^\top WX+\lambda I)\beta=X^\top Wz$，适合高基数类别和变量选择。需要区分岭回归、lasso 与 elastic net；标准误的 post-selection 推断并不平凡。
- **Tweedie $p$ 估计**：Dunn & Smyth (2005) 与后续 Fourier inversion 工作使完整似然计算更可行。[3] 但在大型数据上，常见做法仍是固定 $p$ 或做粗网格，以控制计算成本。
- **double GLM 与依赖模型**：当“高频低损”与“低频高损”因子的方向相反时，double GLM、copula、随机效应或 hurdle 类模型比普通 Tweedie 更贴近数据结构。[7][22]

## 8. 结论：双模型负责解释，Tweedie 负责简化，生产系统应按任务分工

**频率-强度双模型与 Tweedie 单模型不是优劣分明的二选一。双模型更适合解释、因子治理和监管申报，Tweedie 更适合直接预测纯保费和轻量部署；生产环境中的最佳方案通常是二者并置。**

GLM 在 P&C 定价中的优势并非“传统”，而是它同时满足四项要求：能够处理零赔款与厚尾，能够纳入暴露量，能够输出乘法费率相对度，并且能够被审计和解释。

经典共识仍然是：频率采用 Poisson-log 加 $\log e$ offset；强度采用 Gamma-log 并在 $N>0$ 样本上以 $N$ 加权；Tweedie 在 $1<p<2$ 时等价于复合泊松-伽马，可直接用于纯保费建模。这些结论有明确理论来源，并已写入 CAS 等行业资料。[1][3][7][10]

Tweedie 的关键限制也必须被正视：如果风险因子对频率与强度存在相反影响，单一均值方程无法充分表达。参数 $p$ 不是先验给定的常数；$p=1.5$ 只能作为起点，最终应通过 profile likelihood、样本外 deviance 和零赔款比例进行敏感性分析。对小型可运行原型，最可靠的路径不是一开始就追求完整机器学习流程，而是按以下顺序推进：

1. 使用模拟数据同时生成真实频率、强度与暴露；
2. 先验证双模型能否还原真实相对度；
3. 再与 Tweedie 单模型对照；
4. 通过 Gini、分位 lift、交叉验证和业务约束完成验收；
5. 在基线可信后，再扩展 GAM、GBM、空间效应、信度与正则化。

若业务只需要一个可直接使用的纯保费预测器，Tweedie 是更轻的路径；若费率需要解释、申报、因子治理或分别监控频率与强度，双模型应作为基准。生产系统最合理的安排通常是二者并置：以双模型负责解释和因子治理，以 Tweedie 负责纯保费预测的对照或快速部署。

## 数据来源

[1] **Introduction to Nelder and Wedderburn (1972) Generalized Linear Models**  
https://www.stat.uchicago.edu/~pmcc/pubs/paper32.pdf

[2] **Exponential Dispersion Models（Jørgensen, 1987）**  
https://doi.org/10.1111/j.1467-9868.1987.tb01083.x

[3] **Series Evaluation of Tweedie Exponential Dispersion Model Densities**  
https://gksmyth.github.io/pubs/tweediepdf-series-preprint.pdf

[4] **Tweedie: Evaluation of Tweedie Exponential Family Models（CRAN）**  
https://cran.stat.unipd.it/web/packages/tweedie/tweedie.pdf

[5] **Tweedie GLM Slides（University of Tartu）**  
https://courses.ms.ut.ee/2019/glm/spring/uploads/Main/GLM_slides_11_Tweedie_CP.pdf

[6] **Non-Life Insurance Pricing with Generalized Linear Models（Ohlsson & Johansson）**  
https://www.springer.com/gp/book/9783642107911

[7] **Fitting Tweedie’s Compound Poisson Model to Insurance Claims Data: Dispersion Modelling（Smyth & Jørgensen）**  
https://www.casact.org/sites/default/files/old/astin_vol32no1_143.pdf

[8] **Tweedie Regression on Insurance Claims（scikit-learn 示例）**  
https://scikit-learn.numpy.tw/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html

[9] **Generalized Linear Model Theory**  
https://civil.colorado.edu/~balajir/CVEN6833/lectures/GLM-theory-notes.pdf

[10] **Generalized Linear Models for Insurance Rating（CAS Monograph Series Number 5）**  
https://www.casact.org/fr/sites/default/files/2021-01/05-Goldburd-Khare-Tevet.pdf

[11] **Actuarial Modelling of Claim Counts: Risk Classification, Credibility and Bonus-Malus Systems（Denuit et al.）**  
https://qa.store.wiley.com/en-nz/actuarial-modelling-of-claim-counts-risk-classification-credibility-and-bonus-malus-systems-p-9780470517420

[12] **Boosting Insights in Insurance Tariff Plans with Tree-Based Machine Learning Methods（Henckaerts et al.）**  
https://arxiv.org/pdf/1904.10890

[13] **Summarizing Insurance Scores Using a Gini Index（Frees, Meyers & Cummins）**  
https://www.casact.org/sites/default/files/old/astin_vol32no1_143.pdf

[14] **GLMs for P&C Insurance Pricing: A Practical Guide with Python**  
https://www.kudosai.com/Blog/GLMs-for-PC-Insurance-Pricing-A-Practical-Guide-with-Python

[15] **Insurance Underwriting Appendix G: Data Science and Python Toolkit**  
https://datafield.dev/insurance-underwriting/appendices/appendix-g-data-science-and-python-toolkit.html

[16] **The Tweedie Model: Alternative Approach**  
https://burning-cost.github.io/course/module-02/part-11-the-tweedie-model-alternative-approach

[17] **GLM Lab：频率-强度建模示例**  
http://datascience.feihuang.org/Labs/Lab-Models/Lab-GLM/Lab-GLM.html

[18] **现代定价：广义线性模型与费率方案**  
https://jovanaeducation.com/zh/guides/act-rate-glm

[19] **Predictive Compound Risk Models with Dependence（Jeong & Valdez）**  
https://www.sciencedirect.com/science/article/abs/pii/S0167668720301116?via%3Dihub

[20] **STAT 226 Lecture 19：Pearson 残差与 deviance 残差**  
https://www.stat.uchicago.edu/~yibi/teaching/stat226/2023/L19.pdf