# 非寿险费率厘定 GLM 原型产品化研究报告：精算师自助建模 MVP（本地 Web 应用）

## 摘要：MVP 的壁垒不在拟合能力，而在把口径约束变成运行时行为

现有原型在算法层面已经不构成瓶颈：纯 NumPy/SciPy 手写 IRLS 覆盖 Poisson(1)+log(exposure) offset、Gamma(2)+claim_count 权重、Tweedie(1,2) 单模型，并具备 treatment 编码、标准误、Gini/Lorenz、分位 lift、p 网格敏感性与 sklearn 对照，8/8 验收通过。真正的缺口在"工程外壳"：口径选择没有防呆、过程没有快照、结论没有可复核的导出物。因此本报告的结论是——MVP 的定位不是"又一个 GLM 实现"，而是**把原型已经做对的口径约束固化成跑不掉的 UI 行为与运行时警告**，交付形态为本地单机的 Streamlit 应用，不做服务化、不做优化、不做黑箱挑战者。

四条承重判断：第一，商业平台（WTW Radar、Earnix Price-It、Akur8 Pricing、Guidewire PricingCenter）的共同卖点是"建模—费率—部署"一体化和版本治理，MVP 在部署广度上不可能也不需要竞争，可守住的空缺是"口径可追溯的个人工作台"，即数据不离本机、每次拟合可复现、费率表可复核[1][2][3][4]。第二，P0 的验收重心应放在口径正确而非功能数量：offset/权重四组合不可互换、基准水平必须显式确认、跨 p deviance 禁止比较，这几条做成禁用态与二次确认，比多加三个图表更能降低误用。第三，第二轮研究中价值高但成本也高的能力（时间切分、GAM 分箱投影、boosting 挑战者、公平审计、共形区间）应整体推迟到第二版：它们各自都需要独立的验证基准与解释 UI，塞进 MVP 会让"跑得通"这条主线失焦。第四，从 MVP 到"可申报费率工具"的差距主要在治理侧而非统计侧——NAIC AIS Model Bulletin 要求书面治理程序、不公平歧视测试、可复现与可追溯记录，EIOPA 2025 意见强调数据治理、记录留存、公平性、可解释性与人工监督，这直接决定了配置快照与运行日志必须是 P0 而非 P2[5][6]。

## 一、定位裁决：MVP 的空缺是"口径可追溯的个人工作台"，不是轻量版商业平台

**商业平台卖的是"从模型到报价"的闭环，MVP 若模仿这条主线必输。** WTW Radar 的产品叙述明确把价值落在三件事上：几分钟内完成建模与部署、可审计的治理流程、以及直接向保单系统输出报价（宣称支持毫秒级报价、日级数亿次报价，并支持 cloud/hosted/desktop 三种部署）[1]。Earnix Price-It 主打"单一基础设施内的定价与费率"，把数据准备、建模、what-if 模拟、上线与监控放进一个 SaaS，并强调业务用户可无代码部署[2]。Akur8 在 2026 年 12 月把 GBM 纳入 Pricing，强调与 GLM/GAM 共用同一套验证工具、同一 leaderboard、版本化重拟合、训练范围外的打分防护与 ONNX 导出[3]。Guidewire 于 2025 年 10 月发布 PricingCenter（Quantee 已并入该品牌），把 lookup、费率表、公式、GLM/GAM、ML 与价格优化统一到一个环境，并打通 PolicyCenter 等核心系统[4][7]。这些能力的共同前提是：数据已进平台、费率表已进核心系统、组织已有治理流程。本地 MVP 一个前提都不满足，因此不应把"费率表直连核心系统""实时报价"写进目标。

**可守的空缺是"建模过程的口径可追溯性"。** 原型已经能算对，但算对不等于用对。精算师在真实工作中最容易出错的环节不是 IRLS 收敛，而是：把 exposure 同时塞进 offset 和权重、拿 Poisson 的 deviance 和 Tweedie 的 deviance 比好坏、把基准水平交给程序默认导致费率表里的相对数无法解释、用随机切分的结果去支撑"跨年份稳定"的结论。这些错误在商业平台里被产品化的默认流程遮住了，在 Excel 里则完全裸奔。MVP 的价值主张因此是：**每一次拟合都带着它的口径声明一起落盘，任何人（包括半年后的自己）打开目录就能复现并知道当时做了什么选择**。

**竞品矩阵给出的结论是"补口径层，不补部署层"。**

| 能力维度 | 本 MVP | glum / H2O / statsmodels | Akur8 Pricing | WTW Radar | Earnix Price-It | Guidewire PricingCenter |
|---|---|---|---|---|---|---|
| 数据接入 | 中（本地 CSV + 字段契约） | 中（需自备管道） | 强 | 强 | 强 | 强（原生连核心系统） |
| 口径配置 | 强（显式确认 + 防呆） | 弱（参数靠调用方） | 中 | 中 | 弱 | 中 |
| GLM 拟合 | 强（Poisson/Gamma/Tweedie + 手写 IRLS） | 强（glum 弹性网、H2O Tweedie/IRLSM） | 强（GLM/GAM + 自动变量选择） | 强（GLM/GLM-net/GBM/分层 GBM） | 强（AGLM + 混合建模） | 强（GLM/GAM + GBM + 优化） |
| 费率表 | 中（相对数 + 基础费率导出） | 弱（无） | 强（dislocation/impact 分析） | 强（ratebook 优化） | 强 | 强（lookup/费率表/公式） |
| 诊断 | 强（deviance/D²/Gini/lift/标定） | 中 | 强 | 强 | 强 | 强（XAI/PDP/BreakDown） |
| 版本/审计 | 中（快照哈希 + 运行日志） | 弱（无） | 强（版本化重拟合 + 全链路追踪） | 强（可审计部署） | 强（治理一体） | 强（版本化定价引擎） |
| 部署形态 | 本地单机（离线） | 库 | SaaS/云端 | Cloud/托管/桌面 | SaaS | 云 + API-First |

注：商业产品栏以厂商官方页面为准，标注"强"表示有明确官方描述；标注"中/弱"是本文基于公开材料的推断，不代表产品真实能力上限，其中 Akur8 的客户数、国家数等数字来自厂商自称[3]。Radar 的部署与性能数字、Earnix 的"90% 更快"等均为营销口径，未做独立验证[1][2]。

![功能矩阵覆盖度](glm_pricing_mvp/figures/fig1_matrix.png)
*图 1：MVP 与商业平台、开源库在七个维度上的覆盖度对比。数据来源：厂商官方页面与开源文档[1][2][3][4][8][9]*

**开源生态是依赖与对照，不是替代品。** glum 是 scikit-learn 的 fork，API 高度相似，支持 normal/poisson/gamma/inverse.gaussian/binomial 与 TweedieDistribution(p)，并提供高维固定效应与 Tikhonov 空间平滑[8]；H2O 的 GLM 支持 offset_column、weights_column、tweedie_variance_power、多种 solver（IRLSM/L-BFGS/坐标下降）与 dispersion 估计方式[9]；sklearn 的 TweedieRegressor 支持 power、sample_weight 与 D² 评分，但**没有 offset 参数**[10]；pyGAM 提供 GAM 与平滑项；R 侧的 `tweedie`/`statmod` 提供密度与分位残差，`cplm::cpglm` 用 MCEM 或 profile likelihood 拟合复合泊松 Gamma 并实现有序 Lorenz 曲线的 Gini[11][12]；TDboost 实现提升的 Tweedie 复合泊松模型，基于 gbm[13]；公开基准数据为 freMTPL2freq（678,013 行、12 特征、CC0，OpenML 41214）与 freMTPL2sev[14]。MVP 的策略是：**保留手写 IRLS 作为主引擎（可解释、可教学、无外部黑箱），把 glum/H2O/sklearn 作为"第三方对照"而非依赖**，这既延续原型已有的 sklearn 系数对照验收，也让"我们的数为什么和他们不一样"成为可回答的问题。

## 二、产品范式：定价生命周期、治理要求与功能含义

**标准生命周期有六个环节，MVP 只吃前四个半。** 行业共识的工作流是：数据准备与暴露口径 → 单因素分析 → 多因素 GLM → 因子选择与分箱 → 费率表 → 申报与监控。商业平台的差异化集中在后两个半环节（费率表构建、部署、监控），例如 Radar 强调场景测试与费率处理，Earnix 强调 what-if 与重定价，PricingCenter 强调从分析到 API。MVP 的边界划在"费率表导出 + 诊断报告"为止：**导出 CSV 与摘要报告，不导出可执行费率规则，不做报价 API**。这不是能力缺失，而是主动回避监管责任面——一旦产品开始"执行"费率，就必须承担版本发布、回滚、灰度与线上监控的义务。

**治理要求决定了"快照"是 P0。** NAIC 于 2023 年 12 月通过《保险机构使用 AI 系统示范公告》，其法律依据包括不公平交易行为法、财产意外费率法（#1780，费率不得过高、不足或不公平歧视）与市场行为监管法；公告要求保险人建立书面 AIS 程序，覆盖治理、风险管理与内部控制，并对预测模型要求清单化管理、详细文档、可解释性、稳健性、可复现性、可追溯性、漂移与可审计性评估，以及上线后的验证与重测[5]。EIOPA 2025 年 8 月的意见把 IDD、Solvency II 下的治理原则落到 AI 场景，列出数据治理、记录留存、公平性、网络安全、可解释性与人类监督，并指出欧盟 AI 法案下寿险与健康险的风险评估与定价属高风险，而产险定价主要由既有部门立法约束[6]。CAS 也从教育、研究、领导、协作四方面推进种族与定价公平性工作，包含偏见类型、受保护群体归因、基础公平性测试与进阶测试、偏见缓解[15]。

**这些要求翻译成功能，是五条具体产物，而不是一句"支持合规"。**

| 治理要求 | 出处 | MVP 的具体功能含义 |
|---|---|---|
| 模型清单与文档 | NAIC AIS[5] | 每个 project 生成 model card：数据行数/列数、口径声明、家族与 p、因子与基准水平、指标、运行时间、代码与配置哈希 |
| 可复现与可追溯 | NAIC AIS、EIOPA[5][6] | config.yaml + 数据指纹（行数、列哈希、切分种子）+ 环境锁定（Python/NumPy/SciPy 版本）一次落盘，可一键重跑比对 |
| 不公平歧视测试 | NAIC #1780、CAS[5][15] | P0 只做"疑似代用变量的显性标注提醒"（如邮编、族群相关字段），完整公平审计推迟到 v2 |
| 可解释性 | EIOPA[6] | 费率表相对数 + 置信区间 + 单因子边际效应图，且相对数必须基于用户显式确认的基准水平 |
| 人类监督与漂移 | EIOPA、NAIC[5][6] | 恒定 phi 诊断、标定比偏离告警、分箱稀疏告警；不提供自动重拟合与自动上线 |

**"申报可用"与"统计可用"是两套标准，MVP 只承诺后者。** 费率申报要求的不只是模型好，还包括数据代表性说明、方法选择理由、敏感性分析、与现行费率的衔接、以及影响评估（谁涨谁降、涨多少）。MVP 输出的诊断包可以支撑这些论证，但产品表述上必须避免"生成可申报费率表"这类承诺；报告、UI 文案与 README 都需要写明"输出用于内部分析与申报准备，不构成申报材料"。

## 三、MVP PRD：用户故事、优先级与明确的不做清单

**目标用户是"懂 GLM 但不想写工程代码的精算师"，不是业务分析师。** 典型画像是：能解释 offset 与权重的区别、知道 Tweedie 的 p 该网格搜索、用过 R 或 Python 做过至少一次定价，但日常被数据清洗、画图、整理费率表消耗时间。因此产品不做"自动建模向导"（那会把口径选择藏起来），而做**显式的、每步都要确认的工作台**：每一步都把选择摆到台面上，让用户可以不同意，但不允许他不知道自己选了什么。

**核心用户故事（P0）。**

1. 作为精算师，我上传一份保单级 CSV，希望系统告诉我缺什么字段、哪些行会被过滤掉、过滤后暴露损失了多少，以便我在建模前就发现口径问题。
2. 作为精算师，我要显式指定 exposure、claim_count、total_loss 与类别因子，并**亲自确认**每个因子的基准水平，以便费率表里的相对数能直接写进费率手册。
3. 作为精算师，我选择 Poisson 频率 + log(exposure) offset、Gamma 强度 + claim_count 权重（仅 N>0）或 Tweedie 单模型，希望系统在组合不合法时禁用按钮并说明原因，而不是报错栈。
4. 作为精算师，我要看系数表（含标准误、置信区间、exp(β) 相对数）、unit deviance、D²、Gini/有序 Lorenz、分位 lift 与标定比，以便判断模型是否可用。
5. 作为精算师，我要跑 p 网格敏感性并看曲线，以便决定 p 而不是拍脑袋。
6. 作为精算师，我要导出费率表 CSV、诊断图 PNG 与一份摘要报告，并把这次运行的全部配置与数据指纹一起存档，以便三个月后有人质疑时我能复现。
7. 作为精算师，我要用 sklearn TweedieRegressor 对同一份数据跑一遍系数对照，以便验证引擎没写错。

**优先级清单。**

| 优先级 | 功能 | 说明 |
|---|---|---|
| P0 | CSV 上传与字段契约校验（含过滤台账） | 缺列/负值/ exposure≤0 等硬失败；过滤行数与暴露损失必须展示 |
| P0 | 口径确认页（基准水平 + offset/权重组合选择） | 未确认不得进入拟合；组合非法时禁用 |
| P0 | 三族 GLM 拟合（Poisson/Gamma/Tweedie） | 复用现有 NumPy IRLS；收敛诊断与迭代历史 |
| P0 | 系数表（SE、CI、exp(β)）与费率表导出 | 相对数基于显式基准水平；支持 rebase（基准变更不改保费） |
| P0 | 诊断组：deviance/D²、Gini/Lorenz、分位 lift、标定比、残差图 | 全部 exposure 加权口径一致 |
| P0 | p 网格敏感性 | p∈[1.01,1.99] 剖面，标出最优点与平坦区 |
| P0 | sklearn 系数对照 | 同口径下的系数差与 deviance 差，超阈值告警 |
| P0 | 运行快照（config + 数据指纹 + 环境 + 哈希）与一键重跑 | 治理要求的落地物 |
| P1 | 数据字典与字段派生（分箱、交互项的显式定义） | 分箱规则需版本化，避免"手工改了忘了" |
| P1 | 单因子分析页（单变量 deviance、经验相对数） | 支撑因子选择论证 |
| P1 | 纯度/稀疏性测试与稀疏分箱告警 | 直接对应"信度不足"的判断 |
| P1 | 摘要报告导出（Markdown/HTML，图文一体） | 供内部评审传阅 |
| P1 | 疑似代用变量标注提醒 | 不是公平审计，只是提醒"这个字段可能被质疑" |
| P2 | 多项目管理与对比（champion vs challenger 并列） | 需要更重的状态管理 |
| P2 | 费率影响分析（谁涨谁降、分布变化） | 申报准备能力 |
| P2 | 大规模数据性能（>100 万行的分块与稀疏设计矩阵） | 需要 profiling 后再定方案 |
| P2 | 时间切分 / 滚动验证 | 见下方推迟理由 |
| P2 | GAM 分箱投影、boosting 挑战者、公平审计、共形区间 | 见下方推迟理由 |

**明确不做（Out of Scope）。** 不做报价/费率执行 API；不做保单管理与核心系统对接；不做价格优化与需求弹性建模（监管敏感且需市场数据）；不做自动因子选择与自动分箱（会掩盖口径判断，与产品定位相悖）；不做多维信度与 GLMM（超出 MVP 的计算与验证成本）；不做多人协作、权限、审计日志服务端（本地单机无此需求）；不做云端部署与账号体系；不做自动上线与漂移重训；不做 PDF/Word 申报文档生成。

**第二轮研究的高价值功能应整体推迟，理由是"验证成本"而非"实现成本"。** 时间切分（按事故年/承保年滚动验证）推迟：它需要数据里确实有时点字段，而 freMTPL2freq 这类公开数据没有日期，无法在公开基准上验证实现正确性，先做等于无测试交付；但**要把它做成"数据无日期时的显式提示"**（见第五章）。GAM 分箱投影（Henckaerts 等的思路）推迟：它引入平滑参数选择、单调性约束与投影误差三套新概念，需要独立的 UI 与验证基准，MVP 阶段用"分箱规则显式定义 + 经验相对数对比"已经能覆盖 80% 的决策需求。Boosting 挑战者推迟：TDboost、LightGBM/XGBoost 的 Tweedie objective 确实可算，但"挑战者比冠军好多少、好在哪、是否可用"需要 Gini 之外的稳定性与可解释性论证，且 Akur8、Guidewire 已把这做成带 XAI 的完整能力，MVP 用"外挑战者导入 + 只比指标"的轻量形式放到 v3 更合适。公平审计推迟：完整的不公平歧视测试涉及代用变量检验、群体间影响比、以及与监管口径对齐的阈值，这些标准在 NAIC 与 CAS 侧仍在演进，MVP 先做"标注提醒"避免给出错误的合规安全感。共形区间推迟：它的有限样本覆盖保证依赖可交换性，在数据漂移时失效，需要先有漂移诊断才有意义，且精算师对"区间"的使用场景主要在理赔而非定价。

## 四、技术架构：Streamlit 外壳、NumPy 内核、不变契约

**架构分六层，依赖方向单向向下，模型层与口径层零 UI 依赖。**

```mermaid
flowchart TB
  subgraph UI["展示层 Streamlit 多页"]
    A1[上传与契约] --> A2[口径确认]
    A2 --> A3[拟合控制]
    A3 --> A4[诊断与图表]
    A4 --> A5[费率表与导出]
  end
  subgraph APP["应用层 用例编排"]
    B1[project 生命周期] --> B2[步骤状态机]
    B2 --> B3[警告总线]
  end
  subgraph EV["评价层"]
    C1[unit deviance / D2] --> C2[Gini 有序 Lorenz]
    C2 --> C3[分位 lift / 标定比]
    C3 --> C4[p 网格 / 纯度]
  end
  subgraph MD["模型层 纯 NumPy IRLS"]
    D1[Poisson+offset] --> D2[Gamma+权重]
    D2 --> D3[Tweedie 1p2]
    D3 --> D4[sklearn 对照适配器]
  end
  subgraph SP["口径层"]
    E1[treatment 编码/基准水平] --> E2[offset·权重四组合]
    E2 --> E3[数据字典/校验规则]
  end
  subgraph DT["数据层"]
    F1[CSV 读取/类型推断] --> F2[行过滤台账]
    F2 --> F3[切分/快照哈希]
  end
  UI --> APP --> EV --> MD --> SP --> DT
  APP -.导出层.-> G[费率表CSV / 诊断PNG / 摘要报告 / 数据字典 / config快照]
```

**文字版分层职责**：展示层只做渲染与表单，不含任何计算；应用层维护 project 与步骤状态机，是"警告总线"的唯一发起点；评价层与模型层纯函数化，输入 ndarray + 口径描述，输出指标 dict；口径层承载所有"精算约定"（编码方式、基准水平、offset/权重语义）；数据层负责 IO、类型推断、行过滤与快照哈希。导出层是横切关注点，被应用层调用。

![架构分层图](glm_pricing_mvp/figures/fig2_arch.png)
*图 2：六层架构与依赖方向。数据来源：本文架构设计，基于已有 NumPy IRLS 原型能力*

**Streamlit 是当下最优解，但边界必须提前认清。** 适用性：脚本式自上而下、session_state、@st.cache_data/@st.cache_resource、st.form 与 @st.fragment 能把"重跑整脚本"的代价压下来；官方明确说明默认并非每次都整脚本重跑，WebSocket 增量更新、大对象浏览器缓存、表单与 fragment 隔离都是内置能力[16]。边界：它是单用户会话模型，无原生多租户与权限；并发与鉴权需要反向代理与额外工程；复杂交互（联动刷选、大表虚拟滚动）不如 Dash/Plotly.js 顺手；Gradio 更偏模型 demo 的快速分享（一键公网隧道），不适合多步骤向导；FastAPI+前端自由度最高但开发成本对单人 MVP 不划算；Jupyter/Quarto 适合产出静态报告但不适合作为"应用"交付。结论：**MVP 用 Streamlit，同时在模型层与口径层保持零 Streamlit import，为迁移留口**。

**复用纯 NumPy IRLS 作为主引擎是合理的，理由是"可控"而非"更快"。** 收益有三：一是行为完全可预测，收敛失败、奇异设计矩阵、分离问题都能给出精算师看得懂的提示；二是与 sklearn 的对照本身成为验收项，形成正确性证据链；三是无版本升级导致的数值漂移风险。代价是性能与特性：glum 提供弹性网、高维固定效应与空间平滑，H2O 提供多种 solver 与 dispersion 估计方式，这些短期内不会自研。因此设计上把"引擎"抽象为接口：默认 `numpy_irls`，可选 `sklearn`、`glum`（若已安装），对照页并排展示，但**默认引擎的结果才是快照里的正式结果**。

**配置与状态用"一个目录即一个 project"。** 目录结构建议：

```
project_<id>/
  config.yaml            # 家族、p、列角色、基准水平、编码、切分、阈值
  data_fingerprint.json # 行数/列数/列哈希/过滤台账/切分种子
  environment.json      # python/numpy/scipy/streamlit 版本、平台、时间
  coefficients.csv      # 系数、SE、CI、exp(β)
  rating_table.csv      # 费率表（含基准水平与 rebase 记录）
  metrics.json          # deviance/D2/Gini/lift/标定比/p 网格
  figures/*.png         # 诊断图
  report.md             # 摘要报告
  run.log               # 运行日志
  manifest.sha256       # 上述文件的哈希清单
```

**版本化设计的核心是"快照不可变、派生可重算"。** config.yaml 一旦完成一次成功拟合即冻结（写入哈希），后续任何改动产生新 run_id 而不是覆盖；费率表与报告头部嵌入 config 短哈希。这样"同一份数据、同一份配置必然得到同一套费率表"成为可验证的断言，而不是口头承诺。

**迁移到 FastAPI 的拆分点与不变契约。** 拆分点有三处：一是将 project 目录抽象为 `ProjectStore` 接口（本地文件系统实现 → 对象存储实现）；二是把拟合调用包成 `fit(config, data) -> Result` 的纯函数，供 CLI 与 HTTP 共用；三是把警告总线改为结构化事件（code/severity/message/context），UI 层与 API 层各自渲染。**不变契约**（稳定版本内不得破坏）：config.yaml 的 schema 与字段语义；系数的符号与 exp(β) 口径；各指标的定义（unit deviance、有序 Lorenz Gini、标定比的分母分子）；导出 CSV 的列顺序与编码；快照目录结构。合约测试以"同一 config + 同一数据 → 系数与指标在 1e-6 内一致"为核心断言。

## 五、数据契约与口径安全：把约束做成禁用态与警告，而不是文档段落

**最小字段契约与校验规则。** 上传 CSV 后先做契约校验，硬失败阻断流程，软失败给警告但可继续。

| 角色 | 字段 | 类型 | 硬失败条件 | 软警告条件 |
|---|---|---|---|---|
| 标识 | policy_id（可选） | 字符串/整数 | 声明为标识但重复 | 未提供（无法做逐单对账） |
| 暴露 | exposure | 正浮点 | 存在 ≤0、非数值、缺失 | 存在 >1 的值（需确认是否已按年化） |
| 频次 | claim_count | 非负整数 | 存在负值、非整数 | 存在 >4 的极端值 |
| 强度 | total_loss | 非负浮点 | 存在负值 | claim_count>0 但 total_loss=0；total_loss>0 但 claim_count=0 |
| 类别因子 | 任意字符串/低基数 | 类别 | 基数=1（无信息）或基数>样本数/10（疑似标识列） | 某水平暴露占比<1%（信度不足） |
| 连续因子 | 任意数值 | 数值 | 全为同一值 | 存在极端离群（>99.9 分位） |

失败信号要具体到"行号 + 列名 + 建议动作"，例如："exposure 第 1284 行为 0，该行将被滤除；滤除后暴露损失 0.83 保单年（占 0.002%）；若 0 表示整年未承保，请确认是否应删除该行"。同时给出**过滤台账**：每条规则命中多少行、多少暴露、多少赔款，让用户可以判断清洗是否过度。

**treatment 编码与基准水平必须由用户显式确认。** 原型已实现显式 treatment 编码，产品化要做的是把"默认基准水平"变成"必须点的确认"：每个因子列出全部水平、各水平的暴露占比与经验损失率，由用户选定基准（默认建议暴露最大者，但需用户点击确认），未确认则拟合按钮为禁用态并提示"N 个因子的基准水平待确认"。费率表页同时提供 rebase 功能（更换基准水平），并在 UI 上明确说明：rebase 只等比缩放各水平相对数并反向调整基础费率，每单保费不变。这条设计防止了"程序默认基准导致相对数无法解释"这一最常见误用。

**offset/权重四组合做成互斥的口径预设，而不是四个自由下拉框。**

| 建模目标 | 响应变量 | offset | 权重 | 样本范围 | 说明 |
|---|---|---|---|---|---|
| 频率（Poisson） | claim_count | log(exposure) | 无（或 exposure 仅在需额外加权时） | 全部 | 对应 μ = exposure·exp(η) |
| 强度（Gamma） | total_loss/claim_count（或总额/次数） | 无 | claim_count | 仅 N>0 | Gamma 不支持零值，必须剔除 N=0 |
| 纯保费（Tweedie） | total_loss | 无（或按需） | exposure（视实现口径） | 全部 | 1<p<2 原生处理零点 |
| — | claim_count/exposure | log(exposure) | exposure | 全部 | **非法组合**：offset 与权重重复计入暴露 |

产品上把"频率/强度/纯保费"做成三个预设卡片，每个卡片锁定合法组合，用户切换时给出该组合的语义解释（"模型假设每单赔款次数服从 Poisson，暴露以 log(offset) 进入线性预测器"）。若用户进入高级模式手工调整，命中非法组合时按钮禁用并显示原因，而不是跑完再报错。需要说明：不同工具的口径细节并不完全一致（例如 sklearn TweedieRegressor 无 offset 参数，H2O 的 GLM 则有 offset_column 与 weights_column），因此"与 sklearn 对照"这一功能必须严格对齐口径（用 sample_weight 模拟、在相同样本范围上比较），否则对照本身会产生误导性差异[9][10]。

**五条口径约束的 UI 落地方式。**

1. **跨 p 的 deviance 不可直接比较**：在 p 网格页与模型对比页固定显示提示"不同 p（含 Poisson/Gamma/Tweedie）的 deviance 不在同一尺度上，仅可在同一 p 下比较模型；p 网格用于选择 p，不用于比较不同家族优劣"。对比表中跨 p 的 deviance 单元置灰，只保留 Gini、标定比与分位 lift 作为跨模型可比指标（并注明 Gini 的相对性：它是相对某基准模型的有序 Lorenz 指标）。
2. **随机切分只回答有限问题**：切分页把"随机切分"与"时间切分"并列，随机切分下方固定文案："随机切分估计的是同一时期内的样本外表现，不能回答跨年度稳定性、通胀影响与费率变动后的组合迁移问题"。若数据含日期字段，则时间切分为可选并推荐；若不含日期，显示："本数据无时间字段，无法做时间验证；若用于申报论证，请补充按事故年/承保年的数据"。这正是 freMTPL2 类公开数据的实际限制——它一行只有一年暴露、无日期，因此无法做时间切分。
3. **后验费率不能塞进先验协变量**：在因子选择页固定警告：" Bonus-Malus、已发生赔款次数、赔付额等后验（经验评级）变量不得作为先验定价协变量混入；若数据含此类字段，请显式标注为后验并移出候选因子"。并提供"疑似后验字段"的关键词扫描提醒。
4. **恒定 phi 需诊断**：诊断页固定输出 phi 估计（deviance/Pearson/ML 三种口径，H2O 亦提供这三种选择[9]）与"残差 vs 拟合值""残差 vs 各因子"图，并在 phi 随拟合值呈系统趋势时告警："离散参数非常数，方差假设可能不成立，考虑调整 p 或检查遗漏的异方差来源"。
5. **稀疏水平与完全分离**：某水平暴露占比过低或某水平零赔款时，显示"该水平估计不稳定，SE 偏大，建议合并或设信度折扣"，而不是静默给出极端相对数。

## 六、风险、合规与路线图：三阶段与退出标准

**本地部署的价值在隐私与可审查，风险在误用与"看起来合规"。** 数据不离本机意味着无需处理跨境与第三方数据处理协议，也让精算师敢于用真实保单数据试模型；同时本地运行让每一步都可被审查。误用风险有三类：一是把 MVP 的统计结论直接当作申报材料（需在产物中固定声明边界）；二是把随机切分结果当作稳健性证据（用 UI 文案约束）；三是把"标注提醒"理解为已通过公平性审查（明确写出"本工具不做合规判定"）。监管可接受性边界是：MVP 的定位是分析工具，不是费率执行系统，因此不承担费率法下的"费率不得过高、不足或不公平歧视"的判定责任，但为承担该责任的人提供证据材料[5]。

**从 MVP 到"可申报费率工具"的差距清单（可作为后续决策依据）。** 治理侧：缺模型清单的跨项目汇总、缺审批流与签字、缺定期重测与漂移监控、缺第三方模型与数据的供应商评估记录。方法侧：缺时间维度的稳定性验证、缺费率影响与组合迁移分析、缺与现行费率表的衔接与过渡规则、缺敏感性与情景分析的标准模板。工程侧：缺权限与审计日志、缺高可用与性能保障、缺 ONNX/PMML 等标准导出（Akur8 已把 ONNX 导出做成能力[3]）。这三条差距里，治理侧最难也最值钱，方法侧最容易被低估。

**三阶段路线与退出标准。**

![三阶段路线图](glm_pricing_mvp/figures/fig3_roadmap.png)
*图 3：三阶段迭代节奏与退出标准。数据来源：本文路线设计*

| 阶段 | 周期 | 交付重点 | 退出标准（可判定） |
|---|---|---|---|
| 阶段 1：MVP 自助建模 | 0–10 周 | P0 全量；本地 Streamlit；六层架构；快照机制 | 8 条 P0 验收全绿；陌生精算师在无文档情况下 30 分钟内从 CSV 跑出费率表与诊断包；五条口径约束均有 UI 落地的禁用态或警告 |
| 阶段 2：可复核·可申报 | 8–22 周 | P1 全量；报告模板；纯度/稀疏；疑似代用变量标注；时间切分（有日期数据时） | 同一 config+同一数据在两台机器上重跑，系数与指标差 <1e-6；任一费率数可追溯到 config 哈希与数据行过滤台账；因子增减有前后对比记录 |
| 阶段 3：服务化·生态 | 20–36 周 | project store 抽象、FastAPI 服务化、契约冻结、外挑战者导入、可选 glum/H2O 引擎 | 不变契约通过合约测试；FastAPI 与 Streamlit 共用同一 fit() 得到一致结果；导出物 schema 有版本与迁移说明 |

阶段 1 与阶段 2 有并行窗口（第 8–10 周），用于把阶段 1 的真实使用反馈前置进阶段 2 的设计，避免"做完再改"。

## 七、验收标准总表：把"能跑通"与"口径正确"分开

**两类验收必须分开治理。** "能跑通"是工程正确性，可用常规自动化测试覆盖；"口径正确"是精算正确性，错了跑得再顺也是错的，必须用数值断言与不变量检验。下表每条都可自动化或半自动化。

| 编号 | 类别 | 验收项 | 可证伪检验（失败条件） | 优先级 |
|---|---|---|---|---|
| T1 | 能跑通 | 上传 678k 行 freMTPL2freq 并完成 Poisson 频率拟合 | 5 分钟内未完成或内存溢出 | P0 |
| T2 | 能跑通 | 三族（Poisson/Gamma/Tweedie）均能收敛并产出系数表 | 任一族在标准数据上非正常退出 | P0 |
| T3 | 能跑通 | 导出费率表 CSV、诊断 PNG、摘要报告、数据字典、config 快照 | 任一产物缺失或无法打开 | P0 |
| T4 | 能跑通 | 非法输入（缺列、负 exposure）被拦截且不崩 | 出现未捕获异常栈 | P0 |
| T5 | 能跑通 | 快照一键重跑成功 | 重跑失败或产物缺失 | P0 |
| T6 | 能跑通 | 大基数类别（>500 水平）不导致界面卡死 | 交互超过 10 秒无响应 | P1 |
| C1 | 口径正确 | 与 sklearn TweedieRegressor/Poisson 系数对照 | 同口径下最大相对差 >1e-4（或超出既定容差） | P0 |
| C2 | 口径正确 | offset 语义：Poisson 下 μ=exposure·exp(η)，对数似然含 offset | 去掉 offset 后系数变化方向与理论不符 | P0 |
| C3 | 口径正确 | Gamma 权重：使用 claim_count 加权且仅 N>0 | 权重为 0 或 N=0 行被纳入 | P0 |
| C4 | 口径正确 | 四组合防呆：非法 offset+权重组合不可提交 | 存在可提交的非法组合 | P0 |
| C5 | 口径正确 | 基准水平显式确认：未确认不得拟合；rebase 后每单保费不变 | 出现程序默认基准；rebase 后保费变化 >1e-6 | P0 |
| C6 | 口径正确 | 因子还原：由系数与基准水平重建的线性预测器与模型预测一致 | 最大相对差 >1e-8 | P0 |
| C7 | 口径正确 | 标定比：总体 predicted/observed 在留出集上接近 1 | 偏离超过预设容差（如 2%）且未告警 | P0 |
| C8 | 口径正确 | Gini/lift 单调性：分位 lift 随风险分位单调不减（允许统计波动内） | 出现系统性倒挂且无解释 | P0 |
| C9 | 口径正确 | p 网格：剖面曲线在 p→1 与 p→2 边界行为符合理论，最优点可复现 | 同数据同配置最优点漂移 | P0 |
| C10 | 口径正确 | deviance 同 p 可比、跨 p 不可比：UI 中跨 p 比较被置灰 | 存在可点击的跨 p deviance 比较 | P0 |
| C11 | 口径正确 | 恒定 phi 诊断：残差呈系统趋势时触发告警 | 构造的异方差数据未触发告警 | P1 |
| C12 | 口径正确 | 过滤台账守恒：原始 = 保留 + 各规则滤除（行数与暴露） | 数量不守恒 | P0 |
| C13 | 口径正确 | 随机切分文案：无日期数据时提示无法做时间验证 | 文案缺失 | P1 |
| C14 | 口径正确 | 后验变量提醒：输入 Bonus-Malus 类字段时给出警告 | 未告警 | P1 |
| R1 | 可复现 | 配置快照可复现：同 config+同数据两次运行，系数与指标一致 | 差异 >1e-6 | P0 |
| R2 | 可复现 | 快照含环境信息与哈希清单，可校验未被篡改 | 校验失败或信息缺失 | P0 |
| R3 | 可复现 | 费率表头部嵌入 config 短哈希 | 缺失或与实际不符 | P1 |

自动化策略：T1–T5、C1–C9、C12、R1–R2 纳入 CI（可用 freMTPL2 的小样本子集加速）；C10、C13、C14 用 UI 快照测试；C11 用构造数据触发；R3 用产物解析校验。建议把 C 类验收设为"阻断级"——任何一条不过不得发版，T 类为"质量级"，R 类为"治理级"。

## 八、结论与决策建议

**最该投入的不是新算法，而是口径层的工程化。** 原型的统计能力已经超过 MVP 所需，继续加模型（GAM 投影、boosting、信度）带来的边际价值低于把 offset/权重、基准水平、p 比较、phi 诊断这四件事做成不会出错的交互。原因是前者错了可以换，后者错了会静默产出错误的费率表，而错误费率表的代价远超开发成本。

**产品叙事要克制。** 对外表述建议统一为"本地运行的 GLM 费率分析工作台"，避免"AI 定价""自动建模""可申报"三类措辞。商业平台在部署与治理上的投入是多年量级的，MVP 的竞争力来自"数据不出本机 + 每次运行可复现 + 口径选择可解释"，而不是功能数量的追赶。

**三条需要提前做的决策。** 第一，是否引入 glum/H2O 作为可选引擎：建议阶段 2 再评估，且默认引擎始终是手写 IRLS，第三方仅作对照。第二，是否做时间切分：取决于目标用户能否提供含日期的数据，若能，它的价值高于任何其他 P1 功能。第三，合规投入的边界：NAIC 与 EIOPA 的要求意味着"记录留存与可追溯"会持续加码，快照机制从 P0 起步是低成本的对冲[5][6]。

## 引用来源

[1] https://www.wtwco.com/-/media/wtw/solutions/products/pricing-software-radar-us.pdf?modified=20200518103950
> "Radar provides an end-to-end, governed, audible solution that you can rely on. Open-source tools rarely provide this."

[2] https://earnix.com/assets/earnix_price-it-(1).pdf
> "Earnix Price-It provides comprehensive, end-to-end model management workflow including building models, orchestration, deployment, and monitoring."

[3] http://www.akur8.com/news/akur8-extends-its-proven-glm-approach-to-gbms-from-exploration-to-production
> "Each deployed model is versioned when it is refitted, and scoring is safeguarded against input outside of the model's training range. Models can be exported in ONNX."

[4] https://www.guidewire.com/pl/products/core-products/insurancesuite/pricingcenter-insurance-pricing-software
> "Guidewire PricingCenter provides a single source of truth for pricing and rating, and shifts your expert teams from process coordination to a more profitable pricing strategy."

[5] https://vdf.ai/blog/naic-ai-model-bulletin
> "for predictive models it asks for an inventory, detailed documentation, and assessments of interpretability, robustness, reproducibility, traceability, drift and auditability"

[6] https://www.eiopa.europa.eu/eiopa-publishes-opinion-ai-governance-and-risk-management-2025-08-06_en
> "The proposed framework ... includes data governance, record-keeping, fairness, cyber security and explainability and human oversight considerations."

[7] http://www.guidewire.com/about/press-center/press-releases/20251028/guidewire-unveils-pricingcenter-a-unified-pricing-and-rating-application-that-accelerates-product
> "Supporting sophisticated modeling capabilities including lookups, rating tables, formulas, Generalized Linear Models/Generalized Additive Models (GLM/GAM), modern machine learning (ML)"

[8] https://glum.readthedocs.io/en/stable/getting_started/getting_started.html
> "Accepted strings are 'normal', 'poisson', 'gamma', 'inverse.gaussian', and 'binomial'. You can also pass in an instantiated glum distribution (e.g. glum.TweedieDistribution(1.5) )"

[9] https://h2o-release.s3.amazonaws.com/h2o/master/36/docs-website/h2o-r/docs/reference/h2o.glm.html
> "offset_column = NULL, weights_column = NULL, family = c('AUTO', ..., 'poisson', 'gamma', 'tweedie', ...), tweedie_variance_power = 0, dispersion_parameter_method = c('deviance', 'pearson', 'ml')"

[10] https://scikit-learn.cn/1.8/modules/generated/sklearn.linear_model.TweedieRegressor.html
> "power=0 Normal; 1 Poisson; (1,2) Compound Poisson Gamma; 2 Gamma; 3 Inverse Gaussian... fit(X, y, sample_weight=None)"

[11] https://cran.r-project.org/package=tweedie/vignettes/tweedie.html
> "For 1<ξ<2, Tweedie distributions can be represented as a Poisson sum of gamma distributions. These distributions are continuous for Y>0 but have a discrete mass at Y=0."

[12] https://cran.ma.ic.ac.uk/web/packages/cplm/cplm.pdf
> "The package also implements the Gini index based on an ordered Lorenz curve, which is better suited for model comparison involving the compound Poisson distribution."

[13] https://cran.r-project.org/web/packages/TDboost/
> "It is capable of fitting a flexible nonlinear Tweedie compound Poisson model (or a gamma model) and capturing high-order interactions among predictors."

[14] https://www.openml.org/d/41214
> "The dataset freMTPL2freq contains risk features for 677,991 motor third-part liability policies (observed mostly on one year)."

[15] https://www.casact.org/zh-TW/cas-approach-race-and-insurance-pricing
> "第 1 部分 - 偏見類型､歸咎於受保護群體以及簡單的公平性測試; 第 2 部分 - 高級公平性測試､偏見緩解和非建模考慮因素"

[16] https://docs.streamlit.io/knowledge-base/using-streamlit/avoid-full-script-reruns
> "In-place UI updates: Streamlit sends delta messages over WebSocket and updates the existing page in place without reloading the browser."

[17] https://www.casact.org/sites/default/files/old/studynotes_8_errata_to_cas_monograph_5.pdf
> "irrespective of the type of deviance measure (i.e. scaled or unscaled), note that the fitted GLM coefficients are those that minimize deviance."

[18] https://pygam.readthedocs.io/en/latest/notebooks/tour_of_pygam.html
> "GAMs with a Normal distribution suffer from the limitation of an assumed constant variance."

[19] https://www.rdocumentation.org/link/cpglm?package=cplm&version=0.1-2
> "the density of the compound Poisson distribution is not analytically tractable... MCEM or profile likelihood"
