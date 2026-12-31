# 非寿险费率厘定 GLM 全套交付

> 非寿险费率厘定方向的完整研究交付：从进阶研究到 MVP 产品化，再到最终研究报告与配套图表，并附可运行 MVP 与原型代码。

**在线阅读**：[GitHub](https://github.com/johboby/glm-rate-pricing-research) ｜ [Gitee](https://gitee.com/deepcy/glm-rate-pricing-research) ｜ [GitCode](https://gitcode.com/a313136031/glm-rate-pricing-research)
**详细文档**：[docs/index.md](docs/index.md)

![GitHub](https://img.shields.io/badge/GitHub-johboby-181717?logo=github) ![Gitee](https://img.shields.io/badge/Gitee-deepcy-C71D23?logo=gitee) ![GitCode](https://img.shields.io/badge/GitCode-a313136031-0096FF) ![License](https://img.shields.io/badge/License-MIT-green)

## 项目简介

非寿险费率厘定方向的完整研究交付：从进阶研究到 MVP 产品化，再到最终研究报告与配套图表，并附可运行 MVP 与原型代码。

**关键词**：非寿险 · 费率厘定 · GLM · 精算 · Poisson · Gamma · Tweedie · 研究报告

## 功能特性

- 最终研究报告：方法、文献、口径约束与落地路线完整成文
- 进阶研究：时间切分、GAM 分箱投影、boosting 挑战者、公平审计等专题
- MVP 产品化研究：从研究到工作台产品的功能矩阵与路线图
- 配套可运行 MVP（另见 glm-pricing-workbench-mvp 仓库）与原型代码
- figures/ 收录报告全部图表

## 快速开始

按顺序阅读：`非寿险费率厘定GLM研究报告.md`（最终口径）→ `非寿险费率厘定进阶研究.md` → `非寿险费率厘定MVP产品化研究.md`。

想直接动手可运行配套工作台：见 [glm-pricing-workbench-mvp](https://github.com/johboby/glm-pricing-workbench-mvp)。

## 目录结构

```
非寿险费率厘定GLM研究报告.md            最终研究报告
非寿险费率厘定进阶研究.md               进阶研究
非寿险费率厘定MVP产品化研究.md           MVP 产品化研究
figures/                     报告图表
glm_pricing_mvp/             配套可运行 MVP
glm_pricing_prototype/       原型代码
```

## 常见问题

**三份文档的关系？**

研究报告是唯一对外口径；进阶研究是方法细节与专题扩展；MVP 产品化研究回答如何把方法做成可用的分析工具。

**有可以直接运行的实现吗？**

有。`glm_pricing_mvp/` 目录，以及独立仓库 glm-pricing-workbench-mvp（Streamlit 六页工作台）。

## 相关项目

- [glm-pricing-workbench-mvp](https://github.com/johboby/glm-pricing-workbench-mvp) — Poisson/Gamma/Tweedie 三族 GLM 费率分析工作台
- [product-mvp](https://github.com/johboby/product-mvp) — 产品 MVP 定义、验收文档与构建工具包
- [reproducibility-checklist](https://github.com/johboby/reproducibility-checklist) — 环境/数据/代码/口径/运行方式逐项核查

## 联系与交流

- **公众号**：揽月界（企业介绍与产品动态）
- **邮箱**：samhoclub@163.com
- **微信**：cy321one
- **博客**：https://johboby.github.io/lanyuejie-blog/
- **问题反馈**：提交 [Issues](https://github.com/johboby/glm-rate-pricing-research/issues)，或通过邮箱/微信联系
