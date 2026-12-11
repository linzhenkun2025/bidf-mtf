# BiDF-MTF 研究包导航

本项目将一份历史硕士论文的“双向流”构思整理为可理解、可审阅、可运行的研究归档。**当前为私有审阅阶段，不是已发表的 arXiv 论文，也不是原实验复现。**

## 推荐阅读顺序
1. [中文：双向流研究重建与发布说明](双向流研究重建与发布说明.pdf)——19页，直接纳入原图4-3至4-9并补齐背景、双向路径、三辅助任务、勘误、历史证据、相关工作和发布路径。
2. [英文研究稿 PDF](../paper/main.pdf)——研究叙事修订v3，以mention-aware generation为论点，明确任务、方法、完整设置、历史结果和消融讨论。保留7张毕业论文原图和可追溯性；不是新基准实验。
   - [独立审稿整改回应](../evidence/PAPER-REVIEW-RESPONSE.md)、[出版说明与作者确认项](PUBLICATION-NOTES.md)。
   - [v2历史稿](../paper/archive/v2/main.pdf)保留，不能把历史稿当最新版。
3. [可编辑 LaTeX](../paper/main.tex)、[干净源包](../paper/arxiv-source-draft.zip)、[元数据草案](../paper/submission-metadata.json)。源包只含主.tex和使用的图，不含私有学位论文。
4. [参考实现 README](../README.md)及实现差异说明——新写的紧凑PyTorch项目，不是恢复原代码。
5. [arXiv 作者材料清单](ARXIV-CHECKLIST.md)、[官方政策详细研究](arxiv-research.json)。
6. [历史成绩JSON](../evidence/thesis-results.json)、[主张边界](../evidence/claim-boundaries.md)、[相关工作核对](related-work.json)、[六篇全文补充核验](../evidence/paper-v3-reference-audit.json)。

## 原始模型图（本版主要视觉证据）
- [8页原图提取集](毕业论文原始模型图提取集.pdf)：图3-2及图4-3至4-9；原生像素、未超分。
- [来源、页码与修订记录](ORIGINAL-FIGURES.md) / [xref与hash清单](../evidence/thesis-figures.json)。

## 补充说明图（SVG可编辑，不是原图）
- [总体双向流](../assets/architecture.svg)
- [MTF多空间编码](../assets/multi-space.svg)
- [前缀辅助监督](../assets/prefix-supervision.svg)
- [推断期拷贝融合](../assets/copy-fusion.svg)

## 三个层次
- **历史工作**：原PDF封面2021-11-23，原文方法与表5-5至5-9历史成绩。
- **当前重建**：参考代码、概率归一化与回退、明确token/entity规则、工程测试。
- **未来研究**：匹配强预训练基线、多seed、事实性评测、缓存/稀疏刷新和LLM适配。没有被写成已完成结果。

## 发布前须本人确认
英文署名和作者名单；导师/合作者贡献与同意；学校/专利/既往协议的权利；代码与论文许可；arXiv账户及可能的背书。稿件公告是永久记录，不能当成可随时删除的网盘。

当前仓库保持私有。若论文引用代码，最终需在确认权利与许可证后发布可公开访问的版本。
