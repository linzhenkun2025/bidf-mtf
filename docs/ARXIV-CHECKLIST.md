# arXiv 发布检查单（作者审阅）

## 结论
个人作者可以发布，投稿免费；不强制当前学术机构，但身份必须真实，首次进入某投稿领域可能需要 endorsement。arXiv 是内容审核的预印本平台，不是同行评审期刊，不能保证接收。[官方：注册](https://info.arxiv.org/help/registerhelp.html)、[身份与挂靠](https://info.arxiv.org/help/policies/identity_and_affiliation.html)、[endorsement](https://info.arxiv.org/help/endorsement.html)、[审核](https://info.arxiv.org/help/moderation/index.html)。核验日期：2026-12-10。

本项目不是“上传后即发”的状态：英文稿目前是作者审阅草稿，历史成绩未复跑，作者名单与权利未确认，尚未登录/提交 arXiv，未获得 arXiv ID。

## 最小材料
- [ ] 本人 arXiv 账号和已验证邮箱；可选 ORCID。
- [ ] 完整真实作者名单与挂靠。历史毕业论文单位与当前任职单位不要混淆。
- [ ] 作者/导师/贡献者审阅与同意，确认学校使用授权、专利或在先合同允许所选分发许可。
- [ ] 定稿 `main.tex`、全部图片、引用、必要样式，清理不使用的文件。
- [ ] 标题、ASCII 摘要（系统长度限制）、主分类（本工作优先考虑 `cs.CL`）、合理 cross-list、comments。
- [ ] 论文许可证。arXiv 非排他分发许可或可选 CC 许可是公开且不可撤销的授权，须作者决定。
- [ ] 系统要求时的 endorsement；先联系认识的导师/领域熟人，不群发。
- [ ] 若稿件引用代码：将私有 staging 仓库改为公开可访问的版本，先解决代码许可证。

来源：[源文件](https://info.arxiv.org/help/submit_tex.html)、[元数据](https://info.arxiv.org/help/prep.html)、[分类](https://arxiv.org/category_taxonomy)、[提交协议](https://info.arxiv.org/help/policies/submission_agreement.html)、[许可](https://info.arxiv.org/help/license/index.html)、[代码链接格式](https://info.arxiv.org/help/policies/format_requirements.html)。

## 项目特有的研究门槛
- [ ] 不继承“首创双向学习”或 SOTA 说法，讨论 Dynamic Entity / CycleGT / Structural Preservation / JointGT 等先例。
- [ ] 历史数字写明 `thesis-reported / not rerun`，保留负向结果与基线来源区别。
- [ ] 修正 WebNLG BART 差距：1.90 BLEU points（原文0.19错误）。
- [ ] 拷贝mask后重归一化、全mask回退与token/entity对齐有明确契约。
- [ ] toy验证不能代替数据集实验。若要写实证收益，必须真正跑匹配设置与强预训练基线。
- [ ] 过平滑“已被缓解”的因果结论必须有诊断，CS不能代替关系正确性。

## 操作流程
1. 作者审核草稿与权利；确定是透明历史技术报告还是新增实证研究稿。
2. 本地编译并核对源包，在 arXiv 系统内预览编译结果；Tectonic本地编译不保证远端编译行为完全一致。
3. 本人注册/登录并验证邮箱，按要求完成 endorsement。
4. 上传源包，选择主文件，填写元数据、分类及许可，最终检查后提交。
5. 留意审核邮件。通过后按公告排期获得编号和 DOI；没有提前分配编号或回溯发表日期。
6. 公告后可做替换版本或 withdrawal 标注，不能像网盘一样整体删除。

官方：[提交概览](https://info.arxiv.org/help/submit/index.html)、[排期](https://info.arxiv.org/help/availability.html)、[撤回](https://info.arxiv.org/help/withdraw.html)、[第三方提交](https://info.arxiv.org/help/third_party_submission.html)。

## 只需作者补齐
1. 英文名是否 `Zhenkun Lin`；最终作者名单、导师/合作贡献者与同意情况。
2. 毕业论文或专利的公开分发权利、代码许可证、论文许可证。
3. arXiv账户/endorsement状态；不要把密码或token贴进聊天。

在这些信息确认前，保留私有GitHub审阅仓库，不实际投arXiv或授予开放许可证。
