from pathlib import Path
import pymupdf, html, json, hashlib, shutil
R=Path(__file__).resolve().parents[1]
PAGES=[
('双向流：把“已经说了什么”写回知识图谱', '''<h1>BiDF-MTF 研究重建与发布说明</h1><p class="lead">从静态图表征，到随生成前缀变化的结构化状态。</p><p>林镇坤 · 基于原硕士论文整理 · 2026年12月</p><div class="callout"><b>一句话理解</b>：模型不只是从图里读取信息来写文本，还会回头读已经写出的内容，判断各个实体“已经说过了吗、后面还要说吗、下一步该说它吗”，再用这个判断辅助后续生成。</div><p>这不是倒着写文章，也不是把文本抽取成一张新的知识图谱。它是图→文的生成流，与文前缀→图状态的理解流。</p><h2>材料与状态</h2><p>原PDF共82页，题为《基于双向流细粒度多空间自注意力网络的知识图谱到文本生成技术研究》。封面实际日期为2021年11月23日；你回忆为2022年的工作，本说明以封面时间为历史锚点。</p><p>本次形成：中文方法说明、英文论文草稿、重画架构图、可运行参考项目，以及arXiv投稿可行性结论。原论文数字只作历史记录，不能当作新代码复现结果。</p><p>原始训练代码与权重尚未找回。当前代码是新写的参考重建。英文稿是作者审阅草稿，未投arXiv、没有arXiv编号。</p><h2>建议如何看</h2><p>先看第2—5页找回idea；再看第6—8页理解公式和证据边界；最后看第9—12页决定实验和发布路径。</p>''',None),
('01｜先补背景：知识图谱为什么难以写成文本', '''<h1>从三元组到自然语言</h1><p>知识图谱通常以“头实体—关系—尾实体”存储事实。例如：<b>CRF Model — used for — Event Detection</b>。图到文本任务要把若干这样的事实组织成一段可读的描述；AGENDA还给一个论文标题，目标是科学论文摘要。</p><h2>生成质量至少有四层</h2><ul><li><b>流畅</b>：句子像自然语言。</li><li><b>覆盖</b>：该提及的实体没有遗漏。</li><li><b>关系正确</b>：没有把谁用于什么、谁优于谁写反。</li><li><b>忠实</b>：没有添加输入无法支持的结论或数值。</li></ul><p>BLEU、ROUGE、METEOR主要衡量与参考文本的词汇重合。CS在原论文里是实体召回覆盖率。覆盖率高不能证明关系正确，也不能证明没有幻觉。</p><h2>原工作面对的三个问题</h2><p><b>粒度过粗</b>：把“Event Detection”整个词组压成一个节点，就难以单独表达Detection与其他词的细粒度联系。</p><p><b>图表征太静态</b>：图编码完后，文本逐步变长，但节点状态不随“已经写了什么”变化。</p><p><b>重复与遗漏</b>：拷贝注意力可能反复选择某些实体、忽略另一些。原文把过平滑作为可能原因，但当前证据不够证明它是唯一原因或已被根治。</p><div class="callout">现代定位：不是“图编码器天然比预训练模型强”，而是“生成过程中可解释的结构化状态，能否帮助内容选择与忠实表达”。</div>''',None),
('02｜MTF：先把知识图谱拆到词级', '''<h1>一套词节点，三种信息交互</h1><p>MTF把实体和标题拆成词节点。位置编码在每个实体词组和标题内部重新计数，避免把实体排列误当成图的天然顺序。</p><h2>三组注意力</h2><ul><li><b>实体内部空间I</b>：同一实体词组内的词互相注意，例如CRF与Model。</li><li><b>全局空间E</b>：所有源词之间交换信息，包括远邻居和不连通实体；它并不只包含“其他实体”。</li><li><b>图结构空间G</b>：三元组连接的实体词之间做关系感知消息传递，使用关系矩阵、反向关系和自环。</li></ul><p>三组输出拼接后投影回统一隐藏维度，再经过残差、层归一化和前馈层。原论文的图分支是关系矩阵的GAT式打分，不宜直接改写成纯dot-product图注意力而不声明。</p><h2>直觉</h2><p>I保存名字本身的组合含义；G保存谁与谁有什么关系；E让图中远处的信息也能互动。三者是归纳偏置，不是三种“知识推理能力已被证明”的结论。</p><p class="small">来源：原PDF第43—47页，正文31—35页；本页配图为重新绘制的概念结构，不是原图恢复。</p>''','multi-space.png'),
('03｜双向流：同一组模块，切换编码与解码角色', '''<h1>不止读取图，还理解生成前缀</h1><h2>正向：图→文</h2><p>GraphTransformer编码图的词节点，绕过文本交叉注意力；TextTransformer用因果自注意力读取前缀，并交叉注意图的静态编码H，输出下一个词。</p><h2>反向：文前缀→图状态</h2><p>TextTransformer编码已经生成的前缀，绕过图交叉注意力；GraphTransformer以图词为query、前缀特征为key/value，得到随前缀变化的图状态D(t)。</p><p>“共享”是指相同的图/文本自注意力与前馈参数被两条路径调用；不需要交叉注意力的路径将其绕过。图状态不是新增的外部知识，也不改变输入三元组的事实。</p><div class="callout"><b>关键区别</b>：普通生成模型的解码状态也会变化；这个工作特别让<b>源图节点状态</b>也显式依赖已生成文本，并将这种状态用于实体提及判断。</div><p>静态图H可缓存；反向D(t)按前缀更新。每步重跑反向流会明显增加计算量。稀疏刷新、缓存和适配预训练模型是后续候选研究，不是当前已完成实验。</p><p class="small">来源：原PDF第48—54页，正文36—42页。</p>''','architecture.png'),
('04｜三类监督：已提及、未来提及、下一实体', '''<h1>最值得保留的是“未来还需不需要说它”</h1><p>在训练中，参考全文用于生成监督标签；模型输入必须仍然只有当前前缀，不能偷看未来词。</p><ul><li><b>A：已提及</b>——前缀里有没有该实体？</li><li><b>B：未来提及</b>——后续参考文本还会不会提到该实体？</li><li><b>C：下一实体</b>——紧接着的输出是不是这个实体？</li></ul><p>A=1、B=1可以同时成立：一个实体已出现，但后面为了首尾呼应还需要再出现。因此不能一见实体出现过就永久压制。</p><p>原论文不存在“实体关系分类”这个辅助任务。三个任务预测的是实体提及状态，不能据此直接称为完整关系推理或文本到图抽取。</p><h2>原文留下了对齐问题</h2><p>MTF拷贝是token级，辅助任务却以entity描述。多词实体、BPE、重叠实体、别名和代词如何对齐并未完全写清。参考项目默认以完整连续span匹配A/B，未来包含紧接着的下一个输出；C明确为下一token命中实体任一surface词。另提供any-token A/B弱变体。这些选择属于重建，不声称是原版训练细节。</p><p>参考代码还提供完整实体span的A/B选项；C的token规则必须单独写清。仅靠精确字符串匹配会漏掉语义上相同的提及。</p><p class="small">来源：原PDF第55页，正文43页；示例为人工构造，不是实验生成结果。</p>''','prefix-supervision.png'),
('05｜公式补齐：让拷贝分布真正是概率分布', '''<h1>历史公式与新实现要分开</h1><p>正向注意力得到a_f；反向C头归一化得到a_b；反向B头按阈值0.5形成keep mask。原文式4-36写为：</p><div class="formula">a_copy = softmax(a_f + β × a_b) × mask</div><p>问题：softmax后乘mask，概率总和可能小于1；如果全部mask，得到全零分布。原文没有明确写归一化与回退。</p><h2>参考重建的显式修复</h2><div class="formula">q = softmax(a_f + β × a_b)<br/>a_copy = normalize(q × mask)<br/>全部mask时：回退到正向拷贝a_f</div><p>padding与标题不作为合法copy位置。同一词在源图多个位置出现时，概率要scatter_add累加，不能用覆盖写入。</p><div class="formula">P(w) = (1-p_copy) × P_vocab(w)<br/>+ p_copy × Σ[源词等于w] a_copy</div><p>完整二分类BCE还包括负类项：−z log p −(1−z)log(1−p)。原文式4-34是简写，不应只训练正例。</p><p>概率再进softmax会压缩差异；logit融合、软mask、校准B头可做新消融。copy mask不限制词表通道，所以不是“绝不会重复”的硬保证。</p><p class="small">来源：原PDF第55—56页，正文43—44页。β原设置0.4；修复行为为本次重建约定。</p>''','copy-fusion.png'),
('06｜原论文到底支持了什么', '''<h1>历史成绩：有价值，但必须诚实标记</h1><p class="warn">以下均为原论文报告值（thesis-reported），本次未独立复跑。原始weights、日志和预测文件未找回。</p><table><tr><th>AGENDA</th><th>BLEU-4</th><th>ROUGE-L</th><th>METEOR</th><th>CS</th></tr><tr><td>Graph2seq</td><td>11.53</td><td>24.36</td><td>17.24</td><td>0.532</td></tr><tr><td>Graph Transformer</td><td>15.30</td><td>27.09</td><td>20.13</td><td>0.610</td></tr><tr><td>BART-Large 文献行</td><td>23.65</td><td>—</td><td>25.19</td><td>—</td></tr><tr><td>MTF</td><td>16.62</td><td>29.45</td><td>21.10</td><td>0.726</td></tr><tr><td>BiDF-MTF</td><td>17.63</td><td>30.81</td><td>22.87</td><td>0.836</td></tr></table><p>相对MTF：BLEU-4 +1.01分、CS +11.0个百分点。相对Graph Transformer：CS +22.6个百分点。BART-Large文献BLEU更高，不能写SOTA。</p><table><tr><th>WebNLG</th><th>BLEU-4</th><th>ROUGE-L</th><th>METEOR</th></tr><tr><td>BART-Large</td><td>63.46</td><td>73.86</td><td>45.49</td></tr><tr><td>MTF</td><td>61.39</td><td>73.26</td><td>43.21</td></tr><tr><td>BiDF-MTF</td><td>61.56</td><td>72.97</td><td>42.91</td></tr></table><p>WebNLG只增加0.17 BLEU分，其他几项反降。原文“距BART差0.19”应改为<b>1.90</b>。不能宣称所有场景、所有指标改善。</p><h2>消融中的反证</h2><p>去掉C时CS从0.788升至0.809；只用反向copy的BLEU4=15.78，低于MTF的16.62。这说明C并非总有益，反向预测也不能直接取代正向生成。</p><p class="small">来源：原PDF第67—71页，表5-5至5-9；部分基线引用文献，不能视为同等条件的新复现。</p>''',None),
('07｜怎么把fancy idea写成可信贡献', '''<h1>收窄主张，比夸大新颖性更有说服力</h1><div class="callout"><b>建议标题与主线</b><br/>BiDF-MTF: Revisiting Prefix-Conditioned Graph States for Knowledge-Graph-to-Text Generation<br/>聚焦“前缀条件图状态 + 提及状态监督 + 拷贝反馈”。</div><h2>不能继承的说法</h2><p>不写“首创双向学习”“首次动态图表征”“已解决过平滑”“全面超过强预训练模型”。动态实体、图重建、coverage、图文循环训练都已有先例。</p><h2>最重要的对照</h2><ul><li>Graph Transformer（2019）：同一任务的直接前身。<a href="https://aclanthology.org/N19-1238/">N19-1238</a></li><li>Entity Modeling（2019）：动态实体记忆，不同于前缀反向图解码。<a href="https://aclanthology.org/P19-1195/">P19-1195</a></li><li>Structural Information Preserving（2020）：图重建辅助目标。<a href="https://aclanthology.org/2020.acl-main.712/">ACL 2020.712</a></li><li>CycleGT（2020）：完整图文循环训练，本工作只是给定图的状态分类。<a href="https://aclanthology.org/2020.webnlg-1.8">WebNLG 2020.8</a></li><li>JointGT（2021）：预训练图文联合表征。<a href="https://arxiv.org/abs/2106.10502">2106.10502</a></li><li>INFINITY（2022）：预训练模型的无监督图文互转。<a href="https://arxiv.org/abs/2209.10754">2209.10754</a></li></ul><p>这些并不意味着idea没有价值，而是需要逐点讲清“结构状态更新在何时发生、监督什么、如何影响生成”。已调研文献中未见完全相同组合，仅为有限范围调研观察，不是全球新颖性证明。</p><p>现代BART/T5基线：<a href="https://arxiv.org/abs/2007.08426">Investigating Pretrained Language Models for Graph-to-Text Generation</a>。</p>''',None),
('08｜参考项目与最低实验清单', '''<h1>先证明实现可靠，再谈科学收益</h1><p>当前项目是紧凑PyTorch参考重建：提供词级图、三空间编码、共享双向路径、三辅助头、训练/生成CLI、toy数据与自动测试。它不是原代码恢复，也不是完整AGENDA/WebNLG结果复现。</p><h2>工程验收</h2><ul><li>最终分布有限且和为1；duplicate source tokens正确相加。</li><li>全部mask有fallback；padding和标题不能误入copy。</li><li>未来参考仅产生标签，不进入prefix encoder。</li><li>共享参数、梯度detach选择与源实体排序规则可测试。</li><li>真实toy训练loss下降；生成可运行。toy不是benchmark证据。</li></ul><h2>最低科学实验</h2><ol><li>固定两个数据集版本/split、词表/BPE、许可和hash；保存评测signature。</li><li>MTF、训练期aux-only、推断期feedback-only、完整BiDF、no-copy；匹配模型与预算。</li><li>至少一个强linearized BART/T5基线；可再加入JointGT式图预训练模型。</li><li>A/B/C消融、hard/soft mask、prob/logit融合、token/span监督、detach/full-grad、刷新频率。</li><li>至少3个随机种子；报告均值波动。实体召回与重复之外补关系事实性及盲评人工子集。</li><li>测延迟、峰值显存、参数量与长度分桶。若继续讲过平滑，需受控深度/MAD等诊断。</li></ol><p>未跑的项目保留“待测”，不填合理猜测数字。适配LLM、稀疏反向刷新是新的研究方向，不能倒填成2021年的成绩。</p>''',None),
('09｜个人发arXiv：能做，但不是一键上传', '''<h1>政策结论：个人作者可行，免费，不保证接收</h1><p>arXiv不硬性要求你现在隶属高校或研究所；身份与挂靠必须真实。它是有内容审核的预印本平台，不是同行评审期刊。</p><h2>三道门槛</h2><ol><li><b>账号</b>：本人账户、可验证邮箱、真实姓名/挂靠。ORCID推荐但不是这里的必备材料。</li><li><b>Endorsement</b>：首次向某领域投稿可能需要活跃作者背书；先找认识你的导师或领域熟人，不能群发请求。</li><li><b>稿件审核</b>：须有专业研究兴趣与实质贡献；老硕士论文不因“是毕业论文”就自动接收。</li></ol><p>本项目以NLP的图到文本为中心，建议先考虑主分类<b>cs.CL</b>；机器学习贡献充分时再考虑cs.LG交叉分类。不是多智能体研究，不应因为“项目”就投cs.MA。</p><h2>材料清单</h2><ul><li>自包含论文：主.tex、全部图、参考文献/必要样式；本地可编译。</li><li>标题、摘要、完整作者名单与真实挂靠、分类、可选comments。</li><li>所有作者同意；确认学校/出版商/专利等协议不限制你授予分发许可。</li><li>选择论文许可证；如系统要求，提供endorsement code和供背书人阅读的稿件。</li></ul><p>GitHub不是投稿必需。若论文引用代码链接，需最终是公开、可访问的研究仓库；private仓库仅适合预发布审阅。</p><p class="small">官方核验日期2026-12-10：<a href="https://info.arxiv.org/help/registerhelp.html">注册</a> · <a href="https://info.arxiv.org/help/endorsement.html">背书</a> · <a href="https://info.arxiv.org/help/moderation/index.html">审核</a> · <a href="https://info.arxiv.org/help/policies/content-types.html">学位论文等内容类型</a></p>''',None),
('10｜源文件、许可与永久记录', '''<h1>先保守发布，避免以后无法收回</h1><h2>格式与权利</h2><p>若用LaTeX写稿，应提交源包而不是只回传LaTeX生成的PDF。带齐图片与引用，不包含.log/.aux等无用中间产物。这里的英文源稿和图可作为起点，最终需在arXiv系统预览并核对编译。</p><p>PDF稿需要可机器读取、嵌入字体；扫描件不能代替论文。源文件要求以官方最新系统为准。</p><p>原学位论文有学校使用授权声明，但这本身不能证明现在可以选择任何公开许可。导师贡献、共同作者、学校协议与原文提及的专利仍需你核实。不要擅自把现公司写成该历史工作的单位。</p><h2>许可证是两个决定</h2><p><b>代码</b>可以选择MIT/Apache-2.0等，但这是公开授权决定，需要作者确认。当前暂保留权利，不宣称已完成开放许可证发布。</p><p><b>论文</b>需要选择arXiv非排他分发许可或可选CC许可。arXiv许可不可撤销，公告后论文不会整体删除；可做替换版本或withdrawal标记，不能当成可随时删除的网盘。</p><h2>时间与账号</h2><p>质量检查通常数日，复杂情形更久，不能承诺某天上线。arXiv编号在公告后分配，不能提前提供或倒推成2021年发表。代理提交有额外要求；最后由作者本人审核与提交最稳妥。</p><p class="small"><a href="https://info.arxiv.org/help/submit_tex.html">TeX提交</a> · <a href="https://info.arxiv.org/help/submit_pdf.html">PDF要求</a> · <a href="https://info.arxiv.org/help/license/index.html">许可证</a> · <a href="https://info.arxiv.org/help/policies/submission_agreement.html">提交协议</a> · <a href="https://info.arxiv.org/help/third_party_submission.html">第三方提交</a> · <a href="https://info.arxiv.org/help/withdraw.html">撤回</a></p>''',None),
('11｜下一步：从研究归档到可信预印本', '''<h1>建议走两条清晰的路线</h1><h2>路线A：历史方法的透明技术报告</h2><p>保留历史方法与数值，但全面标注来源和未复跑状态；公开参考实现及toy验证，说明原代码缺失与重建差异。这是较轻的路线，但仍需有足够研究内容，arXiv接收并无保证。</p><h2>路线B：重建实验后的正式研究稿</h2><p>找回原代码/权重最好；否则固定参考实现，对两个数据集及现代强基线重新实验。把收益集中在实体提及/事实性/成本的可测问题。若新增LLM适配，它是独立新贡献，需新实验验证。</p><div class="callout"><b>推荐</b>：当前先把GitHub作为私有研究归档交付，完整保存正文、图、证据和代码；完成作者/权利/许可确认与基准实验后，再公开仓库并由本人投arXiv。</div><h2>只有你能补齐的核心信息</h2><ul><li>英文署名与最终作者名单；导师/其他贡献者是否应署名及是否同意。</li><li>学校协议、已公开专利或既往发表对公开分发的限制。</li><li>公开代码许可证、论文许可证，以及何时将private改为public。</li><li>你的arXiv账户是否已有、是否具备所需背书；登录/验证码需本人完成。</li></ul><p>不需要提供密码或token到聊天。可以通过官方页面本人登录，之后继续协助核对源包和元数据。</p><p><b>当前已经做的</b>：论文理解、背景重构、公式/历史数字校核、英文草稿、可编辑架构图和参考项目。<b>没有做的</b>：原始基准复跑、开放许可授权、公开论文提交、获得arXiv ID。</p><p class="small">本PDF为研究重建说明，不替代作者审阅或学校/专利权利核实。</p>''',None)
]
# v2: original thesis figures are used as primary visual evidence.
REVISIONS={
  0:[('本次形成：中文方法说明、英文论文草稿、重画架构图、可运行参考项目，以及arXiv投稿可行性结论。','本版v2直接使用毕业论文模型原图：已提取图3-2、图4-3至4-9，并以原图核对中英文描述。重画图只保留为明确标注的说明图，不再代替原始架构。'),('先看第2—5页找回idea；再看第6—8页理解公式和证据边界；最后看第9—12页决定实验和发布路径。','先看背景和方法，再读各原图独立页。每张原图标明图号、PDF页、正文页与原生像素。正文区分原图证据、重建约定和未来研究。')],
  2:[('本页配图为重新绘制的概念结构，不是原图恢复。','图4-3/4-4原图见紧接的独立页；图4-4的E/G标字与正文互换，本文沿用公式的E=外部、G=图结构，并保留原图注明勘误。')],
  3:[('静态图H可缓存；反向D(t)按前缀更新。','原图4-7的反向图输入是Node Embedding+Positional Encoding，而非最终正向编码H；D(t)并非D(t-1)的递归状态更新。原图标四个N，正反向深度允许不同，仅共同低层共享。静态图H可缓存；反向D(t)按前缀重算。')],
  4:[('来源：原PDF第55页，正文43页；示例为人工构造，不是实验生成结果。','来源：原图4-8，PDF第55页／正文43页。已恢复原四实体案例：CRF Model=(1,1,1)，Event Detection=(1,0,0)，SemEval 2011 Task 11与HMM Models=(0,1,0)。这些是原文特定后续文本的监督，不是基准预测。')],
  5:[('原文没有明确写归一化与回退。','原图4-9也未显示重归一化与回退。因此下述修复仅属于参考实现，不应被画成已从原图恢复的操作。')]
}
for index,pairs in REVISIONS.items():
    title,body,image=PAGES[index]
    for old,new in pairs:
        if old not in body:raise ValueError(f'Missing revision target on page {index+1}')
        body=body.replace(old,new)
    PAGES[index]=(title,body,None if index in [2,3,4,5] else image)

MANIFEST=json.loads((R/'evidence'/'thesis-figures.json').read_text())
INFO={f['original_figure']:f for f in MANIFEST['figures']}
FIGURE_NOTES={
 '4-3':'MTF完整结构：左侧三路Internal/Graph/External Entity Attention、Feature Fusion与Add&Norm；右侧文本Self/Cross Attention、Feed Forward、Linear和Softmax & Copy。原图不是仅有三空间的高层框图。',
 '4-4':'保留原图：图结构标E、实体外部标G，与正文公式的E=外部/G=图结构相反。本文以正文公式为准，说明图纠正标签；不修改原像素。',
 '4-5':'蓝色为正向生成、橙色为反向理解；白/灰为GraphTransformer/TextTransformer。四个N标出GraphEnc、GraphDec、TextDec、TextEnc，不能默认所有方向深度相同。',
 '4-6':'按正文公式/脚注，正向图cross旁路，文本cross读Graph Encoder Embedding。原图仍保留子层盒，没有明确停用标志；仅凭图像走线不能确定实际执行。',
 '4-7':'按正文，反向文本cross旁路，输出Text Encoder Embedding；原图子层盒未明确标停用。图側从Node Embedding+Position进入，以前缀特征为cross KV，不能将正向H或上一步D直接更新。',
 '4-8':'原四实体监督：CRF Model=(1,1,1)，Event Detection=(1,0,0)，SemEval 2011 Task 11=(0,1,0)，HMM Models=(0,1,0)。A已提及，B未来提及，C下一实体；B/C需对应后续参考，前缀本身不唯一确定。',
 '4-9':'原图显示反向拷贝beta缩放、与正向拷贝相加、再遮蔽。归一化/全mask回退须另写，不能宣称原图已有；词表通道也不被copy mask硬限制。'
}
def original_entry(no):
    f=INFO[no]
    body=f'<h1>原图 {no}｜{f["title"]}</h1><p class="small">来源：原毕业论文；PDF第{f["pdf_page"]}页／正文第{f["printed_page"]}页。原生像素{f["native_width"]} × {f["native_height"]}。直接提取并保留透明度，未重绘、未超分。</p><p>{FIGURE_NOTES[no]}</p>'
    return (f'原图{no}',body,'@original:'+no)

UPDATED=[]
for index,entry in enumerate(PAGES):
    UPDATED.append(entry)
    for no in {2:['4-3','4-4'],3:['4-5','4-6','4-7'],4:['4-8'],5:['4-9']}.get(index,[]):
        UPDATED.append(original_entry(no))
PAGES=UPDATED
CSS='''body {font-family:sans-serif;font-size:11pt;line-height:1.48;color:#20334b;} h1 {font-size:23pt;color:#15375f;margin:0 0 16pt;} h2 {font-size:14pt;color:#245d88;margin:13pt 0 6pt;} p {margin:7pt 0;} li{margin-bottom:5pt;} .lead {font-size:17pt;color:#527089;} .small {font-size:9pt;color:#61748a;} .callout {background:#edf4fa;padding:13pt;margin:12pt 0;border-left:3pt solid #286f9c;} .formula {font-family:monospace;background:#f0f5f6;padding:10pt;margin:8pt 0;font-size:10pt;} .warn{color:#885b22;background:#fff5de;padding:8pt;} table {border-collapse:collapse;width:100%;font-size:10pt;margin:10pt 0;} th,td{border-bottom:1px solid #bccbd8;padding:7pt 4pt;text-align:left;} th{background:#e8f1f8;} a{color:#236c9c;}'''
doc=pymupdf.open()
for i,(title,body,image) in enumerate(PAGES):
    p=doc.new_page(width=595.28,height=841.89)
    p.insert_text((42,27),f'BiDF-MTF | Research reconstruction',fontsize=8,color=(.3,.4,.5))
    p.draw_line((42,35),(553,35),color=(.7,.8,.85),width=.7)
    # Original figures receive a full dedicated page, preserving readability.
    bottom=770
    if image and image.startswith('@original:'):
        no=image.split(':',1)[1]
        p.insert_image(pymupdf.Rect(42,250,553,770),filename=str(R/INFO[no]['display_image']),keep_proportion=True)
        bottom=239
    elif image:
        rect=pymupdf.Rect(45,538,550,759)
        p.insert_image(rect,filename=str(R/'assets'/image),keep_proportion=True)
        bottom=528
    spare,scale=p.insert_htmlbox(pymupdf.Rect(42,52,553,bottom),body,css=CSS,scale_low=.79)
    if spare<0: raise RuntimeError(f'Page {i+1} did not fit')
    p.insert_text((42,803),f'{i+1:02d} / {len(PAGES):02d}   |   Historical results are not reproduced benchmarks.',fontsize=8,color=(.3,.4,.5))
    print('page',i+1,'scale',round(scale,3),'spare',round(spare,1))
doc.set_metadata({'title':'双向流：BiDF-MTF研究重建与发布说明','author':'林镇坤','subject':'历史方法、参考重建、实验与arXiv发布边界'})
doc.subset_fonts()
doc.save(R/'docs'/'双向流研究重建与发布说明.pdf',garbage=4,deflate=True)
print('Saved',len(doc),'pages')
