# StreetOps 如何使用工业界的 Agent 方法

## 2026-12-26 · 降本实验的工程依据

- [Google Cloud 的 Agent 架构组件](https://docs.cloud.google.com/architecture/choose-agentic-ai-architecture-components)将模型、工具、编排、状态和观测分开考虑。这里用一个有限步骤的 worker、一份 SQLite 账本和严格的工具输入实现。单机试点可以从请求追溯到签收，尚未验证分布式负载或高可用。
- [Anthropic 的上下文工程](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)提出按需读取细节和保留结构化笔记。本项目只复用同图已验证的勘察。图切换、模型或策略变化、位置证据失效时重新读取原始扫描。
- [OpenAI 会话状态](https://developers.openai.com/api/docs/guides/conversation-state)和[前缀缓存](https://developers.openai.com/api/docs/guides/prompt-caching)说明历史上下文仍进入输入核算。把总览转成小型笔记，独立启动绘图。只在需要纠正同一轮提交时使用[连接内续接](https://developers.openai.com/api/docs/guides/websocket-mode)。分别统计请求体、输入、输出和费用。
- [OpenAI 计数接口](https://developers.openai.com/api/docs/guides/token-counting)可在发起生成前检查完整输入。[图像指南](https://developers.openai.com/api/docs/guides/images-vision)描述尺寸和细节级别对视觉 token 的影响。本项目的同尺寸空白图是自建的估算方法，供应商没有承诺替换图像后计数一定相等。保留上浮额度、偏差检查和原图计数回退。
- [OpenAI Agent 评估指南](https://developers.openai.com/api/docs/guides/agent-evals)和[Anthropic 的轨迹与结果区分](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)用于设计两套检查。执行层看步骤、有效参数、重试和耗费，交付层看独立评分的漏画、多画、连通和建筑侵入。文档查阅日为 2026-12-26。

## 2026-12-26 · 把记忆限制在它能回答的问题上

| 工程依据 | 本项目的取舍 | 如何验证 |
|---|---|---|
| [OpenAI 的会话记忆实践](https://developers.openai.com/cookbook/examples/agents_sdk/session_memory)把存档和下一次输入分开。[证据审阅案例](https://developers.openai.com/cookbook/examples/agents_sdk/building_reliable_agents_memory_compaction)区分了跨任务偏好和当前证据。 | 完整回执保存在工作站。下一步只需要本图街道和障碍线索、窗口与原图像素。标注规则进版本库。 | 固定同一批影像，在独立请求中移除笔记，检验文字是否有增益。比较真实 token、费用、时间和地图结果。 |
| [Anthropic 上下文工程](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)介绍轻量引用、需要时读取及结构化笔记。[Agent memory 的组成](https://www.anthropic.com/research/components-of-agent-memory)讨论了持久记忆及它与会话压缩的区别。 | 道路、障碍都绑定图上坐标。疑点直接从本张原始扫描图取证。默认笔记只供本次作业使用。`lean` 可按操作员、原图和原始请求复用同图的有效笔记。 | 换图没有隐式历史。原生裁图可逐个核对坐标与内容，核对两组的有序图片摘要。 |
| [LangGraph 的持久化文档](https://docs.langchain.com/oss/python/langgraph/persistence)区分会话检查点和跨会话存储。 | 复用已有 SQLite 收据，避免引入托管记忆服务或新模型。 | 模拟进程中断。相同任务恢复时不能新增生成、计数或费用预占。 |
| [Anthropic 的 agent 评估指南](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)建议区分执行过程和任务完成后的实际状态。 | 看最终 PNG 是否包含应当连通的街道、是否覆盖建筑或非道路区域。模型文字解释只用于排查。 | 走廊内的路径必须接通，同时覆盖路面主体。合成反例包括一像素断口、绕街区连通、细线和建筑侵入。 |

[实现与限制](tech-stack.md) · [三图实测](../evaluation/sol-memory.md)。这里只复用工程做法，没有调用这些框架或托管记忆产品。现阶段没有证据支持按城市检索历史几何。相邻图的街名或建筑即使相似，也可能出现在完全不同的位置。

## 早期调研 · 从大厂产品到 Sanborn 图幅交付

核对日 2026-12-25。下文区分对外产品、官方演示与企业内部工程案例。公开文档描述了产品接口与案例中的实现，不能由此推出厂商未披露的完整生产栈。日期标注文章发布或更新日，持续更新的手册按查阅日引用。

## 先定义使用者和工作成果

档案数字化团队的操作员把一批历史地图变成可编辑的街道图层。审核员需要定位一个疑似漏标的路口、查看判定依据、修改、签收或退回。后续 GIS 团队需要一份能重建的二值栅格、原图、LabelMe 文件、坐标说明和版本清单。上线决策看**每张合格图的交付成本、人工时间和关键缺陷**。聊天流里的最后一句话无法回答这些问题。

| 公开产品或案例 | 用户看到的产品与已披露的栈 | 对本项目的决定 |
|---|---|---|
| [Esri ArcGIS，12 月 22 日](https://www.esri.com/arcgis-blog/products/developers/developers/introducing-the-arcgis-agentic-developer-toolkit-livestream-recap) | Location Services 与 Enterprise MCP 已正式提供。一个提供位置服务，一个可对接组织 GIS 内容与自定义地理处理。开发套件另有文档 MCP 和开发技能。 | 让地图成为主要操作界面。给模型的是裁图和道路几何工具。已有有效地理参考时保留坐标系，无地理参考时输出像素成果。只有出现跨客户端调用需求时再扩展 MCP。 |
| [Google Maps Platform Geospatial Analytics Playground，12 月 15 日](https://cloud.google.com/blog/products/data-analytics/build-geospatial-ai-agents-with-adk-skills-on-google-cloud) | 官方案例按数据集分配 ADK agent，技能约束方法，按领域检索文档，串接 BigQuery、Cloud Storage、Gemini 影像分析及空间渲染。 | Sanborn 目前只有一个标注领域。把街道政策、分块观察、全局合并、复核分开版本化。有限的政策文本可直接装入上下文，无需先运维向量库。 |
| [OpenAI ChatGPT Work Data agent，9 月 10 日](https://openai.com/index/put-data-to-work/) 和 [Agents API](https://openai.com/index/introducing-the-agents-api/) | Data agent 使用受管数据连接与现有权限，可交付交互式分析。Agents API 以公开测试版发布，提供托管的 Codex 运行环境和会话能力。 [更新记录](https://developers.openai.com/api/docs/changelog) 还提供独立 outcome evaluator 和有界修订。 | 交付物驱动产品，模型不持凭据或批准发布。使用可独立计量的 Responses 调用及自管状态，保留更换托管运行时的边界。 |
| [Anthropic Managed Agents 架构](https://www.anthropic.com/research/managed-agents) 与 [12 月更新](https://platform.claude.com/docs/en/release-notes/overview) | 分开追加式会话、模型调用循环和工具环境。12 月 9 日增加自定义工具授权策略，12 月 15 日扩展 MCP 调用追踪。 | 作业状态、调用记录、工具执行解耦。每个阶段只挂载允许的工具，执行进程离开后可从已确认的步骤接续。 |
| [AWS re:Invent 总结，12 月 14 日](https://aws.amazon.com/blogs/machine-learning/reinvent-2026-recap-control-ai-costs-and-govern-agent-fleets-with-amazon-bedrock-agentcore-and-strands/) | Bedrock Gateway 当时为受限预览，可在模型请求前做身份与预算管理。AgentCore 的单会话和代理群费用可视化处于预览。Strands Stash 将大输出放在工作区。 | 每次推理前原子预占，确认 usage 后结算。图像与结果落盘，调用日志只记摘要、时长、用量、任务 ID。不能把估算当发票。 |
| [Microsoft Agent Framework 检查点](https://learn.microsoft.com/en-us/agent-framework/workflows/checkpoints) 和 [HITL](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop) | 工作流可保存执行状态，向外部审阅者发出请求，收到响应后继续。 [Foundry 迁移说明](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/workflow) 说明旧门户可视化工作流在 12 月 1 日退役，托管 YAML 路径仍有支持。 | 待审时不占用 worker。批准绑定候选版本和摘要。状态转换用可测试的代码表达。 |
| [Meta 广告排序团队，11 月 18 日](https://engineering.fb.com/2026/11/18/ml-applications/ai-agents-to-scale-ml-innovations-across-ads-ranking-models/) | 内部 agent 管理长实验并按发现、泛化、采用等阶段分别衡量产物，结合效果、成本约束及人效。 | 每阶段有可检查产物。先低成本回放和故障注入，再使用固定图做新推理。 |
| [Stripe Minions 工程案例，2 月 19 日](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents-part-2) | 内部编程 agent 在隔离 devbox 工作。代码定义的 blueprint 交替执行确定性步骤和模型判断，Toolshed 提供 MCP 工具。 | 允许 agent 识别有争议的街道、请求原图细节、修正几何。几何边界、重试次数、预算、图像校验和发布权限由程序控制。 |
| [Salesforce Agentforce Testing Center](https://help.salesforce.com/s/articleView?id=ai.agent_studio_testing_center_evaluations.htm&language=en_US&type=5) | 默认检查回复、子代理和动作断言，可以按需要加入完整性、连贯性和延迟等评分器。 | 每个必做动作都需要可验证的事件。工具选择与地图像素质量分开，耗时单列。 |
| [阿里云百炼 Evolution](https://help.aliyun.com/zh/model-studio/agenteval-introduction) 和 [火山引擎 AgentKit](https://docs.volcengine.com/docs/agentkit/whatisareview?lang=en) | 百炼面向轨迹分析及评估，AgentKit 划分数据、评估器与评估实验。 | 固定样本和版本，把失败变成可重放的合约测试。与只比较最终文本的场景相比，图幅还需原图、标签和交付掩码的关联证据。 |

## 大厂如何做 evaluation

下列代号对应 [45 项指标](../evaluation/matrix.csv) 的方法来源。项目里的指标定义与容差针对 Sanborn 设计，没有统一的厂商认证阈值。

| 代号 | 官方做法与适用范围 | Sanborn 可执行的检查 |
|---|---|---|
| MS | [Microsoft Foundry agent 评估器](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/agent-evaluators) 分开系统级完成度与过程级工具选择、参数准确、执行成功、结果利用。部分评估器处于预览。 | 观察工具参数是否合规、是否确实执行、最终是否有可审阅的产物分别计数。工具输入格式通过不能说明道路判定正确。 |
| G | [Google 轨迹指标](https://docs.cloud.google.com/gemini/platform/models/evaluation/agents) 包括完全一致、保序、无序、精确率和召回率。[新版评估指南](https://docs.cloud.google.com/gemini/platform/optimize/evaluation/agent-evaluation) 给出生成轨迹、评分、归因及模拟工具故障的流程。 | 要求按序完成必要步骤，对可选的局部原图请求保留自由度。遗漏图块、重复请求、503、延迟和不完整响应纳入测试。 |
| ANT | [Anthropic 对评测的拆解](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) 区分 trial、轨迹、环境结果与代码、人工、模型三类评分器，同时区分 pass@k 和 pass^k。 | 像素几何用代码评分，路权与标注政策交专家，模型复核只提供辅助线索。一次成功无法推出重复可靠性。 |
| OA | [OpenAI Evals 迁移](https://developers.openai.com/api/docs/guides/evals) 和 [工作流评估](https://developers.openai.com/api/docs/guides/agent-evals) 说明旧 Evals API 和面板已于 11 月 30 日关闭，可把失败转成可重复用例，迁移示例采用 Promptfoo。 | 将同图、几何、回放与断言纳入版本库和 pytest。图像评分在 Python 内完成，不依赖退役的服务。 |
| AWS | [AWS 发布门禁与在线评分](https://docs.aws.amazon.com/eks/latest/userguide/agents-evaluations.html) 将预定义案例的发布测试与在线抽样评分分开，列出 Strands Evals、Langfuse 或 CloudWatch、AgentCore 等参考栈。 | CI 不持模型密钥。线上监控作业状态、估价、耗时、未决项和失败类型。发布前额外需要冻结的人工集与故障演练。 |
| OPS | [Google Cloud 生产 KPI](https://cloud.google.com/transform/the-kpis-that-actually-matter-for-production-ai-agents) 关注成功任务成本、端到端时长以及审核、撤回负担。 [OpenTelemetry GenAI](https://opentelemetry.io/blog/2026/agent-harness-genai-instrumentation/) 提供跨框架的操作和用量语义。 | 分开每张尝试费用、每张签收图费用、人工活跃时长及等待时间。遥测只输出脱敏字段。 |
| CLA | [Claude 工具与会话权限](https://platform.claude.com/docs/en/release-notes/overview) 和 [隔离设计](https://www.anthropic.com/research/managed-agents) | 签收、读取任意文件、运行命令均不出现在模型工具列表。验证模型输出不会直接改变权限。 |
| PRICE | [GPT-6.2 Sol 计价](https://developers.openai.com/api/docs/models/gpt-6.2-sol)、[请求前 token 计数](https://developers.openai.com/api/docs/guides/token-counting) 和 [严格工具调用](https://developers.openai.com/api/docs/guides/function-calling) | 保持原模型和推理强度可比。固定标准档、按输入长度区分价格，记录缓存与用量。模型迁移前必须更新价目和回归。 |
| CV | [轮廓 F 分数定义](https://www.mathworks.com/help/images/ref/bfscore.html) 与 [边界敏感评测动机](https://openaccess.thecvf.com/content/CVPR2021/html/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.html) | 本项目实现的是指定欧氏容差的 Boundary F1。与边界带的 Boundary IoU 分开命名。 |
| GIS | [Esri 的 GIS 工具场景](https://www.esri.com/arcgis-blog/products/developers/developers/introducing-the-arcgis-agentic-developer-toolkit-livestream-recap) 和 [Sanborn 原有路口提醒](https://github.com/JasonLIN0226/sanburn_street_segmentation/blob/f74d710b92440fc638299cd73f0af5768e562015/workflow/src/junction_checks.py) | 断路、错误连接和图幅出口是本项目的附加质量维度。无人工锚点时不估算路网准确率。 |
| LEG | [上游代码与样本](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/f74d710b92440fc638299cd73f0af5768e562015) 和 [历史审核来源说明](../evaluation/README.md) | 旧审核数字与新版的独立证据分列，错误标注保留可追溯记录。 |
| ALI | [百炼的轨迹评估器](https://help.aliyun.com/zh/model-studio/agenteval-grader) 提供代码与模型两种判定方式，动作循环检测可识别相同参数的重复调用。 | 按同一候选阶段的工具和输入摘要识别重复。排除已保存检查点，不把一次合法的参数修复归为循环。记录重复占比，交人工判断是否冗余。 |
| GC | [Google Cloud Consulting，12 月 18 日](https://cloud.google.com/blog/topics/consulting/fix-production-issues-faster-with-real-time-agent-evaluation) 以 Pub/Sub 异步缓冲，Cloud Run 分发评分，BigQuery 存证，Looker 展示。高负载下加入按调用 ID 防重、并发上限和流量控制。 | 图幅评测器离线独立运行。按任务、试验、扫描稿来源多重去重，同一轮的第二种边界只作诊断。避免评估服务影响工作流。 |

### 为什么要单算缓存

[OpenAI 提示缓存](https://developers.openai.com/api/docs/guides/prompt-caching) 允许在输入文本块标记可复用前缀，图像也可包含在此前缀中。[函数调用](https://developers.openai.com/api/docs/guides/function-calling) 可以保留工具定义和顺序，只收窄允许调用的集合。第三轮把已有图块放在固定前缀，变化的局部裁图置后，逐次检查回执。命中并无保证。

[模型价目](https://developers.openai.com/api/docs/models/gpt-6.2-sol) 在本项目所用标准档短上下文下，每百万 token 的常规输入为 2 美元、30 分钟写入 2.50 美元、12 小时写入 5 美元、读取 0.10 美元、输出 10 美元。计费时四种输入互斥。若只看请求数量，可能错误奖励减少轮次却反复写入整张图的设计。每次开始推理前，用保守的最高写入价、计数余量和输出上限预占。价格快照不自动更新。最终费用以供应商账单为准。

## 为什么这套技术栈适合当前规模

**第一阶段**服务于在一台受控工作站上处理几十张高分辨率图的团队。选择 Python、FastAPI、Pydantic、SQLite WAL、独立 worker、本地文件、OpenCV、Pillow 和 Rasterio。图像处理保持在 CPU 端。原子提交、超时租约、版本摘要与审批记录可以直接测试。HTTP 接口与控制台共享同一状态。引入 OpenTelemetry 和结构化指标便于接入已有运维系统。

**扩容触发条件**是多机同时写入、必须跨主机接管、独立租户或需求超出本地卷。届时迁移到 PostgreSQL、对象存储、OIDC 和独立 worker 池。需要长时跨服务补偿时再评估 Temporal 或托管 Agent Runtime。需要外部 GIS 桌面客户端时，把现有受限操作映射为有权限的 MCP 工具。对当前工程不要宣称已上线这些组件。

## 从旧仓库迁移时保留的能力

基线为 [f74d710](https://github.com/JasonLIN0226/sanburn_street_segmentation/commit/f74d710b92440fc638299cd73f0af5768e562015)。[旧 runner](https://github.com/JasonLIN0226/sanburn_street_segmentation/blob/f74d710b92440fc638299cd73f0af5768e562015/runner.py) 已有图幅切块、429 退避、部分恢复、Initial 与 MAX 分支。Initial 已过滤命令工具，MAX 仍提供命令工具。[渲染器](https://github.com/JasonLIN0226/sanburn_street_segmentation/blob/f74d710b92440fc638299cd73f0af5768e562015/workflow/src/regions.py) 已实现可移动边缘贴合墨线、固定边、道路并集与障碍扣除。这些是领域资产。新工程优先验证渲染一致性，然后改造执行权限、状态、质量证据和人在回路的交付流程。

## 公开 Agent 仓库怎样组织代码

2026-12-25 核对。下表仅比较公开代码结构。项目使用自研工具调用循环，未引入这些仓库作为运行时依赖。

| 公开项目 | 可核对的组织方式 | StreetOps 对应做法 |
|---|---|---|
| [OpenAI Agents SDK for Python](https://github.com/openai/openai-agents-python) | SDK 源码、示例、单元与集成测试分开，提供文档、贡献指南、锁文件与变更记录。 | [运行包](../streetops/)、[内置示例](../streetops/example/)、[测试](../tests/)、[变更记录](../CHANGELOG.md)与[贡献说明](../../.github/CONTRIBUTING.md)分别维护。演示和 CI 不需密钥。 |
| [Anthropic Claude Agent SDK for Python](https://github.com/anthropics/claude-agent-sdk-python) | 测试与端到端验证分开，示例和变更记录随源码提供。 | 校验与账本测试使用合成输入。传输使用本机服务回放，浏览器与打包进程各有独立测试入口。 |
| [Google ADK Recipes](https://github.com/google/adk-recipes) | 参考实现、文档、协作指南、锁文件和仓库级自动检查共同维护。 | 新应用在单独的 [agent 目录](../)运行，和原工程共存。仓库根级 [CI](../../.github/workflows/streetops.yml) 指向该目录。 |

**本项目额外保留的证据**　[版本索引](../evaluation/versions.json)把每轮试验关联到完整 Git 提交。CI 从当时的代码、提示词与依赖锁重建工作流指纹，并验证试验文件和报告没有被后续版本覆盖。私有原始数据需要留在授权环境，因此公开交付包括可跑的 Camden 示例、协议和脱敏数值。无法从这些数值重新生成纽约人工标注。

[OpenAI 会话状态](https://developers.openai.com/api/docs/guides/conversation-state)、[WebSocket 模式](https://developers.openai.com/api/docs/guides/websocket-mode)和[返回图片的工具调用](https://developers.openai.com/api/docs/guides/function-calling)用于 A03.1。保留独立 HTTP 路径，避免套接字断开后错误复用临时响应 ID。见[实测与故障边界](../evaluation/continuation.md)。
