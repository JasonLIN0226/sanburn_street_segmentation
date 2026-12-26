# StreetOps 的技术栈与设计依据

**项目定位**　面向历史地图数字化的视觉 Agent。操作员上传扫描图，Agent 提出街道几何，复核员更正并签收，GIS 人员拿到可校验的街道图层。当前在单机运行。下面把直接使用的组件、借鉴的工程做法和实测分开。公开资料核对至 2026-12-25。

## 续接与缓存

A03.1 使用 [websockets 的同步客户端](../streetops/continuation.py)维持单个任务的 Responses 连接，HTTPX 负责首轮计数和独立请求。第二轮发送带 `call_id` 的图片工具结果。固定四张裁图时，续轮生成 JSON 减少 93.91%。实际 NY2 新推理请求两张近景并保留 41,993 个缓存读取 token。[传输记录与费用边界](../evaluation/continuation.md)

A03.3 首次把多批原图放在同一连接内，只有第一批有显式缓存标记。A03.3.1 在大图的分组路线启用 30 分钟隐式缓存，同时保留首批标记。按 [OpenAI 缓存说明](https://developers.openai.com/api/docs/guides/prompt-caching)，隐式标记可以跟随最新的合格工具结果。小图和独立阶段仍用显式模式。传输量按请求体字节计，缓存读取率按各次缓存读取 token 之和除以各次输入 token 之和计。命中率和最终费用以返回用量为准。

## 两项可复查的工程结果

1. **从调用记录定位浪费**。A02 的一次补救估价 $0.1482。离线重放发现，保留额外的非道路观察为待审项，就能通过完整道路校验，且地图 47,789,040 个像素与补救后逐点一致。A03 修正校验规则、复用图像前缀并限制后续工具。相同纽约图上，A02 到 A03 的请求从 3 次变成 2 次，输入缓存读取占比从 1.86% 到 47.10%，API 估价从 $0.4238 到 $0.1655，入队至首稿从 182.33 到 147.24 秒。两版各运行一次。还有内缘处理和模型输出变化，不能拆出单项因果效应。[费用与回放](../evaluation/results.md)
2. **恢复流程有可验证的结果**。用 A03 两个真实工具检查点做离线故障演练。第二个 worker 接续已完成的步骤，生成、计数和费用预占各新增 0 次。掩码、LabelMe、复核文件、清单和备用边界 5 个文件逐字节一致。支付状态不确定时先核账，避免盲目重发。[恢复证据](../evaluation/reports/recovery.json)

## 哪些技术真正在运行

| 环节 | 实际技术与代码 | 借鉴的公开做法 | 对项目的作用与证据 |
|---|---|---|---|
| 多模态工具调用 | Python 3.12、[HTTPX 与 OpenAI Responses API](../streetops/provider.py)、`gpt-6.2-sol` / medium、[Pydantic v2 与严格 JSON Schema](../streetops/contracts.py) | [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling) | 模型选择局部放大或提交整图。服务端另查坐标、重复请求、观察覆盖和几何关系。A03 读完 12 个图块，请求 4 个放大区并提交 7 条道路。 |
| 流程编排 | [VisionAgent](../streetops/agent.py) 自研的有界 Python 工作流、工具允许列表、分阶段策略 | [Stripe Minions 的 Blueprints](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents-part-2) | 模型做街道判读，代码负责切图、校验、渲染和停止条件。固定的判断步骤可以单独离线测试。六种工具分阶段开放。A03 只实际使用两种。 |
| 上下文与成本 | [共享图像前缀、显式缓存断点](../streetops/agent.py)、[计数预检](../streetops/provider.py)、[SQLite 费用账本](../streetops/store.py) | [OpenAI Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching) 与 [AWS Bedrock Gateway 的预算控制](https://aws.amazon.com/blogs/machine-learning/reinvent-2026-recap-control-ai-costs-and-govern-agent-fleets-with-amazon-bedrock-agentcore-and-strands/) | A03 第二次输入的 47,030 个 token 中读取缓存 41,993 个。每次请求先预占，按 usage 结算，未知金额保留预占。缓存写入也计费。A03 预检耗时 35.98 秒，是能量化的工程取舍。 |
| 持久任务 | [SQLite WAL、幂等键、租约与心跳](../streetops/store.py)、[独立或内置 worker](../streetops/worker.py)、本机文件系统 | [Microsoft Agent Framework 检查点](https://learn.microsoft.com/en-us/agent-framework/workflows/checkpoints) | 请求签名匹配才复用已确认结果。隔离回放中，4 个同键并发提交只创建 1 个任务、执行 1 次。[打包演练](../evaluation/reports/packaged-smoke.json) |
| 视觉与 GIS | [NumPy、OpenCV、Pillow](../streetops/render.py)、[路口](../streetops/junctions.py)、[边界处理](../streetops/surface.py)、[Rasterio 与文件校验](../streetops/artifacts.py) | [Esri 地图工具实践](https://www.esri.com/arcgis-blog/products/developers/developers/introducing-the-arcgis-agentic-developer-toolkit-livestream-recap) | 模型只提交结构化几何。CPU 在原分辨率生成图层。Camden 六组配对中，渲染中位数从 1.015 到 0.470 秒，49,342,500 个像素一致。该收益限于渲染阶段。只在有有效地理参考时另交 GeoTIFF。[渲染证据](../evaluation/reports/render.json) |
| 产品与签收 | [FastAPI、Uvicorn](../streetops/api.py)、[原生 JavaScript 模块与 Canvas](../streetops/web/workspace.js)、角色权限、版本与 SHA-256 绑定 | [Microsoft 人工介入](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop) | 待审时释放 worker。复核者可定位、画改、撤销和退回。只有已批准的准确版本能导出。审批、修订、导出流程用隔离浏览器测试验证。真实图尚无人工签收耗时。 |
| 评估与观察 | [离线评分](../streetops/evaluation.py)、[过程事件、Prometheus 文本指标](../streetops/metrics.py)、OpenTelemetry SDK 与可选 OTLP、pytest、Playwright、Ruff、uv、Docker Compose 配置 | [Anthropic 的结果与轨迹评估](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) 和 [Microsoft 工具评估](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/agent-evaluators) | 几何、工具、成本、恢复、人审分别看。[45 项试点定义](../evaluation/matrix.csv)保留原口径，新增[成片差异复核](../evaluation/review-v2.md)。缺少的人工结果留空。当前证据来自本地进程，未验证集群和云端遥测。 |

## 当前首稿的生成过程

```text
原图 → 总览与重叠切片
       ├─ 1–8 块     在同一轮读图，按需补充局部图，再提交 record_sheet
       ├─ 9–12 块    分批 record_source_batch → 按需补充局部图 → submit_roads
       └─ 更大的图   分阶段观察和规划
                     ↓
几何校验 → 原图分辨率渲染 → 首稿与风险清单 → 人工修订、签收 → 校验导出
                            ├→ 可选视觉复核 → 新的待审候选
                            └→ 离线评分进程对照人工审核稿
```

- `compact` 只支持 Initial，输入限 12 个图块。A03.8 沿用 9–12 块图在同一会话内分批读图的机制。每批至多四块，按本块范围验证坐标。每个阶段只开放对应工具，已接受的笔记保存在完整的本地请求中，正常续接只确认切片 ID。按 1–4、5–8、9–12 块分别允许至多 1、2、5 轮局部放大，每次最多 4 处。工具的参数补救另有上限。普通分阶段路线用 `record_source_batch`、`view_source_details` 和 `submit_roads`。在这条路线中，MAX 调用 `record_review_batch`、`review_sheet` 做模型复核。MAX 仍需人工签收。
- 9–12 块图使用 [Sketch](../streetops/sketch.py) 标明每条边的起点。有印线的边可以贴合原图。封口和裁切边固定。A03.8 用 `infer_from` 标明缺线处的路口、补宽和出图段。标记随顶点变动按有向端点匹配，保留到轮廓文件和首稿查看器。道路清单可显示推断虚线。它不写入掩码。
- [出口检查](../streetops/exits.py)核对来向、实测宽度、[纸边](../streetops/margins.py)和横向阻挡。标注为推断的段不参加自由端缩短。[连接与留白](../evaluation/context-links.md)分别衡量断路和侵入空地。
- A03.9 已从首稿移除 A03.8.1 的[本地补边](../streetops/context.py)。[历史脚本](../scripts/finish_context.py)仅用于离线复现。通用的贴线、纸边与终点检查仍生效。
- 可选的[视觉自我复核](../streetops/self_review.py)单独读取通过摘要核验的首稿，使用三个分阶段的严格函数工具。它逐块检查、在模型指定区域近看，然后核对每个新增图层的真实像素。以独立 HTTP 请求隔离首稿上下文，复核费用另设上限。原有像素只读，新增区域与原因保存在复核作业中。[Camden 单图记录](../evaluation/camden-self-review.md)同时展示修复、遗漏和新增分歧。
- [街边追踪](../streetops/banks.py)先用方向变化、交汇点与固定边把街道轮廓分段。只在两端都有印线时寻找更连续的路径。[终点检查](../streetops/terminals.py)在双侧笔画同时提前停止时核实空白，保留原封口坐标供人复核。A03.7.3 还检查两条长短不一的印线是否被补成直角。两个末端都能确认才允许移除多余角，直接连接真实线头。最后[渲染](../streetops/render.py)沿各段的法线采样灰度，用动态规划平衡深色笔画、偏离草图的距离和横向跳动。弱线的候选路径把距离惩罚从 0.022 降到 0.0055，只有改善连续性且不破坏已对齐的部分才生效。这个系数只作用于几何搜索。A03.7.3 的三个任务检查了 887 段，弱线规则没有替换任何路径。实际有三段通过了另一项宽范围追线核验。[实验和局限](../evaluation/printed-banks.md)
- [原图坐标检查](../streetops/alignment.py)使用 OpenCV 距离变换衡量街边与墨线的贴合程度。以相邻拐点或一对端点为单位，对可疑位移做有限范围的单轴搜索。只有证据明确、无近似解且通过几何检查时才提交带复核框的修正。[切片审计](../scripts/audit_source_tiles.py)独立检查本地编码后的窗口和原图是否对齐。
- 提示缓存复用输入计算。检查点复用完整工具结果。幂等键防止重复创建同一业务作业。三个机制分别覆盖模型、步骤、任务三个层次。
- 关键保障是本机实现。Stripe、Microsoft、AWS、Esri、Anthropic 是设计参考。当前未接入这些厂商的托管平台，也没有使用 LangGraph、Agents SDK、MCP、向量数据库、RAG 或多 Agent 调度。
- [领域资料与更多公司案例](industry.md)列出产品与工程文章的适用范围。可对照 [A02 的补救重放](../evaluation/reports/offline-fixes.json)、[A03 的回执](../evaluation/reports/pilot-receipts.json)和[恢复脚本](../scripts/checkpoint_drill.py)。

## 验证范围

在同一张开发图上，A03 相比 A02 的 API 估价低 **60.9%**，到首稿时间短 **19.2%**。相对历史流程的 API 估价低 **32.6%**，后者的计时起点不同。15 px 下 A03 与历史版各有 4 处成片差异，原 5 px 边界要求未通过。单图不能证明泛化、少改几处或节省人工成本。保留盲测、人工计时、首稿签收率和每张合格图总成本作为下一轮验收条件。
