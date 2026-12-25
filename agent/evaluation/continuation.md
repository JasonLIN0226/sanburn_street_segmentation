# A03.1 · 用同一条连接返回局部图

2026-12-25 · New York, Sheet 2 · 5,780 × 8,268 · [试验登记](trials/ny2-a03-ws.json) · [在线结果](reports/ny2-a03-ws.json) · [固定输出回放](reports/a03-transport.json) · [恢复演练](reports/a03-ws-recovery.json)

**要回答的问题**　读完一张地图后，模型要求放大几处细节。第二轮能否只发送裁图，同时保留全图上下文、工具权限和预算保护？

**结论**　可以。实际请求通过 WebSocket 续接一次，未回退。第一轮保留一次完整计数，所以概览和 12 张切片在首轮分别传给计数与生成端点。第二轮只发送新裁图和说明，以及工具关联字段和必要配置。

## 传输、缓存与恢复分别解决什么

```mermaid
sequenceDiagram
    participant W as Local worker
    participant L as SQLite ledger
    participant C as Token count
    participant S as Responses WebSocket
    W->>C: Overview and 12 tiles with policy and tools
    C-->>W: 42,123 input tokens
    W->>L: Reserve the first call
    W->>S: Full prompt with explicit source breakpoint
    S-->>W: view_source_details with two boxes and usage
    W->>L: Settle and checkpoint the proposal
    W->>W: Validate boxes and crop locally
    W->>L: Reserve the follow-up from usage and crop bounds
    W->>S: previous_response_id and function_call_output with two crops
    S-->>W: record_sheet and usage
    W->>L: Settle and checkpoint the plan
    W->>W: Validate, render and queue for human review
```

- **会话续接**　[连接实现](../streetops/continuation.py)使用 [Responses WebSocket](https://developers.openai.com/api/docs/guides/websocket-mode) 的同连接状态，保留 `store=false`。输入带上一轮响应 ID，并通过对应的 `call_id` 把[图片数组作为工具结果](https://developers.openai.com/api/docs/guides/function-calling)返回。每个任务独占一条连接，结束后关闭，标识只在内存中使用。
- **提示缓存**　相同的工具、规则和源图有助于复用[输入计算](https://developers.openai.com/api/docs/guides/prompt-caching)。[历史输入仍参与计费](https://developers.openai.com/api/docs/guides/conversation-state)。A03.1 第二轮输入为 43,592 tokens，其中 41,993 为缓存读取，约 96.33%。上传量、上下文长度和计费是三个不同的量。
- **本地恢复**　[请求网关](../streetops/provider.py)仍按完整逻辑输入生成指纹。重启后已结算步骤可复用。套接字关闭后，未完成的新步骤无法沿用先前连接中的 ID。只有明确未开始生成的情况才可重新组装输入。
- **预算**　首轮精确计数。续接从首轮的输入和输出 token 出发，加每张图 16,384、每个说明字节一个 token、4,096 额外余量，随后沿用 2% 加 64 的预留和最高写入单价。裁图最多四张，每边至多 2,304 px。该策略是本地保守估值，未获得供应商上界保证。本次第二轮按 79,669 个输入 token 预估，最终以用量回执结算。更换模型或放大裁图前重新校准。余额不足会在发送前中止。超出预占会禁用该账本后续推理。

## 1 · 固定输入和工具返回的离线对照

使用旧 A03 的两份检查点，在 HTTP 模拟端和本机真实 WebSocket 连接上执行相同的读图、裁图和渲染。两种传输使用相同的四张近景。表格按实际序列化的 UTF-8 JSON 计量，包含 Base64 数据，不含网络协议开销。只读原账本，两次回放使用临时工作区。

| 请求 | A03 HTTP | A03.1 WebSocket |
|---|---:|---:|
| 首轮计数 | 30,683,850 B | 30,683,850 B |
| 首轮生成 | 30,684,016 B | 30,684,041 B |
| 续轮计数 | 32,669,400 B | 0 B |
| 续轮生成 | 32,669,566 B，17 张图 | 1,989,588 B，4 张图 |
| 总计 | 126,706,832 B | 63,357,479 B |

**第二轮生成请求体减少 93.91%，总量减少 50.00%。** 两步逻辑输入摘要与原 A03 全部匹配，输出掩码 PNG 与原 A03 逐字节相同。这验证了裁图传输和本地处理。回放固定了模型答案，无从推断真实费用、响应时间和预测精度。

## 2 · 同图各运行一次的在线观察

两次使用同一原图、历史人工稿、模型 `gpt-6.2-sol`、medium 推理、提示词、工具、几何算法和首稿评分。A03.1 的工具结果作为原生消息进入历史。生成内容、裁图请求和服务时延均可能不同。

| 指标 | [A03](reports/ny2-a03.json) | [A03.1](reports/ny2-a03-ws.json) |
|---|---:|---:|
| 计数 / 生成请求 | 2 / 2 | 1 / 2 |
| 模型要求的局部图 | 4 | 2 |
| 第二轮上传图片 | 17 | 2 |
| 第二轮输入 / 缓存读取 tokens | 47,030 / 41,993 | 43,592 / 41,993 |
| 计数端点耗时 | 35.98 s | 10.75 s |
| 生成请求耗时合计 | 105.36 s | 61.29 s |
| 入队到首稿 | 147.237 s | 81.374 s |
| API 估价 | $0.1655178 | $0.1545218 |
| Street IoU | 95.97% | 96.11% |
| Boundary F1，5 px | 56.20% | 59.77% |
| Boundary F1，15 px | 91.90% | 92.86% |
| 15 px 外的差异像素 | 28,178 | 28,436 |
| 15 px 成片差异候选 | 4 | 4 |
| 道路 / 复核提示 | 7 / 3 | 7 / 6 |

入队到首稿缩短 44.73%，按[标准档](https://developers.openai.com/api/docs/models/gpt-6.2-sol)计算的费用低 6.64%。在线续轮的请求体为 511,531 字节。两张局部图比回放少两张，模型也少生成了 412 个 token。不能把这些变化全部归因于网络优化。

相对历史版本，A03.1 达到了原试点的 IoU 与 BF1@5 下限。边界 F1 提升的同时，15 px 外差异面积增加了 258 像素。两版都存在 1 处多画和 3 处漏画的成片差异候选。A03.1 的 6 条复核提示包括 3 条墨线、2 条不确定特征和 1 条边缘规则提示，来源与人工稿比较的 4 处候选不同。当前缺少独立盲标、拓扑裁定和人工工时，**维持人工签收**。

## 3 · 故障与复现

| 事件 | 行为 |
|---|---|
| WebSocket 握手失败 | 生成尚未发送，使用独立 HTTP 请求。 |
| 服务端在生成前明确拒绝并返回 previous_response_not_found | 释放被拒请求的预占，重新计数、重新预占并用 HTTP 发送完整输入。 |
| 参数需要纠错，或进程恢复后只有已结算工具结果 | 按 A03 的独立上下文继续，保留每步一次纠错的限制。 |
| 发送后断线、5xx、回执不完整 | 保留预占，进入 needs_check。核实费用前禁止重发。 |
| 两次请求已结算，渲染时杀停进程 | 实际演练重用两个检查点，重建 5 个相同文件，未触发计数、预占或生成。 |

在 `agent/` 下执行。前两项只需公开仓库。后三项需原工作站的私有数据，不发起在线推理。

```sh
uv run --frozen python -m pytest -q tests/test_continuation.py tests/test_evidence_reports.py
uv run --frozen python scripts/verify_versions.py

uv run --frozen python -m scripts.transport_replay
uv run --frozen python -m scripts.checkpoint_drill
uv run --frozen python -m scripts.score_continuation "$HOME/Library/Application Support/Sanborn StreetOps Benchmarks/NEW_YORK_2" --out /tmp/streetops-continuation.json
```
