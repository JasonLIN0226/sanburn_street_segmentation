# 一张地图怎样变成可签收的街道标注

正常首稿只需要两次视觉判断。重复处理同一文件时，命中经过校验的勘察记录可少做第一次。所有跨图判断都回到新图本身。开发数据只在评分端出现。

```text
原图 ──→ 勘察 ─────────────→ 绘制 ─────────→ 出图 ─────────→ 人工签收
         总览与局部坐标       切片与放大图     原尺寸贴线       版本与导出
           ↕                   │                │
      同图勘察记录              └──调用与账单──────┘
                                                ↓
                           GT v1 ─────────→ 只读离线评分
```

| 职责 | 实现 | 要解决的问题 |
|---|---|---|
| 接单 | [FastAPI](../streetops/api.py)、Pydantic、SQLite WAL | 校验输入、操作员与幂等键。相同提交返回原作业，更换输入却沿用同一键会被拒绝。 |
| 勘察 | [Sol medium](../streetops/agent.py)、[结构化工具](../streetops/sketch.py) | 提取街道与障碍证据，按原图坐标选择至多 4 个局部。可纠正第一轮误判。 |
| 绘制 | Responses API、[工具参数验证](../streetops/contracts.py)、[街道依据](../streetops/policy/evidence.txt) | 只让模型返回有依据的道路多边形。单次无效提交可纠错一次。大于 12 块和 MAX 走分阶段流程。 |
| 出图 | Pillow、NumPy、[OpenCV](../streetops/render.py)、[边界检查](../streetops/surface.py) | 原图坐标贴线、扣除障碍，核验连通性。风险点供人看图，避免按城市写特殊处理。 |
| 复核与交付 | [Canvas](../streetops/web/workspace.js)、[审签和导出](../streetops/artifacts.py)、Rasterio | 可选付费自我复核。人工修改新建版本，签收绑定具体版本。校验 PNG 与 LabelMe 一致，有地理参考时导出 GeoTIFF。 |
| 运行保障 | [worker](../streetops/worker.py)、[事务账本](../streetops/store.py)、[HTTPX 与 WebSocket](../streetops/provider.py) | 任务租约、心跳、可恢复检查点、调用前预留与实际回执结算。计费不明时保留预留，停止自动重发。 |
| 观测和发布 | [指标](../streetops/metrics.py)、OpenTelemetry、Prometheus 格式、[CI](../../.github/workflows/streetops.yml) | 记录费用、耗时、来源覆盖、参数错误和版本。Python 3.12、uv、Ruff、pytest、Playwright 和构建检查支撑单机交付。 |

## 记忆只存下一步真的会用到的内容

| 场景 | 读取内容 | 省在哪里 |
|---|---|---|
| 同一次提交重试 | 同一操作员的幂等记录 | 不重复排队 |
| 同一任务恢复 | 已结算的同一步骤和完整请求指纹 | 跳过已完成的调用与计数 |
| 同图另开任务 | `lean`、`evidence`、`facts` 或 `atlas`。同一操作员和原图，初始勘察请求相同，工作流版本兼容。只读近 24 小时通过验证的勘察记录 | 省一次总览判断。重新绘制，保留人审 |
| 勘察到绘图 | `evidence` 将去重坐标关联到已有视图，优先选原尺寸细节，再按四周余量选图。过滤早期分类、自由文本和裁图问题 | 保留复核位置，让绘图模型依据街边和开口作判断。实测输入缩短，输出增加 |
| 观察摘录 | `facts` 沿用同一位置索引。[确定性筛选](../streetops/sketch.py)保留能回原图检查的短语。无合适摘录则只传坐标 | 抑制分类、问题和绘制建议，让绘图阶段复查街名、宽度、建筑转角。无需增加推理请求 |
| 全图定位 | `atlas` 按阅读顺序发送视图，保留全图和去重坐标。[简写多边形](../streetops/sketch.py)在本地展开为通用计划 | 输出直接写顶点和边的类型，减少重复字段。实验同时裁减了重叠，单项收益未分离 |
| 初稿复核 | [几何检查](../streetops/refine.py)查找折返与交叉。[局部核对](../streetops/focus.py)用同图勘察和草稿找出分歧，只发原图局部与草稿示意 | 每图最多两个单路重画和一次局部核对。按首稿原预算计费，保留接受、拒绝及放弃的记录 |
| 首次处理新图 | 只读本图像素。计数请求可用相同尺寸与细节级别的空白占位图 | 省传输。最终计费仍用模型实际 usage |
| 新图经验 | 当前无自动跨图检索。历史检查语句仅作可选复核提示 | 暂不把相似地名、过去的多边形和参考掩码带进新图 |

A09 及其后续版本兼容指定 A07、A07.1 和 A08 勘察指纹。原始回执留在本地，勘察的类别不会被直接写入 A08 或 A09 的道路清单。[三版十图比较](../evaluation/survey-observations.md) · [查找条件与回退办法](operations.md#用同图记忆做可回退的验证) · [配对检查](../evaluation/evidence-memory.md)

服务端的前缀缓存另行计费。不能从命中率直接推断请求体变小、调用减少或质量提高。工作台的 **Details → Execution trace** 分开记录勘察复用、计数图、请求字节和计费 token。

[GT v1 和配对实验](../evaluation/efficiency.md) · [技术依据](industry.md) · [运行与回退](operations.md) · [历史 A04](../evaluation/sol-memory.md) · [历史 A05](../evaluation/review-memory.md)
