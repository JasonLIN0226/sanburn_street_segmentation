# StreetOps 的技术栈与取舍

目标是交付能复核的街道掩码。单机上的正常首稿流程只有两次视觉判断。实验用过的出口、补线和换模型分支留在[版本记录](../CHANGELOG.md)。安装包不加载[旧的局部修正规则](../scripts/a03/)。

| 职责 | 入口 | 需要它的原因 |
|---|---|---|
| 认路和取景 | [VisionAgent](../streetops/agent.py) · [Survey](../streetops/sketch.py) · [全图提示](../streetops/policy/survey.txt) | Sol medium 看总览，按图上位置保存街道与障碍线索，决定是否取原尺寸局部图。Pydantic 限制笔记、坐标和裁图数量。 |
| 描边和出图 | [绘图提示](../streetops/policy/trace.txt) · [几何约束](../streetops/contracts.py) · [OpenCV 渲染](../streetops/render.py) | 模型给顶点和推断依据。原生分辨率上贴印线、合并街道、减去排除区。用最终掩码检查结果。 |
| 作业和费用 | [Responses API](../streetops/provider.py) · [SQLite WAL](../streetops/store.py) · [worker](../streetops/worker.py) | HTTPX 计数，调用前预留，按实际 usage 分项结算。绘图可用 WebSocket 续接纠错。检查点和任务幂等防止对已确认的工作重复付费。 |
| 人工交付 | [FastAPI](../streetops/api.py) · [Canvas](../streetops/web/workspace.js) · [交付校验](../streetops/artifacts.py) | 可选[视觉复核](../streetops/self_review.py)、人工画改和签收。版本绑定文件摘要，验证 LabelMe 和二值掩码一致。Rasterio 在原图存在地理参考时写 GeoTIFF。 |
| 评估 | [历史审核对照](../scripts/review_interior.py) · [连通抽查](../scripts/check_interiors.py) · [记录](../streetops/metrics.py) · [CI](../../.github/workflows/streetops.yml) | 裁边后按原图尺度比较道路，另外抽查连通和建筑侵入，独立记录交稿时间与费用。pytest、Playwright 和打包检查在禁止付费调用的环境运行。 |

## 哪些信息会留下

- **本图的工作记忆**由 `remember_map` 生成。每条记录有类别、原图坐标和短证据。最多四个局部问题绑定原图窗口。第二次请求读取这些线索和像素，可以推翻第一轮判断。正文只作为数据传递。
- **任务外保留的证据**包括同一作业的工具回执、修订、费用和签收。恢复时要核对作业、步骤和请求指纹。保存结果便于审计，不把其他图幅的结果作为新图事实。
- **跨图审核经验**由[离线脚本](../scripts/learn_review.py)比较修订前后的掩码。不同城市出现互补修改时，脚本选出预先写好的[检查语句](../streetops/policy/review_checks.txt)，审核后随版本发布。A05 的 `rules` 和 `off` 共用选图流程，都丢弃选图文字。线上没有检索和学习调用。
- **缓存**可让重复前缀的计算便宜些。它不决定模型该看哪个局部、记住哪条路。A04 直接减少了所需内容。用实际输入、输出和价格衡量，不以缓存命中率选方案。

上表对应默认 Initial，最多 12 个切片。更大的图和 MAX 走分阶段读取。复核是另外发起、另行计费的操作。当前没有向量库、跨图检索、自动吸收用户修订或额外的记忆模型。

[跨城规则评估](../evaluation/review-memory.md) · [本图笔记评估](../evaluation/sol-memory.md) · [借鉴的工程做法](industry.md) · [历史缓存试验](../evaluation/continuation.md) · [操作手册](operations.md)
