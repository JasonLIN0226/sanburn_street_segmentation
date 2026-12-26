# Sanborn StreetOps

**A visual agent for historical map digitization.** Turn a scan into a street mask, inspect the uncertain junctions, and release an approved, reproducible layer. Designed for a single workstation, with a local queue, metered inference and a separate offline evaluator.

**[版本与源码](CHANGELOG.md) · [Boston 细节回归分析](evaluation/detail-audit.md) · [A03.1 续接试验](evaluation/continuation.md) · [技术栈与工程收益](docs/tech-stack.md) · [复核口径](evaluation/review-v2.md) · [实测报告](evaluation/results.md) · [45 项评估矩阵](evaluation/matrix.csv) · [证据与缺口](evaluation/reports/evidence.json) · [工业界调研](docs/industry.md) · [工作台演示](docs/walkthrough.md) · [操作手册](docs/operations.md)**

![工作台打开 Camden 1885 年第 16 张图，蓝色覆盖区为候选街道，右侧列出路口和边界问题。](docs/workspace.png)

## 团队可以用它做什么

档案数字化团队收到一张高分辨率 Sanborn 地图。操作员提交扫描图。视觉 agent 跨图块识别街道、核对相邻区域、按需放大局部，生成可编辑草稿。审核员查看疑似断路、越界与争议区域，修订后按版本签收。GIS 团队获得原生分辨率二值掩码、LabelMe 文件、审核依据和完整性清单。原图有有效地理参考时另交付 GeoTIFF。

项目当前是**在真实图幅上验证过的本地试点**。纽约 2 号图用于最初四版的同图试点。Boston 三张图用于定位细节问题。历史审核、存档回放和新推理始终分列。没有独立盲测、批量生产 SLA 或真实人力节省结论。所用阈值是本项目登记的决策规则。

**当前版本 A03.9**　保留 OpenCV 贴线，关掉原先用 Boston 调试的补边步骤。操作员可在 **Details → Check for missing streets** 单独发起付费复核。模型对照原图和首稿，自己找漏画、放大核实，再检查实际新增像素。首稿保留，复核结果仍需人签收。

在 Camden 第 15 图上，复核补齐了 5 个斜切街口，另画入 2 条有争议的小巷。最大的 5 处漏画差异仍在。近似 IoU 从 91.41% 提高到 91.86%，新增 5 次请求、约 $0.1831 和 84.08 秒。[首稿与复核的配对结果](evaluation/camden-self-review.md) · [用量与原始计数](evaluation/reports/camden-a039.json)

<details>
<summary>展开以前的版本和测量记录</summary>

**A03.8.1**　有街沿就沿墨线画，缺线时结合路口、对侧边界、局部宽度和纸边判断。三张 Boston 在线首稿在本地补回 2 处街沿，另提出 8 处图边延伸供人复核。14 组指定连接从 7 组增至 14 组，近似 IoU 从 89.45% 升至 92.00%，没有增加模型请求。部分出口可能画得过长。[逐图对比及局限](evaluation/context-finish.md) · [复核区域计数](evaluation/reports/boston-a0381.json)

**A03.8**　沿原图印线追踪，缺线时根据对面街角、另一侧街沿和纸边判断去向。打开道路清单的 “Show inferred spans in overlay” 可以查看推断段。三张 Boston 新首稿在 7 处路口中接通 6 处，上一版为 3 处。5 处图边检查仍未通过。近似 IoU 89.45%，15 px 边界 F1 89.10%。[新旧路口与失误](evaluation/context-links.md) · [三张图的实测记录](evaluation/reports/boston-a038.json)

**A03.7.3**　每次观察四块原图，按需放大街口。模型分开追踪两侧印线，保留实际折点。缺一侧时，只有图上宽度或相邻截面支持才保留这段宽度，并将缺线一侧交由人复核。两侧线头一长一短时，直接在两个实际终点间封口，禁止把短边延长补齐。程序用原图检查弯线和终点。三张 Boston 首稿的 16 个线头有 15 个通过，0 个越过终点。与近似人工稿的平均 IoU 从 A03.6.1 的 92.71% 降至 89.28%，开阔路口和纸边仍需复核。[按真实取景和首稿检查效果](evaluation/printed-banks.md) · [三张图的实测数据](evaluation/reports/boston-a0373.json)

**A03.4 至 A03.6.1**　用顶点标记取代手数边号，检查纸边和可疑长延伸，并恢复重复点造成的交付失败。三张 Boston 开发图的近似 IoU 从 A03.1 的 88.86% 提至 91.47%，15 px 边界 F1 从 83.50% 提至 89.00%。[最后两轮](evaluation/reports/boston-a0361.json)复用 21 个模型回复，没有新增推理费用。参考来自旧版预标注上的人工修订，可能偏向旧流程。

**A03.3.1 的变化**　沿用 A03.3 的读图和几何要求，让大图的输入缓存随各批切片和局部图一起增长。[费用估算](evaluation/reports/boston-a0331.json)固定 A03.3 的用量模拟这个变化。

**A03.3 的变化**　9–12 块的大图按每组最多四块读取，先保存能回查的坐标，再检查局部、统一画道路。同一连接允许发送文字纠错。A03.2 暴露了长条形取景超限和后续重复上传问题。[三张首稿](evaluation/reports/boston-a032-live.json)与[固定方案回放](evaluation/reports/boston-a033.json)可分别查看。

**A03.2 的变化**　把道路出口、后巷和路口的判断依据写回提示词，按图片规模允许多轮局部查看。请看 [Boston 回归分析](evaluation/detail-audit.md)，其中区分了历史输出回放与新模型推理。

**A03.1 的变化**　在一次 Responses WebSocket 会话中返回局部图。固定四张裁图的同输入回放，第二轮生成请求从 32.67 MB 降到 1.99 MB，含计数的总请求体减少约一半。实际同图运行请求两张局部图，首稿 81.37 秒，估价 $0.1545，IoU 96.11%，15 px 边界 F1 为 92.86%。复核提示增至 6 条。四次推理估算总额 $1.0973。时间差同时受到模型输出、裁图数量和服务状态影响。

**初始三版的发现**　将同图模型调用从历史版的 14 次合并为 3 次时，费用反而升至 $0.424。我们重放了没有改变任何像素的补救调用，修正参数校验，复用图像前缀。A03 的两次生成合计约 $0.166，首稿 147.24 秒，较 A02 分别少 60.9% 和 19.2%。但主稿的 5 px 边界 F1 为 0.5620，低于试点要求的约 0.5870。保留人工签收。三次新推理共用一张图，估价合计 $0.9428。

</details>

**人怎样审核**　首页聚焦地图和一项待查风险。对有历史人工稿的纽约试验，另用 [15 px 可调复核](evaluation/review-v2.md) 筛掉狭长边线，定位 4 处成片差异。15 px 下边界 F1 为 91.90%。这是同一份预测的事后诊断，不改原试点结果。当前没有证据把候选数换算为人工修改次数。

## 两分钟体验，无需 API 密钥

下方命令均从仓库内的 `agent/` 目录运行。macOS 用户可双击 [Open StreetOps.command](Open%20StreetOps.command)。首次安装需 uv 和可用的依赖源。终端方式如下。

```sh
uv sync --frozen --python 3.12
.venv/bin/python -m streetops.cli serve --demo
```

命令行启动后打开 [本机工作台](http://127.0.0.1:18977)。桌面快捷方式会自动打开可用地址。按 Control+C 关闭服务。默认禁止付费推理。只想看命令行结果可执行 `uv run --frozen python -m streetops.cli demo` 和 `uv run --frozen python -m streetops.cli stats`。

1. 点顶部图幅名切换到 **Camden, NJ · Sheet 16**。第一项 **Junction continuity → Locate** 定位 Market Street 与 Federal Street 间的路口。空工作区会从自带扫描图与存档几何生成示例。
2. 按住空格看原图，在 **Overlay** 打开分屏、透明度和标记。右上角 **Details** 可查道路清单与执行记录。
3. 点 **Edit mask** 画改或擦除，填写原因后保存修订。逐项勾选 **Reviewed** 后填写意见、签收，再导出经校验的 ZIP。只用演示副本练习。
4. **Reports → NY2 pilot** 默认展示 A03.1，展开后可比较四个版本。在 15 px 下查看成片差异、街道 IoU 与边界 F1。可切换 5 / 10 / 15 / 20 px。**Metric library** 可按 Cost、Missing 等筛选 45 项指标，展开中文说明。**Workspace** 显示当前账本和运行状态。
5. 仅在匹配的纽约 A03 原始首稿上，点击 **Area 1–3** 可跳到三处固定窗口。它们是离线比较结果，不能替代 Agent 出稿时的复核提示。

![原生像素下检查 Market 与 Federal 的交汇处。](docs/junction.png)

![工作台评测视图。查看成片差异、重叠率、边界 F1 与试点估价。](docs/evals.png)

## 系统结构

```mermaid
flowchart LR
  C[Review console / CLI] --> A[FastAPI and roles]
  A --> Q[(SQLite WAL queue and ledger)]
  Q --> W[Leased worker]
  W --> T{Route}
  T -->|Replay| G[Validated archive]
  T -->|Initial or MAX| V[Vision agent]
  V <--> B[Preflight and cost reservation]
  B <--> O[OpenAI Responses over WebSocket or HTTP]
  V --> G
  G --> R[CPU geometry and rasterization]
  R -->|MAX checks and bounded revisions| V
  R --> H[Immutable draft and alerts]
  H --> C
  C -->|Review current revision| D[Approval and verified ZIP]
  H -.-> E[Offline outcome and trace graders]
  L[Human labels] -.-> E
```

| 层 | 代码与技术 | 关键设计 |
|---|---|---|
| 产品 | [原生 Canvas](streetops/web/map.js)、[复核界面](streetops/web/workspace.js)、[API](streetops/api.py) | 先加载预览，放大或编辑时再取原始分辨率。浏览器只提交原图坐标的修改。 |
| Agent | [工作流](streetops/agent.py)、[策略文本](streetops/policy)、[Pydantic 约束](streetops/contracts.py) | 6 个专用函数，逐阶段限定可调用集合。模型不能运行命令、读取任意文件或签收。 |
| 成本与可靠性 | [供应商适配器](streetops/provider.py)、[SQLite 事务](streetops/store.py)、[执行进程](streetops/worker.py) | [局部图续接](streetops/continuation.py)复用同一连接。按调用预占，收到真实用量再结算。已确认结果可恢复，未知费用暂停核对。预算与检查点共用账本。 |
| GIS 与栅格 | [渲染](streetops/render.py)、[路口检测](streetops/junctions.py)、[内缘规则](streetops/surface.py) | NumPy、OpenCV 和 Pillow 在 CPU 上拟合边缘。Rasterio 保留已有仿射坐标。导出前验证二值和 LabelMe 往返。 |
| 审批 | [版本与交付](streetops/artifacts.py) | 新版本写入新目录，签收绑定 revision、mask 摘要与清单摘要。损坏或过期时终止交付。 |
| 评测与运行观测 | [像素评分器](streetops/evaluation.py)、[轨迹与计费](streetops/metrics.py)、[试验规则](streetops/experiments.py) | 独立记录机器交付、人工验收和部署决策。提供 Prometheus 格式与可选 OpenTelemetry。 |

### 哪些决定交给 agent

默认以 2,304 px 图块和至少 192 px 的相邻重叠读图。Initial 的 1–8 块图可联合提交观察与道路清单，9–12 块图先在同一上下文分批读图。按切片数 1–4、5–8、9–12 分别允许至多 1、2、5 轮局部取证，每轮最多 4 张，清楚时可直接提交。超过 12 块的图和 MAX 采用分阶段读图。MAX 对源图、覆盖图、四角、图幅出口执行模型复核，最多三版候选。代码控制几何安全、计费、重试、版本和交付。最终签收由人完成。MAX 走过离线合约和故障测试，本次付费测量固定使用 Initial。

这保留了[旧项目](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/f74d710b92440fc638299cd73f0af5768e562015)的街道定义和边界贴合思路。具体改变包括去掉通用命令工具、结构化观察与全图规划、预算事务、可定位复核与单独评价。公开产品与案例的借鉴取舍见[工程调研](docs/industry.md)。

## 给新图的机器首稿评分

将人工参考保存在 worker 的数据目录之外。对已完成的任务，使用本地命令比较原始像素。下例中的任务编号来自应用的任务地址，真实标签来源应按实际流程填写。

```sh
.venv/bin/python -m streetops.cli grade JOB_ID path/to/labelme.json --source manual_legacy --policy sanborn-v1 --review-px 15
```

输出的 `scores.review` 包含成片差异、容差外像素和选定半径的边界 F1，默认半径为 15 px。保留 IoU、Precision、Recall、Dice、κ、2/5/10/15/20 px 边界 F1、原始误报与漏报面积、耗时和 API 估值。即使当前已经编辑到第 2 版，也只评分未经人工修改的第 1 版。命令不触发推理，不替代审批。

独立标注可选 `blind`，在模型稿上修订用 `assisted`，确认空图用 `adjudicated_empty`。可添加 `--expected-scan-sha256` 与标注时登记的原图哈希核对。未提供该值时，系统只能记录操作者声明的匹配关系。使用 `--anchors` 传入两两配对的原始像素坐标 JSON，可测误连、断路与缺失锚点。使用 `--out path/to/score.json` 保存单次报告。多个样本需先冻结清单并用 `streetops evaluate` 按来源、规则和拆分汇总。

## 验证与复现

```sh
export PYTHONPATH="$PWD"
uv run --frozen python -m pytest -q
uv run --frozen python scripts/verify_versions.py
uv run --frozen python scripts/pilot_summary.py --out /tmp/streetops-pilot.json
uv run --frozen python scripts/evidence.py --out /tmp/streetops-evidence.json
uv run --frozen python scripts/cost_breakdown.py --out /tmp/streetops-costs.json
uv run --frozen python scripts/build_scorecard.py --out /tmp/streetops-card.json
uv run --frozen python scripts/smoke_split.py
```

若已安装 Chrome，可在启用浏览器依赖后跑完整回归。

```sh
uv sync --frozen --group browser
STREETOPS_BROWSER=1 uv run --frozen --group browser python -m pytest -q --cov=streetops
```

| 目标 | 入口 |
|---|---|
| 查看结果与差值 | [实测报告](evaluation/results.md)、[复核半径与窗口](evaluation/reports/review-v2.json)、[版本判定](evaluation/reports/pilot.json)、[计费回执摘要](evaluation/reports/pilot-receipts.json) |
| 复现渲染时间 | [配对计时脚本](scripts/benchmark_render.py)、[本机测量](evaluation/reports/render.json)。与端到端耗时分开。 |
| 重放故障 | [A03.1 检查点中断演练](evaluation/reports/a03-ws-recovery.json)、[复现步骤](scripts/checkpoint_drill.py)、[模拟工具和 API](tests/test_agent.py)、[并发与恢复](tests/test_lifecycle.py)、[打包隔离测试](scripts/smoke_split.py) |
| 检查输入政策、盲标和人工成本 | [评测协议](evaluation/README.md)、[交叉实验模板](evaluation/workstudy.csv)、[工时审核脚本](scripts/workstudy.py) |
| 角色、部署、检查点、恢复与导出 | [操作手册](docs/operations.md)、[离线 CI 配置](../.github/workflows/streetops.yml) |

## 证据和数据边界

项目自带一张 Camden 扫描图、匹配的存档几何和测试掩码，便于复现无需推理的示例。原始影像的馆藏背景见 [Library of Congress, Geography and Map Division, Sanborn Maps Collection · Camden, June 1885](https://hdl.loc.gov/loc.gmd/g3814cm.g3814cm_g054361885)。[原项目 MIT 声明](LICENSE) 随代码保留。

`evaluation/data` 收录本地试点获准使用的历史数字，`evaluation/reports` 记录汇总和可核对的测量。纽约扫描图、人工标注、原始工具响应、用户令牌、密钥和带影像的 HTML 报告不进版本库。仅发布去标识的试点统计、报告和 Camden 演示。历史报告中的任务 ID 已替换成固定代号。
