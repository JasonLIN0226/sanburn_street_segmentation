# 运行和交付手册

本文针对一台受控工作站。本地演示和测试都使用离线回放。当前没有互联网部署、外部数据库、高可用集群或真实客户 SLA。示例命令从仓库的 `agent/` 目录执行。

## 从干净环境启动

需要 Python 3.12 和 uv。依赖安装完成后，回放、离线检查和人工复核可以断网使用。若 macOS 隐藏了本地可编辑安装的路径文件，使用下方项目目录环境变量，或在项目根目录直接用 `.venv/bin/python -m streetops.cli` 代替 `streetops`。

```sh
uv sync --frozen --python 3.12
export PYTHONPATH="$PWD"
uv run --frozen streetops serve --demo
```

在浏览器打开 [本机工作台](http://127.0.0.1:18977)。工作区为空时仅加载一次 Camden 存档。桌面快捷方式 `Open StreetOps.command` 会强制离线，默认端口已占用时另选空闲端口。退出服务按终端里的 Control+C。关闭网页会保留后台进程。

| 操作 | 验收方法 |
|---|---|
| Reports → Street checks | 默认比较[跨城审核规则](../evaluation/review-memory.md)与无记忆的图内漏画、多画、建筑触碰、每图费用和耗时。四版[本图笔记](../evaluation/interior-review.md)试验在 Archive → Survey notes 下。 |
| Reports → Archive → NY2 pilot | 默认显示 A03.1，并可展开四版对照。若正查看匹配的 A03 首稿，摘要跟随该稿。调整 5 / 10 / 15 / 20 px 只改变复核口径。只有展示匹配原图和掩码的 A03 首稿时才可点 Area 1–3，定位三个窗口。 |
| Reports → Archive → Metric library | 筛选 45 项原始定义，展开中文判读和证据。 |
| Reports → Workspace | 查看在线名额和等待量。遇到限流或跳过复核时，留意暂停时长和待人工确认数量。启用付费功能时顶栏保留用量入口。 |
| 顶栏图名 | 打开图幅队列。A01、A02、A03、A03.1 是同一开发图的四次试验。 |
| Review → Locate | 每次展开一项。优先核对断路、误画的通路和沿街建筑。无定位框时根据证据查找。每次勾选 Reviewed 后定位下一项，仍可撤回勾选。 |
| Overlay | 按 1–4 切换叠加、原稿、掩码和分屏。按住空格查看原图，F 适配。可比较时选 Compare ink center，退回时选 Return to inner bank。 |
| Edit mask | V 平移，B 涂抹，E 擦除，⌘/Ctrl+Z 撤回。Done 收起工具但不保存。保存须有理由。提交前加载原始分辨率，以服务端生成的掩码为准。 |
| Details | Road inventory 显示原始道路几何。Execution trace 显示首稿耗时、请求、记忆模式、放大数量和费用。展开可追溯用量、参数拒绝与工作流指纹。 |
| 签收或退回 | 全部确认后显示签收区，可提前点 Add a note or reject。正式决定会关闭作业。改图或采纳备用边界均产生新版本，复核需要从头开始。 |
| Export | 仅当前批准版本生成可验收 ZIP。所有认证读者均可预览草稿像素，所以预览权限本身就是敏感权限。 |

### V2.0 原图首稿

从一张新扫描件开始时，在提交服务与 worker 的同一套环境中启用以下设置。在线开关、预算、密钥和用户认证仍按下文配置。演示模式始终离线。

```sh
export STREETOPS_SOURCE_FIRST=1
export STREETOPS_TRANSPORT=websocket
```

选择 **Initial**。总览随第一组切片发送，每组最多四张。逐组记录每个切片的证据，必要时每次放大一至四处，最多八轮。坐标始终指向原始扫描件。模型一次提交所有道路和排除区，渲染器沿原图墨线贴合，保留指定的直边。完成后进入人工审核。每次工具参数被拒绝最多纠正一次，发起修正也会计费。缺图、越界、重复放大或缺少道路 ID 处置都必须显式解决。无法容纳完整流程的超大图幅在首个模型请求前终止。

此开关只影响新建的 Initial 作业，优先于旧版紧凑读图、候选、记忆、裁剪重叠和表面修正设置。启动时旧配置自身仍须合法。建议从干净环境启用上面两个变量。WebSocket 在同图会话内续接，断开后的独立请求可能重新传输原图。所有费用按实际用量记账。在新图上关闭开关可回到之前的路线。已提交任务保留原路由和工作流指纹。要复现历史作业，请配合 [版本记录](../CHANGELOG.md) 使用对应提交。

[首稿验证与成本口径](../evaluation/source-v2.md) · [流程](../streetops/source_v2.py) · [工具规则](../streetops/policy/source_v2.txt)

### V2.1 勘察几何记忆

在提交服务和 worker 启动前，在 V2.0 的环境中再设置以下变量。

~~~sh
export STREETOPS_SURVEY_GEOMETRY=1
~~~

该开关可以单独选择原图首稿，也会优先于 `STREETOPS_SOURCE_FIRST`。只影响新建的 **Initial** 作业。回到 V2.0 时保留 `STREETOPS_SOURCE_FIRST=1`，取消 `STREETOPS_SURVEY_GEOMETRY` 并重启两个进程。历史作业保持各自的路由。

一次勘察最多看四块原图。每条街用同一行进方向记录两侧可见端点、拐点与路口角点，坐标对应原始扫描件。遮挡的一侧可以留空。两侧都看不到时必须提交疑点框。工具拒绝越出切片的坐标和越出扫描件的疑点框，保留原有的一次参数纠错机会。

同图会话保留完整工具参数。后续用 `pending_checks` 提醒尚未查看的疑点，完全相同的框合并街道编号。有剩余轮次时，先看局部再提交。一个窗口完整包含疑点框才算看过，允许一张局部图覆盖多个疑点。覆盖只说明提供了局部图，不能证明模型已经看懂。沿用最多八轮、每轮最多四处的限制。轮次用毕时会把未覆盖的框列在 `unseen_at_limit`，提示模型在提交中披露不确定性。程序不自动修补这些位置。

勘察几何可以被模型纠正。绘图接口、街道规则、贴线与渲染沿用 V2.0。审核时检查 `survey_geometry` 记录的去重坐标数、双侧可见记录数和疑点框数，结合 `survey_views` 查看新增覆盖和剩余数量。坐标与疑点只用于本图，下一张从空白记忆开始。

[三版首稿比较](../evaluation/survey-v21.md) · [字段和提示](../streetops/survey_geometry.py) · [勘察与放大](../streetops/source_v2.py)

### 普通图幅的两次调用

保持 Sol medium。默认配置下，普通 Initial 最多 12 个切片时先用 HTTP 读取全图预览，记下街道、障碍和 0–4 个待看原图的窗口。绘图请求独立开始，只带本图笔记、长边最多 1536 px 的所有切片和所选原尺寸裁图。WebSocket 用于绘图及可能的同轮纠错。两次均需单独做输入计数和费用预留。单步最多纠错一次。超过 12 块、大图分阶段选项和 MAX 仍使用分阶段路径。

首稿生成不读取参考掩码、人工修订和评分位置。同一作业的检查点按步骤和请求指纹恢复。另开作业时，显式选择 `lean`、`evidence`、`facts` 或 `atlas` 才会查找勘察。新命中需满足以下条件。

- 同一操作员、同一源文件摘要和完全匹配的初始勘察请求。默认匹配当前工作流。A09 及其后续版本也接受固定的 A07、A07.1、A08 勘察版本，仍然校验提示词、工具定义和图像请求指纹。
- 只读最近 24 小时内完成、来自待审或已签收普通首稿的有效 `remember_map`。若首次参数无效，须先有拒绝记录再有通过记录。A07.1 只复用校验通过的参数，按摘要复核，保留两次调用的费用。
- 命中后固定笔记摘要，恢复时仍校验该摘要。24 小时限制新命中，账本留存按本地项目管理。复用不会读出历史绘图、改动或签收意见。图块覆盖率只说明发送范围。

### 用同图记忆做可回退的验证

以下设置随提交写入任务。API 和 worker 应使用相同代码与锁定依赖。已有作业不会因更改环境变量而切换配置。线上推理仍需原有凭据、明确确认和预算。以下命令只设置选项。

```sh
export STREETOPS_STREET_POLICY=evidence
export STREETOPS_MEMORY=lean
export STREETOPS_TRIM_OVERLAP=0 STREETOPS_GUARD=off
```

同图测试仅切换 `STREETOPS_MEMORY` 并重启服务。另开普通首稿任务，保持 `STREETOPS_STREET_POLICY=evidence` 和其他设置一致。

| 记忆选项 | 绘图时看到的勘察内容 |
|---|---|
| `lean` · A07.1 | 完整勘察记录，含初步类别和裁图问题。 |
| `evidence` · A08 | 按已有视图分组的坐标与复查指引。 |
| `facts` · A09 | 同一组坐标，尽量附可核对的短摘录。省去类别和裁图问题。 |
| `atlas` · A11、A12 | 全图预览和有序切片，附上按窗口索引的位置。复核时再由程序找出初稿没解释的位置。 |

检查事件 `sheet_memory` 中的 `sha256` 和 `views_sha256` 确定勘察和视图一致。`with_clue` 记录带摘录的点数。勘察命中看 `survey_reused`，从未处理过的图仍需先做勘察。改回 `lean` 即可回退。[十图试验](../evaluation/survey-observations.md) · [早期结果](../evaluation/evidence-memory.md)

计数请求仅对本地生成的高细节 JPEG 使用同尺寸空白 PNG。输入上浮 10% 且至少多留 512 token，再按既有高价预留。实际使用量超过该估计上界时，先结算本次调用再停止。出现 `count_drift` 或计数不兼容时排查服务端行为，给新任务设置 `STREETOPS_MEMORY=sheet` 即恢复原图计数和全新勘察。明细中分开显示 `Survey`、`Blank count probes`、`Cached input` 和计费回执。日志里的字节数按尝试发送的 JSON 统计，不含 TLS 和其他协议开销。

`STREETOPS_TRIM_OVERLAP=1` 另行开启切片裁减，保留 192 原图像素的接缝。它会改变绘图输入。先用上面的 `0` 验证单独的复用和计数，再按需开启。恢复原设置用 `sheet`、`0` 和 `solid`，首稿复核改回 `off`，新旧任务各自保留原有配置。

[配对实测与局限](../evaluation/efficiency.md)

### 切换 A10、A11、A12

这些开关只作用于不超过 12 块的普通 Initial。默认 `STREETOPS_GUARD=off`。选用 `atlas` 或开启首稿复核时，街道规则须为 `evidence`。同一批次请保持 Sol medium、内缘处理、传输方式和切片路径一致。[配对结果与限制](../evaluation/targeted-review.md)

| 首稿配置 | STREETOPS_MEMORY | STREETOPS_TRIM_OVERLAP | STREETOPS_GUARD |
|---|---|---|---|
| A08 基线 | evidence | 0 | off |
| A10 几何复核 | evidence | 0 | geometry |
| A11 全图定位 | atlas | 1 | geometry |
| A12 局部复核 | atlas | 1 | focused |

以下示例只设置 A12 的选项，不启用在线推理。

```sh
export STREETOPS_STREET_POLICY=evidence
export STREETOPS_COMPACT=1 STREETOPS_SURFACE=1 STREETOPS_TRANSPORT=websocket
export STREETOPS_MEMORY=atlas STREETOPS_TRIM_OVERLAP=1 STREETOPS_GUARD=focused
```

- `geometry` 逐条查找折返、重复顶点和交叉。最多请求两次重画，每次只看一条路，每次的输出上限为 3,584 token。
- `focused` 先执行几何复核，再用原图与本图草稿定位疑点。一次请求最多查三处，其中最多一处检查疑似压房。没有候选就跳过。此步骤额外输出上限为 3,584 token。触发的推理计入原任务的预算。
- 查 `geometry_check`、`geometry_decision` 和 `focus` 的结果。提案通过表示它满足几何和范围检查，仍须看图。已知费用的无效可选回复、额度不足或提案未通过时，保留上一步有效结果并标出风险。未确认的扣款、超预留和终止请求按原有失败流程处理。核实费用后再决定是否恢复。
- 要回到 A08，保留 `evidence` 街道规则，改为 `STREETOPS_MEMORY=evidence STREETOPS_TRIM_OVERLAP=0 STREETOPS_GUARD=off` 并重启提交端。已入队任务保留原配置。历史实验使用各自提交的代码，切换当前配置不能复现模型随机采样。


### 启用局部重构

A28 的队列和故障处理随服务生效。启用 A29.4.1 的新图处理时，保持原账本、凭据和在线开关不动，在**提交端**设定以下变量并重启。提交端和 worker 需安装同一版本。只有普通 Initial 且基础切片不超过 12 张时才走这条路线，离线演示和 MAX 不会走这里。

```sh
export STREETOPS_STREET_POLICY=evidence STREETOPS_MEMORY=evidence
export STREETOPS_COMPACT=1 STREETOPS_SURFACE=1 STREETOPS_TRIM_OVERLAP=0
export STREETOPS_TRANSPORT=websocket STREETOPS_GUARD=reconstruct
```

- 在任务详情确认 `guard=reconstruct`，再看 `frontage`、`review_detail`、`discovery` 和 `boundary_checked`。没有触发原尺寸复核时可以没有 `review_detail`。遇到 `shorter_span`，放大核对墙两端有没有多涂或断路。
- A29.4.1 在核实墙线时把同向、严格共线的自由边当作一段。转角、固定边和出口端点仍会分段。街道清单、审核界面中的原始顶点及其编号保持不变。遇到只差一个像素的拐点，也仍按两条边处理。
- A29.4 增加 `wall_spans`。在已完成复核的首稿上，按边查找局部连续的实体墙线。出现 `applied` 时，用提醒定位修边两端，核对真实墙面、通路宽度和是否有漏掉的门口。若只看到虚线、文字或电车轨道，请用画笔恢复并保存修订。`protected` 表示候选触及其他道路或已锁定的范围。`area`、`pinch` 等标记表示本段没有写入。已有降级标记时不会执行此项复查。
- 遇到 `unconfirmed_end` 或语义复核不确定，先定位该提醒。首稿上橙色虚线只表示建议。按住空格核对原图，必要时用画笔修订。确认提醒不会自动把建议并入结果。新修订重新签收。
- 遇到 `degraded`，先看跳过的步骤和原因。仅限已有有效输入的可选环节。检查受影响的路段、建筑和出口，明确确认所有提醒后才可签收。生成计费未确定时禁止跳过核对。
- 关闭新几何只需把提交端改回 `STREETOPS_GUARD=arbiter` 并重启。选择 `off` 可关闭这组复核。新提交才应用新配置，不会改动既有任务、已付费记录或数据库版本。复现旧代码的试验应在独立离线工作区运行。

### 检查大片建筑误涂和缺口

A30 是局部重构之后的可选检查。保持上面的初稿设置，把提交端的守卫切换为 `material` 并重启。只对之后提交的普通紧凑首稿生效。模型、证据记忆、图块与复核调用不变。用 `reconstruct` 可以退回 A29.4.1 的行为。

```sh
export STREETOPS_GUARD=material
```

任务详情应显示 `guard=material`。检查事件 `material_checked` 的 `seconds` 和 `findings`。

- `remove` 且 `applied` 表示已经收回一部分街道涂色。核对两端和邻近路口，尤其留意高架桥、院落和印刷套色。
- 其他擦除结果都没有写进掩码。复核降级、保护区冲突、断路风险或超过整图街道面积 8% 的改动会保持原稿。
- `add` 只给出待审核的弯曲候选。放大检查两侧实线、可通行的接入点以及是否为厂区、河道或轨道。确认提醒不会自动补画。
- 没有候选也需人工签收。单栋无明显填色的建筑、开放广场和清单中从未提及的漏街可能完全不触发。

[分组结果、阶段归因和限制](../evaluation/material.md)

### 拦截重复走边

A31 沿用上面的 A30 设置，在提交端启用 `trace_integrity` 后重启，对后续紧凑模式的初稿生效。切回 `material` 可以停用这项检查。历史归档、导入的标注和人工编辑不会被重写。

```sh
export STREETOPS_GUARD=trace_integrity
```

- 每条道路或排除区单独检查。坐标归一化并去掉零长度边之后，按方向检查所有线段，含最后一点到起点的闭合边。仅共用顶点、两条路共用边、同一条连接边反向返回都不会因为此规则被拦截。
- 在任务事件里查 `tool_rejected` 与 `RepeatedEdge`。一次有效提交不增加调用。异常首稿占用原有的唯一纠错机会，保留原图和勘察，不把重复序列送回上下文。重提会产生费用，仍受单任务和总预算约束。若预算不足，或第二次提交仍无效，任务失败且无可用初稿。这个规则无法发现坐标完全合法的整条漏街。
- A30 的一次独立测试暴露了输出循环。由此提出的 A31 只在开发组和人工构造的故障上检查，未重新使用那批测试图给 A31 评分。17 张开发图的首稿共 271 个道路轮廓、9 个排除区，未触发新规则。逐个在首条边之后加入反向再正向两段，280 次均被拦截。复核后清单的 283 个轮廓也逐一检查，原样均放行，注入后均拦截。两个阶段包含重复样本，不能相加当独立试验。
- 本次代码也改进了两种模式的审核说明。旧的 `deck` 原因码涵盖两种保护区。另查 `material_checked` 的 `protected_by`，`prior_polygon` 表示与先前候选或改动冲突，`crossing` 是带跨越描述的道路保护区，两者可同时出现。它们均需要核实。解释字段只记录实际待删区域与保护区的交集，不放松写入限制。
- [模拟测试](../tests/test_trace_integrity.py)覆盖重提成功、连续无效和余额不足。没有使用付费推理估计实际恢复率。须另取未用图幅，先锁定验证与随机测试，再判断是否值得默认启用。

[调度和重构的验证范围](../evaluation/reliability.md) · [调度升级与故障恢复](#a28-调度与故障隔离)

### A42.3 双重确认与环岛保护

沿用 [A39 实时配置](#a39-复核路口与新增街面)，将 `STREETOPS_MEMORY` 设为 `confirmed_corridors`。限紧凑 Initial 路径。切换回 `barrier_corridors` 即可运行上一版。默认策略不变。

1. 核对 `perception.confirm_cuts` 和 `perception.barriers`。首稿仅在新切口实线证据不足时保留被拒多边形和来源视窗。临时记录在本任务中使用，最多八条，无需额外模型调用。
2. 复核中如有 `internal_bank` 类型的删除，可在 `geometry_review.patches` 检查 `confirmation`。其中 `overlap` 为两个视图下拟删街面的交并比，`checks` 记录网格和原分辨率的验证。实际结果以 `outcome` 为准。没有两次确认时保留既有拒绝。
3. `python -m pytest -q tests/test_corridors.py -k 'confirmation or pocket or cut_memory'` 可检查空地、环岛、斜向窄路和独立视图。[查看对照与限制](../evaluation/confirmed-corridors.md)。

### A42.2 掩码内部实线复核

沿用 [A39 实时配置](#a39-复核路口与新增街面)，将 `STREETOPS_MEMORY` 设为 `barrier_corridors`。仅紧凑 Initial 生效。检查上一版可复现几何行为的命令仍是 `python -m scripts.check_local_edits`。本版额外测试使用 `python -m pytest -q tests/test_corridors.py tests/test_ranked_review.py`。

1. `perception.local_edits` 与 `perception.barriers` 应为真。首轮候选和模型输入沿用 A42.1。对于删除，只有内部细片可在通过面积、宽度、局部边界和接缝检查后从连通计数中排除。原分辨率仍会重新验证。
2. 在 `geometry_review.items` 中查看 `check=internal_bank`。当街道掩码盖住原有实线，且工作网格不承认该处为街道时，优先检查一处这样的冲突。该提示只决定看哪一处，模型可以不修改。沿用最多两个漏画和两个多画目标的预算。实际执行情况见 `geometry_review.patches`。
3. 调查时分别对照候选网格、首稿、复核后的几何与成图，保留未通过的原因。新任务可切换为 `local_corridors` 或 `bounded_geometry`。重建首稿必须使用匹配原始记录的模式和原图。参见[评估结果与限制](../evaluation/barrier-corridors.md)。

### A42.1 局部补删与拓扑复核

沿用 [A39 实时配置](#a39-复核路口与新增街面)，仅把新任务的 `STREETOPS_MEMORY` 设为 `local_corridors`。用于紧凑 Initial，默认策略不变。使用 `python -m scripts.check_local_edits` 可离线复现合成控制实验，使用 `python -m pytest -q tests/test_corridors.py` 可检查连通性、局部写入与回放约束。

1. 检查 `perception.local_edits`、六个几何摘要和 `regions_resolved`。若首稿清除了小碎片，`region_cleanup` 记录操作序号、提议面积和清除面积，单位为工作网格。
2. 阅读 `geometry_review.patches` 中的 `action`、`outcome`、`reason` 和可选的 `cleanup`、`local_add`、`local_cut`。只有 `accepted` 表示已写入。若重新拟合移动了无关边界，保留旧几何并记录拒绝原因。完整勘察回退仍计费。
3. 保存回放所需的原始输入、工作流摘要及工具记录。用 `scripts.draft_gate.first_mask` 重建首稿时，传入同一版本的策略与原始 RGB 图。切换策略请创建新任务。回退可选 `corridor_geometry` 或 `bounded_geometry`。参见[开发评估和限制](../evaluation/local-corridors.md)。

### A42 候选补全与拓扑检查

运行 `python -m scripts.check_corridors` 可以在本地复现两版工具处理旋转街道和遮挡的对照，输出每个场景的通道漏画率、图内漏画率、多画率和建筑内部误涂像素。

新任务沿用 [A39 实时配置](#a39-复核路口与新增街面)，将 `STREETOPS_MEMORY` 设为 `corridor_geometry`。仅用于紧凑 Initial。默认配置不变。离线运行 `python -m pytest -q tests/test_corridors.py tests/test_region_memory.py tests/test_bounded_geometry.py`，不需要 API 密钥。

1. 在 `perception` 核对局部取景、候选数和原图测量。工具在降采样前找出独立印字，再沿没有墙或建筑色块阻断的纸面生成可选区域。每次从当前原图重算，摘要覆盖网格、候选归属、成对街边和可通行区域等数据。候选可能包含空地和私巷。
2. 在 `regions_resolved` 分开检查选择项、存疑项和模型发起的增删。允许删掉默认区域，也允许补到候选外。局部操作仍需通过通行、保护点和连通性检查。未通过的编辑位置和有双侧实线支撑的遗漏区域可以进入复核队列。是否实际展示由窗口预算和排序决定。
3. 在 `geometry_review` 核对复核目标、建议和写入结果。工具先在已接受的网格上尝试编辑，再重建多边形并在原始分辨率检查贴线结果。窄入口需要沿进深反复观测到两侧实线。越界、空修改、穿墙或误删有支撑的街道会被拒绝。拒绝时保留上一版几何。
4. `perception_fallback`、预算和任务恢复沿用 A41。回退到完整勘察的费用也计入本次任务。重建首稿时使用 `scripts.draft_gate.first_mask` 并提供原始 RGB 图像。新任务可改回 `region_geometry` 或 `bounded_geometry`。参见[同图对照与适用范围](../evaluation/corridor-geometry.md)。

### A41 街道候选与局部决策

新任务沿用下面的 A39 配置，将 `STREETOPS_MEMORY` 设为 `region_geometry`。只在紧凑 Initial 生效。运行 `python -m pytest -q tests/test_region_memory.py` 可用合成扫描检查旋转、实线、路口、分区和回退。应用默认选项不变。

- `perception` 保存本图的网格尺寸、候选编号、包围框、实线支撑比例、成对边界数量、取景和几何摘要。候选面积以工作网格为单位。每次从当前原图重建，模型看不到参考标注。读取覆盖事件中的 `local_pixels` 表示工具遍历了原图，模型只看总览和优先级最高的局部图。
- `resolve_regions` 在一次调用中选择候选，必要时按视图编号提交局部增删。坐标按该视图的宽高分别归一化到 0 至 1000。未选中的橙色区域不会写入。检查 `regions_resolved` 中的保留项、存疑项、局部操作结果和双向检查位置。每个几何对象可能覆盖多个相连的街道，不能按对象数统计街道数。
- `perception_fallback` 记录切回完整勘察的原因。分辨率不足、实线证据不足、候选过多、模型要求重读、非法选择或矢量化变化过大都会触发回退。回退仍受原任务的请求数和费用上限约束，已结算的调用也要计费。切回历史实验路线可对新任务设置 `bounded_geometry`。
- 首稿仍进入原有的 `geometry_review` 和后处理。使用 `scripts.draft_gate.first_mask` 重建贴线前的首稿时，对该路线传入与任务摘要一致的原始 RGB 图像参数 `source`。工具会校验候选、取景、模型决策和进入复核的几何摘要。评分前先封存所有输出。

[三张开发图的评估与局限](../evaluation/region-geometry.md)

### A40 局部图复用

使用下方 A39 的配置，仅将 `STREETOPS_MEMORY` 设为 `strip_geometry`。这是实验选项。检查 `native_strip` 事件中的 `requested`、`prior`、`sent`，分别对应需求范围、早先已发送的局部图和本次实发图。坐标使用原图的半开区间。整框复用仍记录为 `native_reuse`。新任务切回 `bounded_geometry` 即可回退。

可离线运行 `python -m pytest -q tests/test_detail_memory.py` 和 `python scripts/audit_draft_cost.py receipts.csv --version A39`。费用工具要求本地逐请求导出包含图幅、版本、步骤、工具名称、输入、缓存读取与写入、输出、推理 token 和美元金额。仅支持短上下文、30 分钟写入和当前项目实时计费规则。见[离线分析](../evaluation/strip-geometry.md)。

### A39 复核路口与新增街面

A39 只改变复核。新建任务时用下面的配置。历史任务保持原有工作流指纹。三图实验用已签收的同一首稿隔离复核差异，生产任务不会自动跨版本复用历史回复。

```sh
export STREETOPS_COMPACT=1 STREETOPS_MEMORY=bounded_geometry
export STREETOPS_STREET_POLICY=evidence STREETOPS_GUARD=bank_alignment
export STREETOPS_SURFACE=1 STREETOPS_TRIM_OVERLAP=0 STREETOPS_TRANSPORT=websocket
```

1. 读 `review_context`。其中 `recovered` 是从拥挤窗口重新获得的候选数。对照 `before`、`after` 和 `radius` 检查取景是否调整。候选、实际可见、模型建议和写入要分别统计。独立的局部画面数和显示尺寸沿用 A38 预算。
2. 读 `geometry_review.items` 和 `patches`。窗口内允许重选锚点。新增街面必须先通过原有检查。工具按原图分辨率贴线，检查与首稿之间是否有开放入口，能否沿纸面抵达，有没有跨墙、覆盖保护点或越过窗口。拒绝时保留原几何，查看 `reason`。到达轮廓检查的候选还会记录 `support`，其中 `mouth` 是离开墙线的接触点数，`enclosed` 是接触点凸包内的新增面积，`supported` 是有连续墨迹支持的外边缘点数。先前接受的补画不能为下一块补画提供首稿依据。
3. 继续检查 `discovery`、实际掩码和最终审核状态。局部投票支持的延伸也要过终点检查。多个平行候选边界可能同时满足贴线条件。靠近墨线不能证明选对了地物。遇到冲突，保留证据交给审核员。

新任务可将 `STREETOPS_MEMORY` 改回 `bank_geometry` 恢复 A38，或改为 `ranked_geometry` 使用 A34。离线检查运行 `python -m scripts.check_review_support` 和 `python -m pytest -q tests/test_bounded_geometry.py`。详见[复核对照及未通过项](../evaluation/bounded-geometry.md)。

### A38 绘制前测量成对街边

对新任务显式选择 A38。完整勘察沿用 A34 的扫描窗口和原始顺序。工作器必须使用同一份源码指纹，已有任务的输入和配置保持不变。

```sh
export STREETOPS_COMPACT=1 STREETOPS_MEMORY=bank_geometry
export STREETOPS_STREET_POLICY=evidence STREETOPS_GUARD=bank_alignment
export STREETOPS_SURFACE=1 STREETOPS_TRIM_OVERLAP=0 STREETOPS_TRANSPORT=websocket
```

1. 在 `observed` 和 `sheet_memory` 中核对覆盖、横断面、建筑保护点。A38 禁用裁重，绘制保留随起点编码的出边类型。局部纠错只要求重交未通过的勘察块。
2. `bank_evidence` 记录去重后检查的横断面数、符合条件的线对数和送入规划的短线段。每条线记录原图坐标 `[x1,y1,x2,y2]`。优先提供最多 12 对分布不同、覆盖面积较大的候选。两侧墨迹在采样范围内连续、相互接近平行，仍要结合原图确认街道身份。工具没有权限把它们外推成道路或直接修改蒙版。测不到线时，原图和全部放大机会仍可用。
3. `details` 记录归一化后的请求框。只有同一任务的单张既有原生图完整覆盖新框，才允许 `native_reuse` 返回包含它的图框。部分重叠、缩略图和跨图证据均不适用。统计实发局部图时，扣除这些引用。连接恢复使用完整上下文并保留原图，不因增量续接而免除上下文计费。
4. `review_coverage` 分别汇总补画与删除的候选和可见数。首窗固定，次窗只有在同一方向多覆盖有效风险点且不丢失原有点、不增加独立画面数量或尺寸时才移动。它不保证所有原先像素可见。看 `geometry_review.items` 核对位置，再看 `patches` 的实际定位、采纳或拒绝原因。原有的建筑、连通和拓扑检查仍然生效。

切回 A34 时，将上面的 `STREETOPS_MEMORY` 设为 `ranked_geometry`，用于新任务。运行 `python -m pytest -q tests/test_bank_geometry.py` 检查原生视图引用、测线和复核窗口。此测试只使用合成输入。见 [三张开发图的对照](../evaluation/bank-geometry.md)。

### 减少同批读图的重复内容

A37 沿用 A34 的三批勘察、具名观测、成对横断面、建筑保护点、原图放大和排序复核。可在新任务显式选择。该选项不改变默认值。

```sh
export STREETOPS_COMPACT=1 STREETOPS_MEMORY=efficient_geometry
export STREETOPS_STREET_POLICY=evidence STREETOPS_GUARD=bank_alignment
export STREETOPS_SURFACE=1 STREETOPS_TRIM_OVERLAP=0 STREETOPS_TRANSPORT=websocket
```

- 先看 `shared_windows`。同批相邻窗口能覆盖整个条带时才缩短右边或下边。先按原来的比例缩放，再按 JPEG 块边界裁去重复部分。保留原生坐标原点、窗口 ID 和顺序。推理按每个窗口的 `box` 和 `display_wh` 定位。避免再启用全局裁重。
- 绘制沿用随顶点提交出边类型的格式。保留完整多边形和证据，允许使用所有局部放大轮次。检查 `tile_correction`、`anchor_warning`、`details` 和 `geometry_review`。勘察区覆盖相同也可能改变模型的注意和判断。
- 在仓库的 `agent/` 目录用 `python -m scripts.token_ledger /path/to/calls.json` 离线审计一份本地任务回执。输入是按请求顺序导出的调用数组，包含 `step`、`state`、`spent`（整数纳美元）、`usage` 和返回工具名 `result.name`。仅支持当前地图流程的短上下文 Sol 标准价。输出不带工具参数、地图或作业 ID。
- 费用归到生成该工具调用的请求。查看放大图的成本通常落在下一次请求。缓存读写互斥，推理属于输出。缺少推理明细时两部分都显示 `null`，总输出照常计费。一次失败后重试可能产生两笔费用。未结算、重复成功记录或费率不符会终止审计。
- 事后查看窗口冗余时，导出一次 `geometry_retrieval` 的 `data` 对象，用 `python -m scripts.review_windows /path/to/risks.json WIDTH HEIGHT` 传入原图宽高。输入只含复核前的候选记录。候选列表截断或去重后视图开销改变时会拒绝比较。输出的三个框集合只用于离线测覆盖，未接入实际复核。
- 回退到 A34 策略时改为 `STREETOPS_MEMORY=ranked_geometry` 并新开任务。复现旧构建需要签出[版本清单](../evaluation/versions.json)中的对应提交。切勿用不同指纹恢复旧任务。

[三张开发图的逐阶段计费与首稿验收](../evaluation/efficient-geometry.md)

### 首稿证据与局部重试

这是实验配置。提交端和 worker 必须使用同一版本。只在允许的紧凑 Initial 路线上使用，保持窗口重叠和原图坐标。示例本身不会授权付费。

```sh
export STREETOPS_COMPACT=1 STREETOPS_MEMORY=anchored_geometry STREETOPS_STREET_POLICY=evidence
export STREETOPS_GUARD=bank_alignment STREETOPS_TRIM_OVERLAP=0
export STREETOPS_TRANSPORT=websocket STREETOPS_SURFACE=1
```

- A36 保留逐窗口观察、横断面、建筑保护点和多轮原图放大。新格式只压缩有标记的出边。检查 `observed`、`sheet_memory`、`details` 和 `geometry_review`。单条墨线不证明街道成立。核对时看成对街边和印刷线的方向。
- A36.1 对能够定位到唯一窗口的语义错误复用已验证的同批记录，纠错仍只有一次。看 `tile_correction` 的保留数、更新数和合并摘要。缺号、重号或结构不合法时仍要求完整重交。每次最多请求四个区域，长窄区域按原图坐标展开成至多八张局部图。按实际图数预留预算。多于四张时继续会话会校验切分后的框和问题。
- A36.2 在绘制前检查勘察说明和边缘说明中显式写出的整数坐标。发现越界或附近缺少墨线时，查看 `anchor_warning.count` 和规划回执中的 `unverified_native_points`。只列前 16 个不同弱点，保留总数和原观察。没有新增独立模型调用，接收提示的模型仍可能请求放大。未触发提示的坐标也需要结合原图核对。
- 如要回到同类 A34 复核路径，在两端改为 `STREETOPS_MEMORY=ranked_geometry`，重启并提交新任务。复现实验时检出[版本表](../evaluation/versions.json)中相应提交，分开保存配置、首轮调用、复核记录及成本。切换版本后不要复用旧的任务状态。

[分阶段验收和实测边界](../evaluation/anchored-geometry.md) · [首稿测试](../tests/test_draft_gate.py) · [回执与原图校验测试](../tests/test_anchored_geometry.py)

### 一次读图与共享几何索引

A35 用一次读图建立任务内的稀疏索引，绘制和 A34 复核都能使用。提交端和 worker 使用相同版本。对普通紧凑 Initial 启用以下组合。超过 12 块的图幅和 MAX 仍走原有分阶段流程。示例不启用在线计费。

```sh
export STREETOPS_COMPACT=1 STREETOPS_MEMORY=network_index STREETOPS_STREET_POLICY=evidence
export STREETOPS_GUARD=bank_alignment STREETOPS_TRIM_OVERLAP=0
export STREETOPS_TRANSPORT=websocket STREETOPS_SURFACE=1
```

1. 查看 `observed` 和 `sheet_memory.windows`。索引路径内部去除末端多余重叠并按行排列，覆盖整幅。长边超过 1,536 像素时，基础窗口宽高各缩约一半。所有位置都用原图坐标。供应了全部窗口，仍可能漏认道路。
2. `record_network` 报告至多 96 个横断面、64 个保护点、4 个放大点。工具核验坐标，合并正反重复的横断面，记录两岸墨线支持。对照 `zoom_requested` 和 `closeups` 检查贴边限位和去重。最多增加一批 1,024 像素原生局部。
3. 绘制用 `submit_roads` 提交紧凑顶点。连接可续时，只追加校验反馈和局部图。丢失上文时按原有安全条件恢复完整逻辑请求。传输量、缓存读、缓存写和输出费用应分开核对。首次读图与绘制通常各一次请求，校验失败仍可能重试。
4. 检查 `geometry_retrieval`、`geometry_review`、`geometry_checked` 和后续修复。复核策略保留 A34 的排序、重新定位与修改验证，首稿与证据变化会改变选点。低费用目标不构成单任务硬上限。计费、预留和异常停机规则不变。切回 `STREETOPS_MEMORY=ranked_geometry` 可恢复 A34。

[开发图对照与限制](../evaluation/network-index.md) · [网络索引测试](../tests/test_network_index.py)

### 按影响范围选点与局部重新定位

A34 复用 A33 的勘察、横断面与首稿流程。提交端和 worker 使用相同版本，在普通紧凑 Initial 配置中开启。大于 12 块的图幅和 MAX 保持分阶段处理。

```sh
export STREETOPS_COMPACT=1 STREETOPS_MEMORY=ranked_geometry STREETOPS_STREET_POLICY=evidence
export STREETOPS_GUARD=bank_alignment STREETOPS_TRIM_OVERLAP=0
export STREETOPS_TRANSPORT=websocket STREETOPS_SURFACE=1
```

- 在 `geometry_retrieval` 查看候选数、估计路宽和排序依据。面积分数用于排队，不能当作误涂概率。补画和删除各取最多两处，尽量兼顾区域和点位证据。相同窗口只发一对局部图。
- 每张图的这一轮几何复核只提供一次 `review_geometry` 调用机会，最多 4,096 个输出 token。总览仅供判断上下文。模型在显示尺寸内回报修改点和多边形，工具换算回原图，验证真实变化、连通性、色块和保护点。一个位置最多两块修补，每个方向最多三块。
- 在 `geometry_review.items` 看选点，在 `geometry_review.patches` 看每个建议的实际位置、位移、接受或拒绝原因。某个位置放行了一块修补，不表示其他提议全都通过。没有建议的检查与 `degraded` 分开统计。遇到费用状态未知时停止重试并对账。
- 一次请求的约束只适用于这轮复核。新建任务仍会执行勘察、绘制、后续工具和按需局部重构。原有的总预算与单任务上限继续生效。切回 `STREETOPS_MEMORY=geometry` 可使用 A33 的策略。

[只复核冻结首稿的实验](../evaluation/ranked-review.md) · [合成回归测试](../tests/test_ranked_review.py)

### 几何记忆与双向复核

A33 沿用 A32.1 的贴线、局部重构、建筑和拓扑检查。给提交端和 worker 使用同一代码版本，再设置以下选项并重启。只影响新提交、至多 12 块的普通紧凑 Initial。较大图幅和 MAX 仍走分阶段流程。

```sh
export STREETOPS_COMPACT=1 STREETOPS_MEMORY=geometry STREETOPS_STREET_POLICY=evidence
export STREETOPS_GUARD=bank_alignment STREETOPS_TRIM_OVERLAP=0
export STREETOPS_TRANSPORT=websocket STREETOPS_SURFACE=1
```

上线推理仍由现有授权、凭据、单任务上限和总账本控制。开启记忆本身不会触发请求。这里的 `geometry` 是记忆模式。旧选项 `STREETOPS_GUARD=geometry` 指另一种几何复核，不能用来启用 A33。切回 A32.1 的组合只需将记忆改回 `evidence`。已提交任务仍校验各自的工作流指纹。

- 读图每组至多四块。按原图坐标验证跨街测量、保护点和图块 ID。只有插图或未见街道的图块也必须有记录。勘察记录只在本任务内使用。连接失去上文时，只有服务端明确表示未开始生成，才可按现有规则回退并发送完整上下文。
- 对照 `sheet_memory` 和 `observed` 查看横断面、墨线支持和保护点。墨线计数只用于提示，不能证明街道身份。初稿最多请求三轮局部，每轮至多四张，轮数受分组数约束。
- `geometry_review` 保存实际首稿像素摘要、两个检查是否完成及每个局部建议的结果。漏画和多画各有两个初选位置，模型还能从总览为每个方向各补一个位置。复核可以保留原图。拒绝、保留和未完成需分开看。
- `geometry_checked` 对全部后处理完成的候选再量一次。复核没完成时检查 `degraded` 和人工核查提示。若费用状态未知，保留预留并查账。几何疑点不能作为评估真值或自动签收条件。

离线自检可运行 `uv run --frozen python -m pytest -q tests/test_geometry_memory.py`。其中包含完整的合成 worker 流程、连续会话和无状态路径。[实验与口径](../evaluation/geometry-memory.md)

### 核对长街沿

A32.1 沿用 A31 的重复走边检查。保持普通紧凑首稿、`evidence` 规则和原有复核设置。设置后重启提交端，新任务详情应显示 `guard=bank_alignment`。切回 `trace_integrity` 可复原 A31 行为。历史任务和人工编辑不变。

```sh
export STREETOPS_COMPACT=1 STREETOPS_SURFACE=1 STREETOPS_TRIM_OVERLAP=0
export STREETOPS_STREET_POLICY=evidence STREETOPS_MEMORY=evidence
export STREETOPS_TRANSPORT=websocket STREETOPS_GUARD=bank_alignment
```

上面列出配对回放的配置。已有 A31 环境只需切换守卫。示例没有开启在线付费权限。

先在原图上核对提交给 `trace_map` 的原生坐标。切片框只说明模型看过哪里，整体轮廓已经使用原图坐标。再检查任务事件 `material_checked` 的 `findings` 和 `seconds`。

- `alignment` 记录有双侧明暗对比的采样数、整段跨度和房间支持率。若 `includes_seed` 为真，实际擦除的是新旧两个候选在街道内的并集。复查时应同时显示 `seed` 与 `polygon`。若有 `alignment_veto`，整段修改未通过，随后仍会单独评估原候选。
- `partitioned_from` 保存原始建议。只有此前因连通性风险被预检拦下且未经表决的候选，才允许在其保护区外另取一块独立检查。请核对余下的误涂。原保护区、已表决区域及桥面仍受保护。
- 只有 `outcome=applied` 改动掩码。实际像素变化仍受入口、连通性、整图 8% 擦除上限约束。复核降级时此步骤只提示。缺少完整墙线或相邻填色房间时，不启用长边扩展。独栋、曲边或大片留白仍需人工检查。

[原因排查、证据强度与分组验证](../evaluation/bank-alignment.md)

### 切换 A23 至 A27

普通 Initial 走紧凑路线时，可以在新任务上试验。这里的设置保留 Sol medium、证据记忆、不裁重叠区和内缘处理，默认配置没有变化。超过 12 个基础切片或使用 MAX 时走原有分阶段路线。先按本手册配置权限、数据目录和预算，以下示例不自行开启在线计费。

```sh
export STREETOPS_STREET_POLICY=evidence STREETOPS_MEMORY=evidence
export STREETOPS_COMPACT=1 STREETOPS_SURFACE=1 STREETOPS_TRIM_OVERLAP=0
export STREETOPS_TRANSPORT=websocket STREETOPS_GUARD=arbiter
```

| 版本 | `STREETOPS_GUARD` | 在 A14 之上做什么 | 额外视觉判断上限 |
|---|---|---|---:|
| A23 | `corridors` | 检查路端投影和平行线，只有高置信贯通段能自动加入 | 0 |
| A24 | `pockets` | A17 全图复核后，再找实线之间可连通的未画区域 | 1 |
| A25 | `footprints` | 用同一次复核定位缺口和建筑冲突，模型返回完整多边形 | 1 |
| A26 | `tangents` | A17 复核后沿道路两侧估计方向，分别裁到图幅内 | 1 |
| A27 | `arbiter` | A17 复核后，用一次按编号表决判断延伸和建筑删减 | 2 |

切换前统一 API 端与 worker 的代码版本。已在队列中的任务保留原配置和版本指纹。切回 A17 用 `network`，只保留 A14 用 `passages`。要关闭可选检查则设置 `off` 并重启提交端。上限只统计额外复核步骤，实际请求与失败以调用账本为准。

查看事件时，`focus` 是绘制前的全图定位复核，`discovery.proposals` 记录候选和判断，`discovery.edits` 才能说明几何工具是否实际修改。完整多边形与可视化预览包含原图信息，按图幅权限保存。遇到预算或输出无效时，复核可以放弃修改。未确认计费或鉴权失败按原工作流停机处理。任何版次都要经人工签收。

[如何核对候选和最终效果](../evaluation/discovery.md) · [试点验收建议](readiness.md)

### 切换 A18 至 A22

五个检查点共用 `atlas`、裁去重复窗口和实线优先的证据规则。默认设置保持原样。以下示例只切换新任务的配置，保持在线推理开关原值。

```sh
export STREETOPS_STREET_POLICY=evidence STREETOPS_COMPACT=1 STREETOPS_SURFACE=1
export STREETOPS_TRANSPORT=websocket STREETOPS_MEMORY=atlas STREETOPS_TRIM_OVERLAP=1
export STREETOPS_GUARD=bank_review
```

| 检查点 | STREETOPS_GUARD | 首稿完成前的检查 |
|---|---|---|
| A18 | `hybrid` | A12 的前置复核，加上 A14 的贴墙和双端通道检查 |
| A19 | `stencil` | 增加接缝和闭合色块的自动补删。圆形符号有被误删的风险 |
| A20 | `adjudicate` | 跨越排除区或去掉有色建筑需要模型对具体候选表决 |
| A21 | `local_review` | 检查横向开口、局部两侧路面和建筑临街面 |
| A22 | `bank_review` | 没有漏街线索的纯颜色疑点延后复核，补齐有墙线支撑的路宽 |

仅适用于普通首稿的紧凑路线。超过 12 个基础切片按原分批路线处理。回到 A12 时设置 `STREETOPS_GUARD=focused`。提交端和 worker 采用相同代码版本，重启后新任务使用当前设置。所有版本仍需人工签收。

**怎样看一笔补删**　`focus` 记录初稿阶段的疑点。`frontage` 和 `passages` 记录贴线后检查。`repair` 记录原图坐标、模型表决和实际落笔。执行时先补后删。`decisions` 表示模型意见，`edits` 里的 `outcome=applied` 才表示已经改动。单轮最多 16 个后处理多边形，总改动量上限为该步骤输入前景的 10%。这个上限不覆盖前置生成或更早的墙线检查。最后的内缘处理也会改变少量边界像素。取交付结果时使用该修订的掩码或 LabelMe 文件。

A20 至 A22 每张图遇到疑点时最多发起一次额外的独立表决，最多六个候选，每个附原图和预览，输出上限 1,536 token。不会把原来的模型结论或参考答案当作证据。缺号、重号、越界和动作不匹配会取消该轮表决。已验证的几何接缝可以独立执行。若请求的扣费状态无法确认，沿用账本对账流程。

[查实验范围、遗漏与置信区间](../evaluation/polygon-review.md)

### 切换 A13 至 A17

这些可选配置只用于最多 12 个基础切片的普通首稿，默认关闭。切换配置后，提交端和工作进程使用同一版代码。已入队任务绑定提交时的策略。回退 A08 只影响新任务。每种配置都需要人工签收。

| 配置 | STREETOPS_MEMORY | STREETOPS_GUARD | 绘图之后的模型请求 |
|---|---|---|---|
| A08 | evidence | off | 无 |
| A13 | evidence | frontage | 无 |
| A14 | evidence | passages | 无 |
| A15 | evidence | revisit | 最多一次，检查勘察位置和首稿疑点 |
| A16 | concise | passages | 无，首稿使用短坐标编码 |
| A17 | evidence | network | 最多一次，全图路网预览和首稿疑点的原图 |

例如，以下命令选择 A17 的首稿配置，保持在线推理开关原值。

```sh
export STREETOPS_STREET_POLICY=evidence
export STREETOPS_COMPACT=1 STREETOPS_SURFACE=1 STREETOPS_TRANSPORT=websocket
export STREETOPS_MEMORY=evidence STREETOPS_TRIM_OVERLAP=0 STREETOPS_GUARD=network
```

- A15 和 A17 在渲染前核对至多三个局部，输出上限 3,584 token。没有候选时跳过。复核状态保存在 `focus` 事件。拒绝越界、不相接或疑似大面积压房的补画。费用已经结清的无效回复保留原稿。未结清请求走原有异常和对账流程。
- A13 至 A17 先贴线，再检查建筑临街面。A14 至 A17 额外检查两端相接的通道。`frontage` 和 `passages` 记录候选、采纳与耗时。只有后续的内缘处理和完整性检查都结束，才能得到待审首稿。要核对最终结果，使用本次的 mask 或 LabelMe 导出。仅重放模型多边形会跳过这些局部像素检查。
- 回退到 A08 时设 `STREETOPS_MEMORY=evidence STREETOPS_TRIM_OVERLAP=0 STREETOPS_GUARD=off`。对照历史实验可看[版本索引](../CHANGELOG.md)和[配对记录](../evaluation/network-review.md)。已核验的旧结果仅用于配对实验，线上单次初稿仍要支付实际执行的步骤。

### 可选的模型自我复核

仅在已配置在线推理且 `STREETOPS_LIVE=1` 的工作区可用。操作员打开处于待审状态、未经编辑的 Initial 首稿。当前支持不超过 12 块的图幅。选择 **Details → Check for missing streets**，核实界面显示的费用上限后确认。界面上限为 $1 与配置单任务限额中的较小值。普通提交不会自动触发这项费用。

命令行等价操作如下。示例中的 $1 上限仅适用于本次复核。保留相同费用上限和幂等键可安全重复提交相同请求。执行进程与提交端需要使用同一工作区。

```sh
uv run --frozen streetops self-review "$INITIAL_JOB" \
  --idempotency-key "missing-$INITIAL_JOB-a039" --cap-usd 1 --confirm-paid
```

接口为 `POST /api/jobs/{job}/self-review`。沿用操作员认证、`X-StreetOps: 1` 和 `Idempotency-Key`，表单字段为 `cap_usd` 和 `confirm=true`。返回独立作业 ID，由在线 worker 执行。子任务记录的费用为新增费用。可以从 **Open original draft** 回到首稿。两份稿件各自保留并独立审批。

查看 `review.json` 的 `visual_qa`，按疑点、建议和复查决定逐一核对。尤其检查街巷、建筑突出部和被暂缓的建议。没有新增像素时仍须人工核验。[Camden 单图的限制与复算方法](../evaluation/camden-self-review.md)记录了部分成功和失败情形。

### 对外的文件契约

- `source.png` 是标准化 RGB 栅格。原始上传文件单独保存，原图哈希指向收到的文件字节。
- `mask.png` 是最终像素依据，原始尺寸，0 为背景、255 为街道。`labelme.json` 保存可重建的 `st1` 二值 mask 形状。写出时检查往返逐像素一致。
- `mask.tif` 只在输入有有效仿射变换与 CRS 时出现。老图没有坐标依据时使用扫描像素，禁止伪造经纬度。遇到 GCP、RPC、无 CRS 的非平凡变换先用 GIS 工具明确重投影。
- `inventory.json` 记录原始几何与观察。它不能重建人工笔画或内缘调整。`review.json` 含风险、修订方法和审核依据。有备用文件时 `ink-center.png` 仅用于比较。`overlay.jpg` 和预览文件用于目检。
- `manifest.json` 绑定版本、工作流和文件摘要。`acceptance.json` 绑定签收人、版本、摘要和备注。摘要检查帮助发现传输错误。具备主机写权限的人可以重写整个包，涉及跨组织信任时需要另行签名和外部审计。

```sh
uv run --frozen streetops verify path/to/release.zip
```

支持 JPEG、PNG、JPEG 2000 以及单图 TIFF，一幅主图可附带标记为缩略图的较小 TIFF 页。最大文件 192 MiB，单边上限 16,384 px，总上限 86,000,000 px。必须是正向、无透明通道的兼容图像。提交图幅前备好本地存储空间，连续完整版本与高分辨率预览会占用磁盘和内存。

## 队列和恢复

```mermaid
stateDiagram-v2
  [*] --> queued
  queued --> running
  running --> review : validated draft
  review --> review : immutable revision
  review --> approved : approve current hash
  review --> rejected : reject with reason
  queued --> cancelled
  running --> cancelled
  running --> queued : safe lease recovery or delayed retry
  running --> needs_check : unresolved charge
  running --> failed : validation or exhausted retries
  needs_check --> failed : reconciled or late receipt
  cancelled --> queued : explicit retry if settled
  failed --> queued : explicit retry if settled
```

### A28 调度与故障隔离

在同一主机本地盘上运行 API 和多个 worker。独立的 `streetops worker` 进程一次处理一张图。进程数决定总吞吐上限。保留一个 `STREETOPS_LIVE=0` 的 worker 可让离线回放在其他进程繁忙时仍有容量。

| 设置 | 默认值 | 作用 |
|---|---|---|
| `STREETOPS_LIVE_SLOTS` | 2 | 在线任务同时持有的有效租约上限，所有在线进程共用。增加 worker 不会绕过该上限 |
| `STREETOPS_LANE_LIMIT` | 256 | 在线与回放分别限制排队加执行中的任务总量。超出时新提交返回 503 与 Retry-After，旧幂等键仍能查询原任务 |
| `STREETOPS_ATTEMPT_SECONDS` | 7200 | 单次领取的续租上限，至少等于租期。超时后的旧进程不能再发起付费请求或提交草稿。仍须用进程管理器处置挂死的进程 |

**升级时先排空旧工作流，停止旧进程并备份数据库和 cases。** 所有进程使用相同代码、依赖、调度上限和同一供应商项目。首次启动在事务内从 v1 新增调度表和索引并升至 v2。已签收的数据和费用记录保留。旧二进制拒绝 v2，回退前停止所有写入，保留新账本和所有未结费用，按备份流程演练恢复。不能用升级前备份覆盖升级后产生的新费用或新审批。禁止多主机共享 SQLite。

多个进程首次同时打开数据库时，SQLite 切换到 WAL 日志模式可能立即报告占用。A29.3.1 针对 `SQLITE_BUSY` 和 `SQLITE_LOCKED` 使用新连接有限退避，最多七次打开，重试共享 15 秒等待预算。只重做幂等初始化，此时没有领取任务。只读、损坏或不支持 WAL 的存储会报错。持续被占用时先检查本机存储和写入进程，不能用新的空账本绕过问题。

领取时先看可运行的任务，按提交者上次服务时间与任务创建时间中的较晚者排序，同一提交者内先进先出。未到期的任务不占 worker。临时故障最多自动延后两次，含人工重试共五次领取。多进程共享指数退避窗口与随机抖动，遵循供应商允许的最短等待。冷却结束后只有一个有效租约可以探测，收到有效计费回执才恢复。回放不受此限制。签名匹配的已完成步骤直接恢复。外部调用不能保证恰好一次。

在 **Reports → Workspace** 查看本次读取时的工作区状态。Live queue 中等待数已经包含延后任务。Provider 只在暂停、等待探测或探测中显示。Drafts with skipped checks 只统计仍在审核的降级任务。打开对应图幅查看具体原因。关闭后再打开报告可以刷新。

用 `streetops stats`、`GET /api/summary` 的 `scheduler` 和 `/metrics` 查看冷却、并发、待运行量、降级待审量。用 `streetops inspect JOB_ID` 查看 `scheduling` 和 `deferred` 事件。等待秒数是最早可领取时间，实际还要等待可用容量。`process` 只尝试领取一次，需要常驻 worker 才会自动唤醒。

可用 `uv run --frozen python -m pytest -q -s tests/test_scheduling.py tests/test_worker_pool.py` 在临时库重跑故障演练。设计参考 [AWS 退避与抖动](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)、[Azure 熔断恢复](https://learn.microsoft.com/en-us/azure/architecture/patterns/circuit-breaker)、[资源隔离](https://learn.microsoft.com/en-us/azure/architecture/patterns/bulkhead) 和 [HTTP 等待提示](https://www.rfc-editor.org/rfc/rfc9110.html#name-retry-after)。

以 SQLite WAL 作为同机共享状态，写事务串行。幂等键按操作者隔离，同键不同参数冲突。每次领取任务生成独立租约。默认 90 秒到期，每 30 秒续期。失去租约的执行者无法提交新版本。无未结费用的租约异常到第三次转为失败，含显式重试最多五次领取。已确认的函数结果按任务、阶段和输入指纹恢复。

| 情况 | 操作 |
|---|---|
| 一次参数校验失败 | 允许一次结构化纠错。原失败与补救费用均留在账本。 |
| 新提议的出口 | 查找 `Provisional` 复核框，检查两条街边、纸面空白与真实纸边。若延伸穿过了障碍、越过图框或进入别的地块，修订后再签收。 |
| 长距离推断被暂缓 | 在复核清单中查看 `Held a blank projection` 框。结合原图核对纸边、两侧街线和街道宽度。若确认出口，补画并按常规签收。原始端点仍在复核说明与工具记录中。 |
| 需要参数补救 | 每步至多补救一次。绘图阶段的活动连接仅发送与上次工具参数绑定的文字反馈。缺少有效父响应时重建独立请求。关注 `fallbacks`、`count_requests` 和 `attempted_json_bytes`。 |
| 明确限流 | HTTP 或 WebSocket 在生成前明确拒绝，且返回可识别的 429 限流码时先记录零费用，再延后领取。HTTP 支持秒数和日期两种 Retry-After。异常时长或大于一天的值停止本任务。额度不足不自动重试。 |
| 明确额度不足 | `insufficient_quota` 与暂时限流分开处理。生成前的明确拒绝使共享在线队列暂停至少五分钟。HTTP 返回更长且有效的等待提示时，以该提示为准。必需步骤停止，核实账户后再人工重试。可选复核标为 `provider_quota`，保留有效底稿并要求确认。WebSocket 已开始返回生成事件后报错，按未决费用处理。 |
| 计数接口短暂故障 | 计数阶段的传输错误、408、500、502、503、504 可以延后领取。计数阶段没有发出推理。 |
| 首稿的可选复核不可用 | 已有有效草稿时，局部检查遇到可恢复故障、预算限制或已结算的不可用输出，保留本步输入，在复核清单中显示跳过的步骤及原因。必须逐项签收。MAX 和独立自审的必需步骤不得跳过。 |
| 生成请求网络超时、5xx 或用量缺失 | 保留预占，状态为 `needs_check`。先确认原 worker 已停止，再核对供应商记录。严禁猜测为零、抹掉数据库或直接重发。 |
| 费用已核实 | 用下方命令登记金额和非敏感凭证编号。迟到的完整回执可直接解除待核对状态。两种情况均需显式重试。 |
| 升级后旧检查点拒绝 | 恢复原工作流与依赖再运行旧作业，或在许可范围内另建任务。已产出草稿仍可查看。 |
| 审批冲突或文件损坏 | 重新载入版本。校验失败时停止出包，排查磁盘和备份。提交相同请求不会覆盖旧结果。 |

```sh
uv run --frozen streetops stats
uv run --frozen streetops inspect JOB_ID
uv run --frozen streetops reconcile REQUEST_ID --charged-usd VERIFIED_AMOUNT --receipt AUDIT_REFERENCE
```

最后一条是运维示意。只有核验后才输入真实数值。`reconcile` 是受主机权限保护的本地 CLI。HTTP 用户没有该接口。若请求已发出，取消无法保证供应商停止计费。

## 安全边界与拆分运行

默认地址仅为 `127.0.0.1`。未配置用户表时，本机用户共享管理员身份，适用于个人工作站。上一段快捷启动也使用这一模式。多人使用必须配置用户表。使用独立的高熵随机令牌，避免复用模型密钥。`operator` 可提交和控制，`reviewer` 可修订和审批，`viewer` 只读，`admin` 可执行以上操作。CLI 所在操作系统用户与本机数据库属可信边界。不存在按租户和单个图幅的隔离。

```sh
uv run --frozen python scripts/init_users.py ingest=operator cartographer=reviewer audit=viewer
export STREETOPS_USERS_FILE="$PWD/.secrets/users.json"
export STREETOPS_LIVE=0
uv run --frozen streetops serve --no-worker --demo
```

另一终端执行 `STREETOPS_LIVE=0 uv run --frozen streetops worker`。确认两进程使用同一数据目录和代码。HTTP 健康探针 `/healthz` 检查服务与数据库。分进程模式还要单独监控 worker 存活及入队积压。`/api/summary` 与 `/metrics` 暴露按模式汇总的可用指标，JSON 还按工作流、模式、路线和提交时选定的传输方式拆分。实际回退次数见任务详情。监视积压时，可查看最早排队时间、最早待审时间及过期租约数。审核时长均值仅覆盖存在记录的决定。改动量取首稿与签收稿异或面积除以并集，再按签收图等权平均。两项都报告有效样本数。启用用户表后读取指标也要认证。

```sh
uv run --frozen python scripts/smoke_split.py
```

该脚本创建独立临时数据库和一次性角色，启动两个本地进程，并发提交四份相同请求，验证唯一任务、签收权限、单次审批与 ZIP 完整性。退出后关闭服务并销毁临时工作区。测试签收不进入试点记录。

**可选容器路径。** `docker compose config --quiet` 可先校验配置。服务默认只映射宿主机回环接口，worker 禁用外网。`.secrets/users.json` 必须已存在，且容器内 UID 10001 能读取该只含令牌摘要的挂载文件。若文件权限与宿主机不匹配，请使用只向该 UID 授权的秘密挂载或 ACL。不要把令牌写入镜像或放开整个数据目录。确认权限和数据卷后可用 `docker compose up --build`，结束时用 `docker compose down` 保留命名卷。此路径与本机桌面试点使用不同的离线数据库。当前仅校验过 Compose 配置。

## 本机数据与费用

macOS 默认工作区为 `~/Library/Application Support/Sanborn StreetOps`。Linux 使用 `$XDG_DATA_HOME/sanborn-streetops` 或 `~/.local/share/sanborn-streetops`。数据库与每份输入、版本目录需要一同备份。备份前先暂停接收新作业，等待队列排空，核对不确定费用，关闭写入进程。研究图、标签、用户表和独立 HTML 审计页都应留在授权环境。不要把整个工作区对外公开。

### 在原工作站离线复算

本机的参考文件在应用数据目录之外。使用本地账本中锁定的三份首稿，重建评分和交互式查错页。仅在获得相应数据的工作站执行。下列命令不会发送模型请求。第二条生成的 HTML 含图幅和标注像素，单独保管。该脚本还会验证费用表和三份版本摘要，重建已跟踪的空间诊断 JSON。

```sh
export PYTHONPATH="$PWD"
REF="$HOME/Library/Application Support/Sanborn StreetOps Benchmarks/NEW_YORK_2"
uv run --frozen python scripts/regrade_local.py "$REF/2.json" "$REF/2_mask.png"
uv run --frozen python scripts/build_eval_report.py --trials ny2-a01 ny2-a02 ny2-a03 --legacy "$REF/mask.png" --reference "$REF/2.json" --out .local-eval/audit.html
uv run --frozen python scripts/build_scorecard.py
```

在独立报告先看 **成片差异**，分别切换 **模型预测、人工标注、原始地图**。选择 **容差外差异** 查看偏移积累区域，**全部差异** 和 **5 px 边界变化** 仍可复核原结果。点击 **原寸** 在局部滚动。费用与逐版读数在 **详细报告**。详见[复核规则](../evaluation/review-v2.md)。

应用的 `/api/pilot` 按工作区相同的读取权限提供固定的数字快照。数据由 `scripts/build_scorecard.py` 从已脱敏报告与矩阵生成，随安装包携带。新工作区不会自动覆盖该试点。工作流指纹覆盖推理、渲染、主要依赖和政策，不包含 UI 或离线评测器。重建界面及评分应同时保留 Git 提交和锁文件。

### 实际工具检查点的离线中断演练

在[冻结的 A03.1 源码](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/852274c455f21ddaff5a4548131c9931a94cfc76/agent)和原工作站运行 `uv run --frozen python -m scripts.checkpoint_drill`。脚本以只读方式查询 A03.1 的任务配置、首次交付清单和两条已成功结算的工具记录，只复制扫描图与所需检查点到一次性目录。它重新编码图块并计算完整请求指纹，放大区域或策略变化会阻止检查点复用。没有网络客户端或模型密钥。独立演练的总额度和每任务额度均为零。

前一个子进程在进入渲染阶段后立即退出。父进程确认其退出且未发布草稿，随后只在临时库中让租约过期。新进程重新领取后复用两条记录，核对 mask、LabelMe、审核依据、几何与墨线中心文件的 SHA-256。运行完成后删除演练副本。此测试覆盖已拿到响应的中断。正在请求时断线仍走人工账务核对。没有私人数据的副本可以运行 `uv run --frozen python -m pytest -q -k recovery_drill`，使用合成图和模拟回执验证恢复及指纹变化时的拒绝路径。

旧 A03 的恢复演练需要在[当时版本](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/1235dd309d434cf19e6c9be584c7410cdfbe4526/agent)运行。A03.1 的[续接回放与评分](../evaluation/continuation.md)独立保留。

### 离线备份与恢复检查

以下命令使用一个尚不存在的目的目录。脚本先用 SQLite 备份接口冻结数据库，再只复制索引引用的源文件和各版产物，检查路径、摘要和签收关系。若存在未结费用、未完成任务或链接到工作区之外的文件则退出。备份包含图像及本地模型结果，须按原项目权限保护。应用的令牌注册表另行保管。

```sh
uv run --frozen python scripts/snapshot.py "$HOME/StreetOps-snapshot" --from-workspace "$HOME/Library/Application Support/Sanborn StreetOps"
uv run --frozen python scripts/snapshot.py "$HOME/StreetOps-snapshot"
```

只在尚未打开的快照上运行第二条检查。恢复时从已验证的快照再复制一份到新目录，使用离线服务验证作业、计费记录及签收导出。不得让两个账本并行支付。若原数据库继续接收过新任务，必须先由负责人对齐遗漏的使用量。测试使用临时目录验证了正常恢复、已签收包重建、文件损坏与符号链接拦截。还需要在实际的独立介质和故障主机环境做演练。

### 配置项

| 设置 | 语义 |
|---|---|
| `STREETOPS_PORT` | 命令行服务默认使用 18977，可用 `--port` 指定。桌面快捷方式独立尝试 18977，冲突时自动使用空闲端口。 |
| `STREETOPS_DATA` | 单机绝对数据目录。试点脚本固定使用同一个默认账本，禁止通过切换目录重置额度。 |
| `STREETOPS_TRANSPORT` | CLI 的 `serve`、`submit` 默认选 `websocket`，可用 `--transport http` 回退。仅用于不超过 12 块的 Initial，选择随任务持久化。分阶段路线仍走 HTTP。直接构建 Python Settings 时默认 HTTP。 |
| `STREETOPS_LIVE` | 默认为关闭。只有启用并确认计费，才能提交新的模型任务。常规演示不需要开启。 |
| `STREETOPS_KEY_FILE` | 由执行进程读取的现有 OpenAI 配置路径，也支持进程级环境变量。密钥不进作业、浏览器或 Git。 |
| `STREETOPS_BUDGET_USD` 和 `STREETOPS_JOB_CAP_USD` | 本地默认总额 50、任务上限 3。数据库预算只会下调。试验文件可进一步降低单次额度。计量不覆盖其他项目或不同数据库里的调用。 |
| `STREETOPS_MEMORY` | [`confirmed_corridors`](#a423-双重确认与环岛保护)、[`barrier_corridors`](#a422-掩码内部实线复核)、[`local_corridors`](#a421-局部补删与拓扑复核)、[`corridor_geometry`](#a42-候选补全与拓扑检查)、[`region_geometry`](#a41-街道候选与局部决策)、[`strip_geometry`](#a40-局部图复用)、[`bounded_geometry`](#a39-复核路口与新增街面)、[`bank_geometry`](#a38-绘制前测量成对街边)、[`ranked_geometry`](#按影响范围选点与局部重新定位) 和 `geometry` 需要 `bank_alignment` 和 `evidence` 街道规则，见[几何记忆](#几何记忆与双向复核)。普通 Initial 使用 `sheet` 保留本图笔记，`lean` 另启用验证过的勘察复用和轻量计数。`evidence` 沿用这两项，仅传位置索引和读图指引。`facts` 在同一批位置附加短摘录。`atlas` 保留全图方位与坐标索引，使用简写顶点。`concise` 保留完整视图，采用相同的简写编码。历史对照 `off` 只带图与定位，`rules` 加入通用检查，`review` 只在另行发起的自我复核里加载检查。 |
| `STREETOPS_GUARD` | 默认 `off`。选择 `geometry` 做几何复核，或选 `focused` 叠加一次按需局部复核。`frontage`、`passages`、`revisit`、`network` 见 [A13 至 A17](#切换-a13-至-a17)。A23 至 A27 见[候选策略](#切换-a23-至-a27)。`reconstruct` 见[局部重构](#启用局部重构)。`material` 见[建筑误涂和缺口](#检查大片建筑误涂和缺口)。`trace_integrity` 见[拦截重复走边](#拦截重复走边)。`bank_alignment` 见[核对长街沿](#核对长街沿)。仅适用于 `evidence` 规则的普通紧凑首稿。 |
| `STREETOPS_STREET_POLICY` | `solid` 延续双实线约束。`evidence` 用于对齐 GT v1，先确认街道，再按两端证据补短缺口，保留有印刷证据的桥面。人工复核的自动补画仍要求实线或真实路口。 |
| `STREETOPS_TRIM_OVERLAP` | 默认为 `0`。设为 `1` 只调整普通 Initial 基础切片的多余重叠，保留 192 原图像素。独立于记忆模式，原尺寸放大图和最终掩码不会裁边。 |
| `STREETOPS_COMPACT` 和 `STREETOPS_SURFACE` | 分别控制最多 12 块的读图与绘制流程和 Initial 内缘候选，提交时写入配置。存档回放不执行这两项变化。 |
| `STREETOPS_OTLP` | 默认关闭。独立 worker 可接入配置好的 OTLP HTTP 接收器，部署前需确认数据治理和传输策略。 |

在线任务使用必要的影像与策略文本。`store=false` 只控制 API 响应存储选项，不能据此承诺零留存。模型看不到参考标签、项目目录或审批权限。响应中的结构化工具结果存入本地检查点，事件流记录经选择的操作字段。对外分享前还需检查图中文字、审核备注和疑似敏感标识。

## 扩容前的缺口

- 对未信任图像解码使用独立的低权限沙箱，增加网关请求速率及磁盘配额。保留当前工具白名单和服务端文件完整性检查。
- 为多租户补足组织身份、TLS、按图幅授权、任务配额、独立审计存储与备份恢复演练。分布式 worker 需有支持跨主机事务的队列和对象存储。
- 区别工具参数通过和实际执行成功。扩展细粒度工具开始与完成埋点，另行验证远端 OTLP 接收端及告警策略。
- 图幅分辨率、地图册年代和印刷质量变化可能破坏固定像素半径。采集独立盲标和真实工时，再讨论发布、容量与 SLA。
