# Sanborn StreetOps

把一张历史地图做成可以审核、修改和交付的街道掩码。工作台首先回答三件事。街道有没有选对，应该相通的路口有没有断开，掩码有没有盖到房屋或院子里。

[启动与运行](docs/operations.md) · [GT v1 与同图复用](evaluation/efficiency.md) · [技术栈](docs/tech-stack.md) · [工程依据](docs/industry.md) · [版本记录](CHANGELOG.md)

![在公开示例 Camden 第 16 图上检查路口和街道边界。](docs/workspace.png)

## 两分钟体验

在仓库的 `agent/` 目录用 Python 3.12 和 uv 安装。演示从自带扫描图和存档几何生成，不调用模型。macOS 也可以打开 [Open StreetOps.command](Open%20StreetOps.command)。

```sh
uv sync --frozen --python 3.12
.venv/bin/python -m streetops.cli serve --demo
```

打开[本机工作台](http://127.0.0.1:18977)。选 **Camden, NJ · Sheet 16**，点 **Locate** 看路口，按住空格对照原图。**Edit mask** 可以修订。签收绑定具体版本，导出时校验掩码、LabelMe 和交付清单。原图具有地理参考时可写出 GeoTIFF。按 Control+C 停止服务。

## 从原图到街道掩码

| 阶段 | 职责 | 入口 |
|---|---|---|
| 勘察 | Sol medium 看总览，选出最多 4 个原尺寸局部，记录街道与障碍的证据。 | [取景](streetops/policy/survey.txt) · [笔记约束](streetops/sketch.py) |
| 绘制 | 从全部基础切片和选定局部提出多边形。原图可以推翻勘察判断。 | [流程](streetops/agent.py) · [工具约束](streetops/contracts.py) |
| 交付 | OpenCV 贴线和检查，人可修改、要求自我复核或签收。 | [渲染](streetops/render.py) · [复核](streetops/self_review.py) · [版本校验](streetops/artifacts.py) |

普通 Initial 不超过 12 块，正常生成两次。大图和 MAX 分阶段读取。默认保留[双实线规则](streetops/policy/streets.txt)。与 GT v1 对齐的[证据规则](streetops/policy/evidence.txt)允许连接有充分依据的短缺口和高架桥面。两套规则可独立于记忆策略选择。没有城市专用修补。

## A18–A22 能自己补漏街、删掉压楼的区域吗？

A22 先用 A12 的紧凑图集画首稿，再用 A14 的墙线与通道检查找疑点。新工具沿原图边界提出多边形，加或删都可以。模型在原图与修改预览之间做判断，工具还要检查连通性、桥面和面积。**保留为可选版本。**

| 14 张回归图 | 图内 F1 | 街段达标 | 固定建筑误涂 | 首次总成本 | 平均秒/图 |
|---|---:|---:|---:|---:|---:|
| A12 | 98.6952% | 189/208 | 0/408 | $2.4450 | 111.42 |
| A14 | 98.9511% | 193/208 | 3/408 | $2.6193 | 124.99 |
| A22 | 98.6960% | 189/208 | 0/408 | $2.4837 | 119.25 |

开发集上 A22 比 A12 多通过 4 条通路检查，疑难建筑误涂从 7/13 降到 2/13。回归集没有新增达标路段。19 个未达标路段里，16 个的剩余漏画没有落入补画候选。三张新图的 A22 掩码和 A12 完全一致，只有局部检查点。时间与成本按已记录的首次执行步骤估算。

[五轮假设与原图误差分析](evaluation/polygon-review.md) · [匿名逐图结果](evaluation/reports/sol-a18-a22.json) · [启用与回退](docs/operations.md#切换-a18-至-a22) · [多边形工具](streetops/stencil.py)

<details>
<summary>A13–A17 · 哪些错误真的修掉了？</summary>

**从 A08 升级时建议先试 A14 并保留人工审核。** 它依据印刷墙线收窄越界的掩码，发现有双侧实线和两个真实开口的漏选街道时补画，不增加模型请求。A17 在十张开发图上按预先约定的规则胜出。它额外利用一张首稿路网预览复核疑点。

| 同批 14 张回归图 | 容差 F1 | 漏选 | 多选 | 达标路段 | 整组首跑 | 平均每张 |
|---|---:|---:|---:|---:|---:|---:|
| A08 坐标记忆 | 98.76% | 1.36% | 1.07% | 193/208 | $2.619 | 123.3 秒 |
| A14 本地几何检查 | 98.78% | 1.36% | 1.04% | 193/208 | $2.619 | 125.0 秒 |
| A17 共享路网复核 | 99.08% | 0.78% | 1.04% | 194/208 | $2.862 | 135.3 秒 |

A17 比 A08 的平均增益有 **95.5% 来自一张图边已有街道的延伸**。其余 13 张与 A14 的掩码完全一致。三版都还有 8 段严重漏选，固定建筑检查仍有 3/408 处误盖。项目外另查 7 张，A08 与 A17 的掩码完全相同。对照上一轮 A12，A17 在回归集的固定建筑误盖从 0 处变为 3 处，费用高 17.04%。默认流程保持不变。

十张原随机图用于开发。回归集在更早的实验中已评分。参考为项目认可的模型辅助标注，容差 15 原图像素，仅豁免有记录的不确定出口。费用和时间按首次运行估算，包含复用阶段的原始开销。

[五轮假设与失效分析](evaluation/network-review.md) · [匿名逐图对照](evaluation/reports/sol-a13-a17.json) · [配置与回退](docs/operations.md#切换-a13-至-a17)

</details>

<details>
<summary>A10–A12 · 何时值得多看一次地图？</summary>

原随机十图用于开发。另取同批 14 张普通图幅，锁定方案后再对照 GT v1。**A11 每张平均快 14.6 秒，费用低 8.85%，代价是多选增加。** A12 额外复核五张，结果与 A11 完全相同。质量对照仍用 A08，需要节省时间且有人复核时可选 A11。默认流程不变。

| 首稿 | 容差 F1 | 漏选 | 多选 | 覆盖达标 | 14 张费用 | 平均每张 |
|---|---:|---:|---:|---:|---:|---:|
| A08 坐标记忆 | 98.76% | 1.36% | 1.07% | 193/208 | $2.619 | 123.3 秒 |
| A10 几何复核 | 98.76% | 1.36% | 1.07% | 193/208 | $2.819 | 135.4 秒 |
| A11 全图定位和简写顶点 | 98.57% | 1.15% | 1.67% | 189/208 | $2.387 | 108.7 秒 |
| A12 按需看局部 | 98.57% | 1.15% | 1.67% | 189/208 | $2.445 | 111.4 秒 |

主评分保留 96.71% 的参考街道面积。四版按相同原图、同图勘察和 15 像素容差比较。费用与时间按各自首次处理估算。A11 在固定建筑框上没有命中，事后补查仍有一处新增压房。另一张大图只验证分段工作流。

[实验设计与失效分析](evaluation/targeted-review.md) · [匿名逐图结果](evaluation/reports/sol-a10-a12.json) · [配置与回退](docs/operations.md#切换-a10a11a12)

</details>

<details>
<summary>A09 · 把能回到原图核对的线索交给绘图模型</summary>

`STREETOPS_MEMORY=facts` 在坐标旁附上街名、宽度或邻近墙线等短摘录，去掉勘察分类和裁图问题。模型仍须回看印刷线。摘录中的判断可能过滤不尽。

原随机十图全部重新在线绘制。对比 A08，九张有街图中五张 F1 提高，平均 F1 从 97.15% 降至 96.85%。路段覆盖新达标 3 段，跌出 8 段。固定建筑框零命中，补查仍发现两处新增越墙。复用勘察实付 $1.564。估算首次处理十图 $1.778，平均每图 113 秒。A09 保留为可选方案。

[三版对照与局限](evaluation/survey-observations.md) · [匿名实测数据](evaluation/reports/sol-a09.json) · [配置和回退](docs/operations.md#用同图记忆做可回退的验证)

</details>

<details>
<summary>A08 · Evidence Memory</summary>

勘察可以指出去哪里看，绘图时再根据地图上的线决定那里是否属于街道。把 `STREETOPS_MEMORY` 从 `lean` 改成 `evidence` 就能测试。默认行为保持不变。

原随机十图里，三张已知难例的容差 F1 从 96.85% 提高到 98.37%。在[其余七张配对复测](evaluation/reports/sol-a08-complement.json)中，两版都正确留空一张，六张有街图的平均 F1 从 97.17% 降到 96.54%。路段覆盖达标从 68/85 增到 73/85，新增达标集中在一张图，该图也新增了建筑侵入。七张首次费用从 $1.184 增至约 $1.240，平均耗时从 102.8 增至约 118.0 秒。A08 保留为可选方案。

[评估方法和局限](evaluation/evidence-memory.md) · [实测与估算明细](evaluation/reports/sol-a08.json) · [配置和回退](docs/operations.md#用同图记忆做可回退的验证)

</details>

<details>
<summary>A07.1 · 把同图复用和新图成本分开看</summary>

- **同图重跑**　三个开发样本都重新绘图。复用已验证的勘察、轻量计数并减少切片重叠后，每图平均 $0.16215 → $0.13845，98.1 → 81.2 秒，出站 JSON 减少 60.82%。第三张复用了首次被拒后修正通过的勘察，两次费用均计入完整组。
- **首次处理**　按原勘察费用加回，估算只省 0.49%。轻量计数只替换计数请求的图片。正式生成仍看原图。切片重叠单独控制，默认保持完整。
- **质量**　GT v1 为项目负责人看图认可的 25 张 Codex 辅助标注。三张开发图两组的平均容差 F1 均为 99.888%，图内 IoU 分别为 99.349% 和 99.345%。两组都漏掉 Camden 两段小巷。[六张首稿汇总](evaluation/reports/sol-a07-live.json)保留了费用、错误和抽查结果。

[详细结果与局限](evaluation/efficiency.md) · [开关和回退](docs/operations.md#用同图记忆做可回退的验证) · [A05 跨城规则](evaluation/review-memory.md) · [A04 本图笔记](evaluation/sol-memory.md)

</details>

## 本地核验

```sh
export PYTHONPATH="$PWD"
uv run --frozen python -m pytest -q
uv run --frozen python scripts/verify_versions.py
uv run --frozen python scripts/smoke_split.py
```

[三分钟演示](docs/walkthrough.md) · [离线评分与抽查格式](evaluation/interior-review.md#参考来源与复现) · [历史试验](evaluation/README.md) · [CI](../.github/workflows/streetops.yml)

默认关闭付费推理。安装包只带 [Camden 1885 年馆藏](https://hdl.loc.gov/loc.gmd/g3814cm.g3814cm_g054361885)的演示副本与公开统计。开发图、历史审核、实际模型回复、带图报告和凭据保留在本机。当前为单机开发试点，交付需要人工签收。[MIT](LICENSE)
