# Sanborn StreetOps

把一张历史地图做成可以审核、修改和交付的街道掩码。工作台首先回答三件事。街道有没有选对，应该相通的路口有没有断开，掩码有没有盖到房屋或院子里。

[启动与运行](docs/operations.md) · [跨城规则实测](evaluation/review-memory.md) · [技术栈](docs/tech-stack.md) · [工程依据](docs/industry.md) · [版本记录](CHANGELOG.md)

![在公开示例 Camden 第 16 图上检查路口和街道边界。](docs/workspace.png)

## 两分钟体验

在仓库的 `agent/` 目录用 Python 3.12 和 uv 安装。演示从自带扫描图和存档几何生成，不调用模型。macOS 也可以打开 [Open StreetOps.command](Open%20StreetOps.command)。

```sh
uv sync --frozen --python 3.12
.venv/bin/python -m streetops.cli serve --demo
```

打开[本机工作台](http://127.0.0.1:18977)。选 **Camden, NJ · Sheet 16**，点 **Locate** 看路口，按住空格对照原图。**Edit mask** 可以修订。签收绑定具体版本，导出时校验掩码、LabelMe 和交付清单。原图具有地理参考时可写出 GeoTIFF。按 Control+C 停止服务。

## 默认流程怎样画一张图

| 阶段 | 职责 | 需要调整时看这里 |
|---|---|---|
| 观察 | Sol 看总览，记录街道或障碍的位置和依据，挑选最多四处需要原图判断的局部。 | [观察提示](streetops/policy/survey.txt) · [笔记约束](streetops/sketch.py) |
| 绘制 | Sol 看全部基础切片、所选局部和本图笔记。只沿两侧印有实线的街缘标绘，路口须有对应的实线街角。 | [绘图提示](streetops/policy/trace.txt) · [调用流程](streetops/agent.py) |
| 出图与复核 | OpenCV 在原分辨率贴线并扣除排除区。人查看成图，必要时单独发起付费复核。 | [渲染](streetops/render.py) · [复核](streetops/self_review.py) · [交付](streetops/artifacts.py) |

[街道判定规则](streetops/policy/streets.txt)适用于新生成和复核。先确认两侧街缘的实线，再判断是否为街道。单边线、虚线、街名、门牌、邻段宽度和图框都不能补出另一侧。路中有管线虚线不影响已确认的街面。没有符合条件的街道时可以提交空掩码。存档和演示仍保留生成时的标注。

默认 Initial 在不超过 12 块的图上正常只需两次生成。无效工具参数有一次纠错机会。更大的图和 MAX 保留分阶段流程。SQLite 保存完成步骤和费用，同一作业可从检查点恢复。跨图只共用版本化标注规则。旧版的局部修正已移出运行包。

## A05 · 过去的人工修订能帮助新图吗

[离线脚本](scripts/learn_review.py)比较 17 份历史修订前后的画布，按不同城市出现的改动选择两条检查，分别关注漏选与宽度、窄通道的用途。推理时只加载[通用文本](streetops/policy/review_checks.txt)。`STREETOPS_MEMORY=rules` 启用检查，`off` 只带图像及定位信息。默认 `sheet` 保留 A04 的本图笔记。

从上次十张图里另取三张，学习集排除这三座城市。两组看到相同的基础切片和放大图，全部六份新首稿锁定后才打开测试审核稿。**Reports → Street checks** 按历史审核网格比较结果，四边各去 10%，容忍 15 个原图像素的偏移。

三图平均漏画率从 1.461% 变为 1.469%，多画率从 0.938% 升到 1.875%。Nevada City 的部分旧错减少，另两处商铺新出现越线。平均首稿费用从 $0.1661 变为 $0.1679，时间从 103.0 秒变为 105.6 秒。规则保留为实验选项。

![两组首稿与历史审核的图内差异、建筑抽查及费用。](docs/street-checks.png)

[配对评估与局限](evaluation/review-memory.md) · [Archive 中的四版重评](evaluation/interior-review.md) · [A04 历史实验](evaluation/sol-memory.md)

## 本地核验

```sh
export PYTHONPATH="$PWD"
uv run --frozen python -m pytest -q
uv run --frozen python scripts/verify_versions.py
uv run --frozen python scripts/smoke_split.py
```

[三分钟演示](docs/walkthrough.md) · [离线评分与抽查格式](evaluation/interior-review.md#参考来源与复现) · [历史试验](evaluation/README.md) · [CI](../.github/workflows/streetops.yml)

默认关闭付费推理。安装包只带 [Camden 1885 年馆藏](https://hdl.loc.gov/loc.gmd/g3814cm.g3814cm_g054361885)的演示副本与公开统计。开发图、历史审核、实际模型回复、带图报告和凭据保留在本机。当前为单机开发试点，交付需要人工签收。[MIT](LICENSE)
