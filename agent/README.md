# Sanborn StreetOps

把一张历史地图做成可以审核、修改和交付的街道掩码。工作台首先回答三件事。街道有没有选对，应该相通的路口有没有断开，掩码有没有盖到房屋或院子里。

[启动与运行](docs/operations.md) · [三图实测](evaluation/sol-memory.md) · [技术栈](docs/tech-stack.md) · [工程依据](docs/industry.md) · [版本记录](CHANGELOG.md)

![在公开示例 Camden 第 16 图上检查路口和街道边界。](docs/workspace.png)

## 两分钟体验

在仓库的 `agent/` 目录用 Python 3.12 和 uv 安装。演示从自带扫描图和存档几何生成，不调用模型。macOS 也可以打开 [Open StreetOps.command](Open%20StreetOps.command)。

```sh
uv sync --frozen --python 3.12
.venv/bin/python -m streetops.cli serve --demo
```

打开[本机工作台](http://127.0.0.1:18977)。选 **Camden, NJ · Sheet 16**，点 **Locate** 看路口，按住空格对照原图。**Edit mask** 可以修订。签收绑定具体版本，导出时校验掩码、LabelMe 和交付清单。原图具有地理参考时可写出 GeoTIFF。按 Control+C 停止服务。

## A04 如何画一张图

| 阶段 | 职责 | 需要调整时看这里 |
|---|---|---|
| 观察 | Sol 看总览，记录街道或障碍的位置和依据，挑选最多四处需要原图判断的局部。 | [观察提示](streetops/policy/survey.txt) · [笔记约束](streetops/sketch.py) |
| 绘制 | Sol 看全部基础切片、所选局部和本图笔记。跟随可见街沿，局部缺线才按上下文推断。 | [绘图提示](streetops/policy/trace.txt) · [调用流程](streetops/agent.py) |
| 出图与复核 | OpenCV 在原分辨率贴线并扣除排除区。人查看成图，必要时单独发起付费复核。 | [渲染](streetops/render.py) · [复核](streetops/self_review.py) · [交付](streetops/artifacts.py) |

默认 Initial 在不超过 12 块的图上正常只需两次生成。无效工具参数有一次纠错机会。更大的图和 MAX 保留分阶段流程。SQLite 保存完成步骤和费用，同一作业可从检查点恢复。跨图只共用版本化标注规则。旧版的局部修正已移出运行包。

## 现在怎样评估

工作台的 **Reports → Street checks** 先显示图内路段、建筑和非道路抽查，再看交稿费用与时间。空白纸边的延伸长短不参与评分。**Archive** 保留原始纽约试点和指标库。

三张开发图的旧稿和 A04 在固定抽查中都通过了 60 段街道，152 个建筑内部框和 36 个非道路框没有命中。A04 的平均首稿费用从 $0.2452 降至 $0.1536，耗时从 121.0 秒降至 95.9 秒。只发基础切片更便宜，固定抽查也持平。抽查由 AI 助手选定，不能证明全图准确率或笔记带来了质量提升。[对照设计与局限](evaluation/sol-memory.md)

![三张开发图的内部街道、建筑和费用抽查摘要。](docs/street-checks.png)

## 本地核验

```sh
export PYTHONPATH="$PWD"
uv run --frozen python -m pytest -q
uv run --frozen python scripts/verify_versions.py
uv run --frozen python scripts/smoke_split.py
```

[三分钟演示](docs/walkthrough.md) · [离线评分与抽查格式](evaluation/sol-memory.md#复现) · [历史试验](evaluation/README.md) · [CI](../.github/workflows/streetops.yml)

默认关闭付费推理。安装包只带 [Camden 1885 年馆藏](https://hdl.loc.gov/loc.gmd/g3814cm.g3814cm_g054361885)的演示副本与公开统计。开发图、历史审核、实际模型回复、带图报告和凭据保留在本机。当前为单机开发试点，交付需要人工签收。[MIT](LICENSE)
