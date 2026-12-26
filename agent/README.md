# Sanborn StreetOps

把一张历史地图做成可以审核、修改和交付的街道掩码。工作台首先回答三件事。街道有没有选对，应该相通的路口有没有断开，掩码有没有盖到房屋或院子里。

[启动与运行](docs/operations.md) · [四版重评](evaluation/interior-review.md) · [技术栈](docs/tech-stack.md) · [工程依据](docs/industry.md) · [版本记录](CHANGELOG.md)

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

工作台的 **Reports → Street checks** 直接对照四版首稿与近似历史人工审核稿。四边各排除 10%，容忍原图 15 像素的偏差。分别看漏画、多画和疑似建筑侵入。**Archive** 保留原始纽约试点和指标库。

三张开发图上，A04 的平均首稿费用从旧版 $0.2452 降至 $0.1536，耗时从 121.0 秒降至 95.9 秒。相同取景下，加笔记后漏画率从 0.024% 降到 0.020%，多画率从 0.054% 升到 0.114%。带笔记版避开了一个额外的疑似沿街结构，两组都重新画入了审核时删去的横巷。没有独立的逐栋标注，现有证据无法证明记忆稳定改善选路。[逐图重评](evaluation/interior-review.md) · [原始对照与固定抽查](evaluation/sol-memory.md)

![四版首稿与历史审核的图内差异、建筑风险及成本。](docs/street-checks.png)

## 本地核验

```sh
export PYTHONPATH="$PWD"
uv run --frozen python -m pytest -q
uv run --frozen python scripts/verify_versions.py
uv run --frozen python scripts/smoke_split.py
```

[三分钟演示](docs/walkthrough.md) · [离线评分与抽查格式](evaluation/interior-review.md#参考来源与复现) · [历史试验](evaluation/README.md) · [CI](../.github/workflows/streetops.yml)

默认关闭付费推理。安装包只带 [Camden 1885 年馆藏](https://hdl.loc.gov/loc.gmd/g3814cm.g3814cm_g054361885)的演示副本与公开统计。开发图、历史审核、实际模型回复、带图报告和凭据保留在本机。当前为单机开发试点，交付需要人工签收。[MIT](LICENSE)
