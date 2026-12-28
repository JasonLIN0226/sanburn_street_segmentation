# 首稿质量与降本验收

**保留 A34 作为比较基线。** A35 降低了调用费，出现了一处整段街道错位和明显的建筑误涂。A36 恢复了该区域的定位，另一幅图出现两处大块多画，平均费用也高于 A34。三个版本都还有首稿级别的问题。这组开发结果不支持自动发布。

## 同图、同口径的比较

| 程序 | 原始首稿 F1 | 首稿大漏 / 多画 | 首稿建筑命中¹ | 成图 F1 | 成图大漏 / 多画 | 主路达标² | 美元 / 张 | 秒 / 张 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 早期工作流 | 98.79% | 2 / 0 | 0 + 0 | 98.80% | 2 / 0 | 62 → 62 | 0.3274 | 304.6 |
| A34 | 98.52% | 2 / 0 | 0 + 0 | 99.07% | 0 / 0 | 62 → 63 | 0.3876 | ≈322.9 |
| A35 | 97.93% | 2 / 2 | 2 + 1 | 98.11% | 2 / 2 | 60 → 60 | 0.2098 | 239.4 |
| A36 | 98.51% | 0 / 2 | 0 + 0 | 98.61% | 0 / 2 | 62 → 63 | 0.4123 | 357.6 |

1. 固定 83 个和补充 19 个建筑内部区域分别统计，覆盖至少 10% 即命中。补充区域用于诊断。成图中仅 A35 命中两个固定区域。零命中不能证明没有误涂。
2. 共 64 个主路段，覆盖至少 90% 才通过。箭头从首稿到成图。A36 与 A34 首稿的达标总数相同，具体路段有变化，按 ID 比较才能看出回退。

三张开发图等权平均。使用项目确认的 GT v1，按原图 15 像素容差、出口豁免和外缘 5% 渐变降权计分。大块错误另按图内连通区域的面积和深度判断，排除仅属于次要支巷的漏画。小巷旁的建筑误涂照计。详见[图内评分](../scripts/score_interior.py)和[大块判定](../scripts/grade_material.py)。

A36 用 Sol medium 从原图各跑一次，全程不接触 GT，不重用旧模型回复。全部封存后离线评分。A35 为此前完整运行。A34 由一致的已付费 A33 上游和 A34 复核及后处理记录重建，时长为估计值。早期工作流没有同一套独立复核。多项输入同时变化，单次开发对比不足以确定单个变量的因果效应或泛化水平。没有动用独立测试组。

## 为什么要单独看首稿

A35 把逐窗口具名观察改成全局索引，降低了预览分辨率，在收到墨线反馈前就选定最多四个放大中心。出错处有原图覆盖，却没有对应的精读。对齐模型的第一次提交后，横街在一个截面上的中心误差已有 510 像素，远超贴线半径。后续复核提出过删除方案，未通过安全检查。

A36 恢复逐窗口街道记录和按需放大，延用 A34 双向复核，同一截面误差为 4 像素。另一幅的四个偏移端点从勘察文字原样传入绘制，导致两条斜街改变方向。建筑检查区没有捕捉到这类错误，图内大块检查拦下了候选版本。

| 三幅合计 | 供给的局部图 | 横断面 | 两端有墨线支持 | 建筑保护点 | 读图至提交 / 张³ |
| --- | ---: | ---: | ---: | ---: | ---: |
| A34 | 36 | 172 | 136 | 154 | $0.3363 |
| A35 | 12 | 100 | 52 | 59 | $0.1596 |
| A36 | 36 | 163 | 142 | 149 | $0.3644 |

3. 费用列按每张从读图到首次提交绘制的调用归集，含重试，不含独立复核和后续修复。局部图的输入费落在收到图像的那次请求。墨线支持只是附近笔画的信号。

## 能删的重复和仍需保留的证据

- **A36** 将四类出边标记编码成短整数，保留所有原图坐标、道路字段和推断类型。在历史三份 A34 响应上做往返校验，75 个多边形、1,044 个顶点与 357 个标记恢复一致，三张首稿掩码逐像素一致。紧凑 JSON 从 64,986 变为 56,604 字节。新生成的回复仍会变化，不能把字节降幅当成实际费用降幅。
- **A36.1，仅离线验证。** 对单个无效窗口，只要求重交该窗口，然后验证整批。利用一次真实全批纠正中的对应记录做模拟，四条观察改成一条，三条保留记录的坐标一致，文字有差异。四个长窄区域按需展开成五张原图切片，保留原请求范围。多张切片仍按实际输入计费。
- **A36.2，仅离线验证。** 在原有规划回执里提示勘察文字中越界或附近缺少墨线的坐标，提醒重新确认两侧实线和方向。三幅各自去重后共 225 个显式位置，标出 3 个，涉及两对偏移端点。符号也可能形成墨线。没有替模型移动点，尚未证明模型收到提示就会改正。

A36 每张缓存读取约 $0.0294、写入 $0.1672、普通输入 $0.0309、输出 $0.1848。三张的两次纠错共 $0.0317。即使扣除全部纠错请求，均价仍约 $0.4018，且重交和上下文变化会改变实际账单。[Sol 费率](https://developers.openai.com/api/docs/models/gpt-6.2-sol)和[缓存计费](https://developers.openai.com/api/docs/guides/prompt-caching)分别说明定价和可复用前缀。

## 离线验收

在独立的评分进程中读取封存的调用。开发版本还需读取同一套 GT、豁免区、道路归属和建筑区域。按账本顺序提取首份提交，拒绝把后续成功重交当成第一稿。最早工作流使用独立的旧格式适配器。

```python
from scripts.draft_gate import compare_runs, first_mask, measure

def score_run(calls, events, memory, size, final_mask, refs, cost_nusd, degraded):
    initial = first_mask(calls, events, memory, size)
    def grade(mask):
        result, _ = measure(mask=mask, **refs)
        return result
    return dict(raw=grade(initial), final=grade(final_mask),
                degraded=degraded, cost_nusd=cost_nusd)

# refs contains source, truth, void, owner, roads, fixed and hard.
# Match baseline and candidate scores by source before comparing the cohort.
report = compare_runs(pairs)
```

`quality_pass` 要求首稿和成图均无大块漏画或多画，不能丢失原先达标的主路、增加建筑命中或降低任一阶段的宏平均 F1，且无降级。`pass_gate` 还要求完整推理成本下降。通过后才有理由做独立验证。

这个流程借鉴了 [OpenAI 对固定样本同时评估费用和质量的方法](https://developers.openai.com/cookbook/examples/agent_optimization/optimizing_agents_for_cost_and_quality)、[Anthropic 按需找回上下文的做法](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)和 [AWS 与 Accenture 的分阶段成本分析](https://aws.amazon.com/blogs/machine-learning/optimize-ai-economics-on-amazon-bedrock-with-accentures-sequenced-approach/)。阈值属于项目决策。

[配置与回退](../docs/operations.md#首稿证据与局部重试) · [验收实现](../scripts/draft_gate.py) · [验收测试](../tests/test_draft_gate.py) · [工作流版本](versions.json)
