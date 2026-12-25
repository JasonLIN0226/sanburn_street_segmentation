"""Report whether each metric has evidence. Coverage is not a pass rate."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evaluation"
REPORTS = ROOT / "reports"


def read(name):
    return json.loads((REPORTS / (name + ".json")).read_bytes())


def make():
    matrix = list(csv.DictReader((ROOT / "matrix.csv").read_text().splitlines()))
    pilot = read("pilot")
    receipts = read("pilot-receipts")
    render = read("render")
    cases = receipts["jobs"]
    reports = [read(j["id"]) for j in cases]
    trials = [r["trial"] for r in reports]
    if not trials or len(cases) != pilot["inference_runs"]:
        raise ValueError("Missing pilot evidence")
    for t in trials:
        if not t["scores"] or t["scores"]["split"] != "dev":
            raise ValueError("Evidence view is specific to completed development trials")
    labels = [r["id"].split("-")[-1].upper() for r in trials]
    arm_n = len(cases)

    def series(fn):
        return [
            str(fn(t, t["scores"], t["metrics"], j["diagnostics"]))
            for t, j in zip(trials, cases, strict=True)
        ]

    rows = {}
    measured = "单图实测"
    offline = "离线验证"
    pending = "缺少证据"
    partial = "部分证据"

    def put(key, status, note, source="pilot.json", values=None):
        if key in rows:
            raise ValueError("Duplicate evidence key")
        rows[key] = dict(status=status, note=note, source=source, readings=values or [None] * arm_n)

    for key, score in zip(
        ["Q01", "Q02", "Q03", "Q04", "Q05"],
        ["iou", "precision", "recall", "dice", "kappa"],
        strict=True,
    ):
        put(
            key,
            measured,
            "历史人工参考，仅比较该图的机器首稿。",
            "ny2-a0*.json",
            series(lambda t, s, m, d, k=score: f"{s[k]:.5f}"),
        )
    put(
        "Q06",
        measured,
        "依次为 2、5、10 px 的边界 F1，5 px 为主读数。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: " / ".join(f"{s[f'boundary_f1_{a}']:.4f}" for a in [2, 5, 10])),
    )
    put(
        "Q07",
        measured,
        "误报 / 漏报像素。全图共 47,789,040 像素。",
        "spatial-audit.json",
        series(lambda t, s, m, d: f"{s['fp']:,} / {s['fn']:,}"),
    )
    put(
        "Q08",
        pending,
        "本轮唯一新推理图含街道。Juneau 旧稿争议已单列，不能计为本轮测试。",
        "history.json",
    )
    put(
        "Q09",
        pending,
        "需要人工锚点。连通分量与孔洞数量只能用于检查边界变换。",
        "offline-fixes.json",
    )
    put("Q10", pending, "候选有路口和出口提示，尚无逐项专家裁定。", "ny2-a0*.json")
    for key, note in {
        "H01": "所有真实草稿仍待审，无首稿签收率。",
        "H02": "未获得最终签收版本。与旧人工稿的差异不能代替编辑量。",
        "H03": "未观测人类活跃工时。浏览器测试使用模拟审核员。",
        "H04": "缺少匹配的从零标注工时和审核工时。",
        "H05": "没有同规则的独立双人盲标。",
        "A06": "本次在线试验为 Initial。MAX 路线有合约测试，无本图付费读数。",
        "A08": "同图不同版本，每版仅一次，不能混为 k 次重复。",
        "C02": "未签收，单位签收成本分母为空。",
        "C04": "未取得人工、存储和算力成本。",
        "T03": "实际草稿待审。无签收时间。",
        "T04": "没有固定并发和稳态负载的生产吞吐实验。",
    }.items():
        put(key, pending, note, "pilot-receipts.json")
    put(
        "A01",
        measured,
        "按版本记录机器首稿是否生成。每版 n=1，不能估算生产成功率。",
        "pilot-receipts.json",
        series(lambda t, s, m, d: "1 / 1" if t["revision_scored"] else "0 / 1"),
    )
    put(
        "A02",
        measured,
        "每张 12 个原始图块，检查记录覆盖。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: f"{m['source_coverage']:.0%}"),
    )
    put(
        "A03",
        measured,
        "参数通过率，保留首次被拒记录。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: f"{m['tool_argument_validity']:.2%}"),
    )
    put("A04", partial, "已验证实际渲染和成稿，部分工具尚缺独立开始及完成事件。", "ny2-a0*.json")
    put(
        "A05",
        measured,
        "按该路线检查必需动作与产出。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: "通过" if m["trajectory_pass"] else "失败"),
    )
    put(
        "A07",
        partial,
        "生成的待审项数。没有人工判定，数量少不代表质量好。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: t["alerts"]),
    )
    put(
        "A09",
        measured,
        "重复有效参数摘要数 / 有效输入数，不含缓存恢复。",
        "pilot-receipts.json",
        series(lambda t, s, m, d: f"{d['repeated_valid_inputs']} / {d['valid_fingerprints']}"),
    )
    put(
        "C01",
        measured,
        "标准价估算，含所有请求。累计约 $"
        + f"{pilot['estimated_usd']:.7f}"
        + "，供应商账单未核验。",
        "pilot-receipts.json",
        series(lambda t, s, m, d: f"$\u2009{t['api_usd']:.7f}"),
    )
    put(
        "C03",
        measured,
        "总输入 / 输出 token / 请求次数。",
        "ny2-a0*.json",
        series(
            lambda t, s, m, d: f"{m['input_tokens']:,} / {m['output_tokens']:,} / {t['requests']}"
        ),
    )
    put(
        "C05",
        measured,
        f"总上限 \u0024{pilot['budget_usd']:.2f}，剩余约 \u0024{pilot['available_usd']:.4f}，预占 \u0024{pilot['pending_usd']:.4f}。",
        "pilot-receipts.json",
        series(
            lambda t, s, m, d: (
                "未超额"
                if t["api_usd"]
                <= json.loads((ROOT / "trials" / (t["id"] + ".json")).read_bytes())["cap_usd"]
                else "超额"
            )
        ),
    )
    put(
        "C06",
        measured,
        "补救调用费用，已在 C01 中统计。",
        "pilot-receipts.json",
        series(lambda t, s, m, d: f"$\u2009{d['repair_api_usd']:.7f}"),
    )
    put(
        "C07",
        measured,
        "缓存读占输入的比例 / 写入 token 数。",
        "ny2-a0*.json",
        series(
            lambda t, s, m, d: (
                f"{m['cached_tokens'] / m['input_tokens']:.2%} / {m['cache_write_tokens']:,}"
            )
        ),
    )
    put(
        "T01",
        measured,
        "入队至可审稿的秒数，无 P95。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: f"{m['to_draft_s']:.3f} s"),
    )
    put(
        "T02",
        partial,
        "推理请求 / 渲染秒数，两者之和不等于总耗时。前两版缺预检计时。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: f"{m['api_s']:.2f} / {m['render_s']:.3f} s"),
    )
    put(
        "R01",
        offline,
        "A03 真实检查点离线恢复。中断后复用两步，五份文件字节相同，无新请求。线上恢复率未知。",
        "recovery.json",
    )
    put(
        "R02",
        measured,
        "无法确定费用的请求次数。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: m["billing_unknown_events"]),
    )
    exact = sum(
        x == 0
        for x in (
            render["delta_pixels"],
            reports[0]["baseline"]["offline_render"]["pixel_differences"],
        )
    )
    put(
        "R03",
        offline,
        f"两张存档回放中 {exact} 张逐像素一致。Camden 与纽约分别只算一张。",
        "render.json + ny2-a01.json",
    )
    put(
        "R04",
        offline,
        "真实稿件按摘要校验并验证 LabelMe 往返。合成 GeoTIFF 和正式交付包由测试覆盖。",
        "tests/test_lifecycle.py",
    )
    put("S01", offline, "角色、来源限制及无权限工具测试已覆盖。", "tests/test_api.py")
    put("S02", offline, "旧版次、旧摘要及重复签收被测试拒绝。", "tests/test_lifecycle.py")
    put(
        "S03",
        partial,
        "已检查模拟密钥和错误正文。没有外部遥测管线的独立泄露审计。",
        "tests/test_agent.py",
    )
    put(
        "D01",
        measured,
        "原图、参考和预测文件均保存哈希。全部为开发图。",
        "ny2-a0*.json",
        series(lambda t, s, m, d: "历史人工稿" if s["source"] == "manual_legacy" else s["source"]),
    )
    put("D02", partial, "新推理只有一个城市一张正图。历史分组另列，不能合并。", "history.json")
    put(
        "D03",
        offline,
        "已复算试验编号、账本任务和摘要，重复输入会中止。",
        "tests/test_experiments.py",
    )
    keys = [x["id"] for x in matrix]
    if set(keys) != rows.keys() or len(set(keys)) != len(keys):
        raise ValueError("Missing or duplicate metric")
    return {
        "versions": labels,
        "counts": dict(Counter(r["status"] for r in rows.values())),
        "rows": [{"id": r["id"], "metric": r["metric"], **rows[r["id"]]} for r in matrix],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPORTS / "evidence.json")
    args = p.parse_args()
    result = make()
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(result["counts"])
