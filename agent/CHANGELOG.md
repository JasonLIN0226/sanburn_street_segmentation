# StreetOps history

The four New York checkpoints from 2026-12-25 include measured first drafts. Boston uses separate development protocols with fixed-answer replays and first-draft evidence stored separately. A01 through A03 were imported in order from the local development repository. Public reports use trial aliases in place of internal job IDs. Trial scans, manual labels and raw model responses remain private.

| Version | Source | Trial | Report | Change |
|---|---|---|---|---|
| A01 | [27d528b](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/27d528b9b073765b3228ded36758fc4923f6eff3/agent) | [Protocol](evaluation/trials/ny2-a01.json) | [NY2](evaluation/reports/ny2-a01.json) | Inspect four tiles at a time, merge observations into a plan, then render and review locally. |
| A02 | [aeeba31](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/aeeba31476af0f06d5cc98e9a8346376039ff171/agent) | [Protocol](evaluation/trials/ny2-a02.json) | [NY2](evaluation/reports/ny2-a02.json) | Use a single context for up to twelve tiles and allow one round of targeted crops. Repeated cache writes and a redundant repair increased cost. |
| A03 | [1235dd3](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/1235dd309d434cf19e6c9be584c7410cdfbe4526/agent) | [Protocol](evaluation/trials/ny2-a03.json) | [NY2](evaluation/reports/ny2-a03.json) | Preserve tool order, scope the next action, cache the shared source prefix and retain extra exclusions for review. Check topology before using the inner bank. |
| A03.1 | [18826ad](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/18826ade05b9f1f7d249c28110aaf38b85acc60e/agent) | [Protocol](evaluation/trials/ny2-a03-ws.json) | [NY2](evaluation/reports/ny2-a03-ws.json) | Return native detail images to the same Responses session and skip the second count upload. Measure transfers and hold ambiguous charges. |
| A03.2 | [2fcd481](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/2fcd48144fedbdce00704b3feb617791a5cccf20/agent) | [Boston protocol](evaluation/trials/boston-a032.json) | [Boston](evaluation/reports/boston-a032-live.json) · [Replay](evaluation/reports/boston-a032.json) | Restore exit and junction checks, separate street evidence from rear access, and allow up to four bounded detail rounds on 9–12 tiles. [Diagnosis](evaluation/detail-audit.md) |
| A03.3 | [5d36e9a](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/5d36e9a2e4f7ba757a9c6eec9af5ddde71ed827d/agent) | [Staged pilot](evaluation/trials/boston-a033.json) | [13L](evaluation/reports/boston-a033-live.json) · [Replay](evaluation/reports/boston-a033.json) | Commit observations for each group of source tiles, require in-tile coordinates and repair invalid tool arguments in the active context. [Boston analysis](evaluation/detail-audit.md) |
| A03.3.1 | [e30f606](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/e30f606304ddfe90ee7388b5103d4bd7b6b2d059/agent) | [Cache pilot](evaluation/trials/boston-a0331.json) | [13L](evaluation/reports/boston-a0331-live.json) · [Cost scenario](evaluation/reports/boston-a0331.json) | Keep A03.3 image windows, prompts and geometry rules. Extend caching to the latest eligible tool result in the grouped workflow. |
| A03.4 | [ee966d8](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/ee966d850f5e7a40d14c2d26f2ea0672b4f51818/agent) | [Boston protocol](evaluation/trials/boston-a034.json) | [13L](evaluation/reports/boston-a034-live.json) · [Geometry replay](evaluation/reports/boston-a034.json) | Mark fixed starts as vertices are placed, allow an optional fifth detail round on large sheets, and hold unsupported long extensions for human review. |
| A03.5 | [b1540a7](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/b1540a7b544bef2e2f74c28fbd5e9198b5a2ca51/agent) | [Boston protocol](evaluation/trials/boston-a035.json) | [Stopped trial](evaluation/reports/boston-a035-stopped.json) · [Margin replay](evaluation/reports/boston-a035.json) | Check unresolved openings against the measured paper edge and printed banks. Flag every proposed extension for review. |
| A03.5.1 | [ce5bd2b](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/ce5bd2b8b289985285a00d58256b010409c5f4f8/agent) | [Boston protocol](evaluation/trials/boston-a0351.json) | [Paired results](evaluation/reports/boston-a0351-paired.json) · [Offline repair](evaluation/reports/boston-a0351.json) | Drop zero-length starts while preserving the directed edges. Reuse the 13L and 13R replies and measure a new 14R first draft. |
| A03.6 | [60a2012](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/60a20128d7186a92f250455ca6e81c98270e57e6/agent) | [Boston protocol](evaluation/trials/boston-a036.json) | [Paired replay](evaluation/reports/boston-a036.json) | Recheck consecutive vertices against printed banks. Hold isolated blank projections for review. Separate the effects on missed and extra area in a controlled replay. |
| A03.6.1 | [d5d74b5](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/d5d74b55d380fb3927981ce65342a31af6ed05d6/agent) | [Boston protocol](evaluation/trials/boston-a0361.json) | [Matched replay and tile audit](evaluation/reports/boston-a0361.json) | Check a pair of shifted tips only when the scan supports two parallel printed banks ending at the proposed points. Verify encoded tile registration. |
| A03.7 | [a7d74b8](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/a7d74b884d2ae0869d889f713f0af876bcc6df85/agent) | [Boston protocol](evaluation/trials/boston-a037.json) | [13R pilot and earlier live audit](evaluation/reports/boston-a037.json) | Recovered short printed arms but admitted service access. Stopped after one fresh submission. Keep the cost and regression. |

## Compare safely

In a full clone, run these commands from the repository root. The second command opens a separate copy of A03 without changing the active branch.

```sh
python3.12 agent/scripts/verify_versions.py
git worktree add --detach ../streetops-a03 1235dd309d434cf19e6c9be584c7410cdfbe4526
cd ../streetops-a03/agent
uv sync --frozen --python 3.12
PYTHONPATH=. uv run --frozen python -m pytest -q
```

[The verifier](scripts/verify_versions.py) reads each Git tree, its package lock and policy text. It checks the [version order](evaluation/versions.json), recomputes the inference fingerprint, and compares the historical trial and report to their tracked copies. This check needs Git history. It never calls the model.

Each New York trial uses one map and one run. The three Boston cases were selected during error analysis and are excluded from that table. See [the original analysis](evaluation/results.md) and [A03.1 follow-up](evaluation/continuation.md) for measurement boundaries and remaining work.
